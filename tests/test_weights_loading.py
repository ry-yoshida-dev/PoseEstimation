from pathlib import Path

import pytest
import torch
from dictconfig_handler import DictConfigHandler
from inference_engine import Device, GraphRuntime, Precision, RuntimeKind, TorchGraphRuntime, TorchRuntime
from license_kit import IntendedUse, License, Permission, UsePolicy, UseRestrictionError
from model_downloader import DownloadedModel, HubSnapshot, ModelDownloader
from omegaconf import DictConfig, OmegaConf

from pose_estimation import StandardLayout
from pose_estimation.models.top_down import TopDownBackend, TopDownSettings
from pose_estimation.runtime import ModelRuntime
from pose_estimation.weights import POSE_WEIGHTS

_COMMERCIAL: IntendedUse = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=True,
)
_RESEARCH: IntendedUse = IntendedUse(
    is_commercial=False,
    is_research_only=True,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)


def _rtmpose(weights: str, runtime: RuntimeKind = RuntimeKind.ONNX) -> TopDownSettings:
    return TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        runtime=runtime,
        weights=weights,
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        triton_model_name="rtmpose" if runtime is RuntimeKind.TRITON else None,
    )


def _graph() -> GraphRuntime:
    return TorchGraphRuntime(torch.nn.Identity(), TorchRuntime(Device.CPU, Precision.FLOAT32), ("x",), ("y",))


def test_triton_weights_are_assessed_before_the_server_is_contacted() -> None:
    # RTMW's Cocktail14 includes 300W, whose images may not be used commercially.
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        runtime=RuntimeKind.TRITON,
        weights="rtmw-x-l-cocktail14-256x192",
        layout=StandardLayout.COCO_WHOLEBODY_133,
        input_width=192,
        input_height=256,
        triton_model_name="rtmw",
    )
    with pytest.raises(UseRestrictionError):
        settings.build(ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL)))


def test_local_weights_are_assessed_as_undeclared(tmp_path: Path) -> None:
    graph_file: Path = tmp_path / "exported.onnx"
    graph_file.write_bytes(b"")
    settings: TopDownSettings = _rtmpose(str(graph_file))
    # Nothing is known about the license of local weights: a use needing any permission, such as commercial use, is
    # refused unless the policy accepts unspecified uses.
    with pytest.raises(UseRestrictionError):
        settings.build(ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL)))
    opened: list[DownloadedModel] = []

    def open_local(model: DownloadedModel) -> GraphRuntime:
        opened.append(model)
        return _graph()

    accepting: ModelDownloader = ModelDownloader(
        use_policy=UsePolicy(intended_use=_COMMERCIAL, is_unspecified_accepted=True)
    )
    _, assessment = ModelRuntime.load(
        settings,
        weights=settings.weights,
        triton_model_name=None,
        model_downloader=accepting,
        weights_license=settings.weights_license,
        companions=(),
        open_local=open_local,
    )
    assert assessment is not None and assessment.permission is Permission.UNSPECIFIED
    assert [model.path for model in opened] == [graph_file]
    assert opened[0].weights is None and opened[0].directory == tmp_path
    # Private research needs no permission of the license, so it passes even for undeclared weights.
    research: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=_RESEARCH))
    assert research.assess(POSE_WEIGHTS, str(graph_file)) is not None


def test_local_weights_declare_their_license_in_the_section(tmp_path: Path) -> None:
    graph_file: Path = tmp_path / "exported.onnx"
    graph_file.write_bytes(b"")
    cfg: object = OmegaConf.create(
        {
            "top_down": {
                "backend": "rtmpose",
                "runtime": "onnx",
                "weights": str(graph_file),
                "weights_license": "Apache-2.0",
                "layout": "coco_17",
                "input_width": 192,
                "input_height": 256,
            }
        }
    )
    assert isinstance(cfg, DictConfig)
    settings: TopDownSettings = DictConfigHandler(cfg=cfg).build_dataclass(TopDownSettings, key="top_down")
    assert settings.weights_license is License.APACHE_2_0
    commercial: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL))
    _, assessment = ModelRuntime.load(
        settings,
        weights=settings.weights,
        triton_model_name=None,
        model_downloader=commercial,
        weights_license=settings.weights_license,
        companions=(),
        open_local=lambda _: _graph(),
    )
    # Apache-2.0 permits commercial use, which undeclared weights would leave unspecified.
    assert assessment is not None and assessment.permission is Permission.ALLOWED
    # Served by Triton, the same declaration is what the use is assessed against.
    served: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        runtime=RuntimeKind.TRITON,
        weights="my-rtmpose",
        weights_license=License.APACHE_2_0,
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        triton_model_name="rtmpose",
    )
    assert commercial.assess(POSE_WEIGHTS, served.weights, licensing=served.weights_license) is not None
    with pytest.raises(UseRestrictionError):
        commercial.assess(POSE_WEIGHTS, served.weights)


def test_catalog_weights_take_no_weights_license() -> None:
    with pytest.raises(ValueError, match="weights_license"):
        TopDownSettings(
            backend=TopDownBackend.RTMPOSE,
            runtime=RuntimeKind.ONNX,
            weights="rtmpose-m-body7-256x192",
            weights_license=License.APACHE_2_0,
            layout=StandardLayout.COCO_17,
            input_width=192,
            input_height=256,
        )


def test_missing_local_weights_and_companions_of_catalog_weights_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _rtmpose(str(tmp_path / "missing.onnx")).build()
    vitpose: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        parameters={"config_path": str(tmp_path / "config.json")},
        weights="vitpose-base-simple",
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    # Catalog weights declare their own files; a config file beside them would be ignored, so it is refused.
    with pytest.raises(ValueError, match="catalog"):
        vitpose.build()


def test_catalog_finds_vitpose_by_its_hub_repository() -> None:
    assert POSE_WEIGHTS.get("usyd-community/vitpose-base-simple") == POSE_WEIGHTS.get("vitpose-base-simple")
    snapshot: HubSnapshot | None = POSE_WEIGHTS.get("vitpose-plus-small").snapshot
    assert snapshot is not None
    assert [file.path for file in snapshot.files] == ["model.safetensors", "config.json"]
