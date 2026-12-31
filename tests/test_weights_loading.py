from dataclasses import replace
from pathlib import Path

import pytest
import torch
from dictconfig_handler import DictConfigHandler
from file_downloader import RemoteFile
from inference_engine import OnnxExporter, RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import HubSnapshot, ModelDownloader, WeightsSettings
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tiny_checkpoints import INPUT_HEIGHT, INPUT_WIDTH, vitpose_settings

from pose_estimation import BottomUpLoader, BottomUpSettings, StandardLayout
from pose_estimation.models.top_down import (
    TopDownBackend,
    TopDownLoader,
    TopDownPoseEstimator,
    TopDownSettings,
    VitPoseExpert,
)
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
        weights=WeightsSettings(name=weights),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        triton_model_name="rtmpose" if runtime is RuntimeKind.TRITON else None,
        execution=RuntimeSettings(runtime=runtime),
    )


def _write_model(directory: Path) -> Path:
    """Export a stand-in with the inputs and outputs of RTMPose."""
    path: Path = directory / "exported.onnx"
    crops: torch.Tensor = torch.zeros(2, 3, 256, 192)
    OnnxExporter().export(_FlatRtmPose(), {"input": crops}, ("simcc_x", "simcc_y"), {"input": {0: "batch"}}, path)
    return path


class _FlatRtmPose(torch.nn.Module):
    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002 - ONNX input name
        scores: torch.Tensor = input.mean(dim=(1, 2, 3))[:, None, None]
        return scores.expand(-1, 17, 384), scores.expand(-1, 17, 512)


def test_triton_weights_are_checked_before_the_server_is_contacted() -> None:
    # RTMW's Cocktail14 includes 300W, whose images may not be used commercially.
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name="rtmw-x-l-cocktail14-256x192"),
        layout=StandardLayout.COCO_WHOLEBODY_133,
        input_width=192,
        input_height=256,
        triton_model_name="rtmw",
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON),
    )
    with pytest.raises(UseRestrictionError):
        TopDownLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL)))


def test_local_weights_are_undeclared(tmp_path: Path) -> None:
    model_file: Path = _write_model(tmp_path)
    settings: TopDownSettings = _rtmpose(str(model_file))
    # Nothing is known about the license of local weights: a use needing any permission, such as commercial use, is
    # refused unless the policy accepts unspecified uses.
    with pytest.raises(UseRestrictionError):
        TopDownLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL)))
    accepting: ModelDownloader = ModelDownloader(
        use_policy=UsePolicy(intended_use=_COMMERCIAL, is_unspecified_accepted=True)
    )
    estimator: TopDownPoseEstimator = TopDownLoader.load(settings, accepting)
    assert estimator.license is UNDECLARED_LICENSE
    # Private research needs no permission of the license, so it passes even for undeclared weights.
    research: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=_RESEARCH))
    assert research.check_use(POSE_WEIGHTS, settings.weights) is UNDECLARED_LICENSE


def test_local_weights_declare_their_license_in_the_section(tmp_path: Path) -> None:
    model_file: Path = _write_model(tmp_path)
    cfg: object = OmegaConf.create(
        {
            "top_down": {
                "backend": "rtmpose",
                "execution": {"runtime": "onnx"},
                "weights": {"name": str(model_file), "license": "Apache-2.0"},
                "layout": "coco_17",
                "input_width": 192,
                "input_height": 256,
            }
        }
    )
    assert isinstance(cfg, DictConfig)
    settings: TopDownSettings = DictConfigHandler(cfg=cfg).build_dataclass(TopDownSettings, key="top_down")
    assert settings.weights.license is License.APACHE_2_0
    commercial: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=_COMMERCIAL))
    # Apache-2.0 permits commercial use, which undeclared weights would leave unspecified.
    estimator: TopDownPoseEstimator = TopDownLoader.load(settings, commercial)
    assert estimator.license is License.APACHE_2_0
    # Served by Triton, the same declaration is what the use is checked against.
    assert commercial.check_use(POSE_WEIGHTS, settings.weights) is License.APACHE_2_0
    served: TopDownSettings = _rtmpose("my-rtmpose", RuntimeKind.TRITON)
    with pytest.raises(UseRestrictionError):
        TopDownLoader.load(served, commercial)


def test_catalog_weights_take_no_license() -> None:
    settings: TopDownSettings = replace(
        _rtmpose("rtmpose-m-body7-256x192"),
        weights=WeightsSettings(name="rtmpose-m-body7-256x192", license=License.APACHE_2_0),
    )
    with pytest.raises(ValueError, match="declare their own license"):
        TopDownLoader.load(settings)


def test_models_refuse_runtimes_they_do_not_have() -> None:
    settings: TopDownSettings = _rtmpose("rtmpose-m-body7-256x192", RuntimeKind.TRITON)
    with pytest.raises(ValueError, match="triton_model_name"):
        TopDownLoader.load(replace(settings, triton_model_name=None))
    with pytest.raises(ValueError, match="triton_model_name"):
        TopDownLoader.load(replace(_rtmpose("rtmpose-m-body7-256x192"), triton_model_name="rtmpose"))
    with pytest.raises(ValueError, match="not pytorch"):
        TopDownLoader.load(_rtmpose("rtmpose-m-body7-256x192", RuntimeKind.PYTORCH))
    with pytest.raises(ValueError, match="not pytorch"):
        BottomUpLoader.load(BottomUpSettings(weights=WeightsSettings(name="rtmo-s-body7-640x640")))


def test_local_vitpose_weights_need_their_config(tmp_path: Path) -> None:
    settings: TopDownSettings = replace(
        _rtmpose(str(tmp_path / "model.safetensors"), RuntimeKind.PYTORCH), backend=TopDownBackend.VITPOSE
    )
    with pytest.raises(ValueError, match="config_path"):
        TopDownLoader.load(settings)


def test_missing_local_weights_and_companions_of_catalog_weights_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TopDownLoader.load(_rtmpose(str(tmp_path / "missing.onnx")))
    vitpose: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        parameters={"config_path": str(tmp_path / "config.json")},
        weights=WeightsSettings(name="vitpose-base-simple"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    # Catalog weights declare their own files; a config file beside them would be ignored, so it is refused.
    with pytest.raises(ValueError, match="catalog"):
        TopDownLoader.load(vitpose)


def test_catalog_finds_vitpose_by_its_hub_repository() -> None:
    assert POSE_WEIGHTS.get("usyd-community/vitpose-base-simple") == POSE_WEIGHTS.get("vitpose-base-simple")
    snapshot: tuple[RemoteFile, ...] | HubSnapshot = POSE_WEIGHTS.get("vitpose-plus-small").files
    assert isinstance(snapshot, HubSnapshot)
    assert [file.path for file in snapshot.files] == ["model.safetensors", "config.json"]


@pytest.mark.parametrize(
    ("width", "height", "kernel", "message"),
    [
        (INPUT_HEIGHT, INPUT_WIDTH, None, f"takes crops of {INPUT_WIDTH}x{INPUT_HEIGHT}"),
        (INPUT_WIDTH, INPUT_HEIGHT, 25, "too wide"),
    ],
)
def test_vitpose_settings_the_checkpoint_cannot_run_with_are_refused(
    tmp_path: Path, width: int, height: int, kernel: int | None, message: str
) -> None:
    settings: TopDownSettings = vitpose_settings(tmp_path, VitPoseExpert.COCO, 1)
    parameters: dict[str, object | None] = {**settings.parameters, "dark_kernel_size": kernel}
    with pytest.raises(ValueError, match=message):
        TopDownLoader.load(replace(settings, input_width=width, input_height=height, parameters=parameters))


def test_the_widest_dark_kernel_runs(tmp_path: Path) -> None:
    settings: TopDownSettings = vitpose_settings(tmp_path, VitPoseExpert.COCO, 1)
    # Heatmaps of 12 x 16 pixels can be reflected by 11 pixels.
    parameters: dict[str, object | None] = {**settings.parameters, "dark_kernel_size": 23}
    estimator: TopDownPoseEstimator = TopDownLoader.load(replace(settings, parameters=parameters))
    assert estimator.estimate_crops([Image.new("RGB", (50, 70), (90, 20, 200))]).person_count == 1
