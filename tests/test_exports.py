import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import (
    ModelRuntime,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from license_kit import IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader, WeightsSettings
from PIL import Image
from tiny_checkpoints import (
    CLIP_LENGTH,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    RTMW3D_HEIGHT,
    RTMW3D_WIDTH,
    motionbert_settings,
    rtmw3d_settings,
    vitpose_settings,
)

from pose_estimation import (
    ImageCoordinateSpace,
    MotionBertExporter,
    PoseBatch,
    Rtmw3dExporter,
    StandardLayout,
    VitPoseExporter,
)
from pose_estimation.models.lifting import (
    LifterLoader,
    LifterSettings,
    MotionBertArchitecture,
    MotionBertParameters,
)
from pose_estimation.models.lifting.export import ExportedMotionBertModels
from pose_estimation.models.top_down import TopDownBackend, TopDownLoader, TopDownSettings, VitPoseExpert
from pose_estimation.models.top_down.backends.rtmw3d.export import ExportedRtmw3dModels
from pose_estimation.models.top_down.backends.vitpose.export import ExportedVitPoseModels
from pose_estimation.models.top_down.backends.vitpose.network import VitPoseNetwork

URL: str = "localhost:8000"
_ONNX_ON_CPU: OnnxRuntimeOptions = OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
_ONNX_EXECUTION: RuntimeSettings = RuntimeSettings(runtime=RuntimeKind.ONNX, onnx_runtime=_ONNX_ON_CPU)
_COMMERCIAL: ModelDownloader = ModelDownloader(
    use_policy=UsePolicy(
        intended_use=IntendedUse(
            is_commercial=True,
            is_research_only=False,
            is_used_for_ai_training=False,
            is_modified=False,
            is_combined=False,
            is_redistributed=False,
            is_offered_over_network=True,
        )
    )
)


@dataclass(frozen=True)
class ExportRuntime:
    """A runtime exports are loaded with; Triton models are served in-process from the export directory."""

    kind: RuntimeKind
    protocol: TritonProtocol = TritonProtocol.HTTP

    @property
    def export_settings(self) -> OnnxExportSettings:
        return OnnxExportSettings(runtime=self.kind, triton_model_name_prefix="tiny")

    def serve(self, directory: Path, monkeypatch: pytest.MonkeyPatch) -> InProcessTritonServer:
        server: InProcessTritonServer = InProcessTritonServer(
            directory / ExportedVitPoseModels.TRITON_REPOSITORY_DIRECTORY, self.protocol, URL
        )
        monkeypatch.setitem(sys.modules, self.protocol.client_module, server.client_module())
        return server

    def load[SettingsT: (TopDownSettings, LifterSettings)](self, settings: SettingsT, directory: Path) -> SettingsT:
        return replace(
            settings,
            weights=WeightsSettings(name=str(directory)),
            execution=replace(
                settings.execution,
                runtime=self.kind,
                onnx_runtime=_ONNX_ON_CPU,
                triton_url=URL,
                triton_protocol=self.protocol,
            ),
        )


ONNX: ExportRuntime = ExportRuntime(RuntimeKind.ONNX)
RUNTIMES: list[ExportRuntime] = [ONNX, *(ExportRuntime(RuntimeKind.TRITON, protocol) for protocol in TritonProtocol)]


def _runtime_name(runtime: ExportRuntime) -> str:
    return runtime.kind.value if runtime.kind is RuntimeKind.ONNX else f"triton_{runtime.protocol.value}"


def _estimate(settings: TopDownSettings, person_count: int) -> PoseBatch[ImageCoordinateSpace]:
    generator: np.random.Generator = np.random.default_rng(person_count)
    image: Image.Image = Image.fromarray(generator.integers(0, 256, (120, 90, 3), dtype=np.uint8))
    corners: FloatArray = generator.uniform(0.0, 30.0, (person_count, 2))
    boxes: Boxes2D[FloatArray] = Boxes2D(np.concatenate([corners, corners + 50.0], axis=1), Box2DFormat.XYXY)
    return TopDownLoader.load(settings).estimate_boxes([image], boxes)


def _lift(settings: LifterSettings, frames: int) -> torch.Tensor:
    generator: torch.Generator = torch.Generator().manual_seed(frames)
    keypoints: torch.Tensor = torch.rand((3, frames, 17, 2), generator=generator) * 300.0
    scores: torch.Tensor = torch.rand((3, frames, 17), generator=generator)
    return LifterLoader.load(settings).lift_tensors(keypoints, scores, (640.0, 360.0))


def _write_exported_models(directory: Path, source_weights: str) -> LifterSettings:
    """Record an export without its model, which is opened only after the use is checked."""
    ExportedMotionBertModels(
        runtime=RuntimeKind.ONNX,
        source_weights=source_weights,
        graph="lifter.onnx",
        architecture=MotionBertArchitecture(),
    ).write(directory)
    return LifterSettings(weights=WeightsSettings(name=str(directory)), execution=_ONNX_EXECUTION)


def _licensed(settings: LifterSettings) -> LifterSettings:
    return replace(settings, weights=replace(settings.weights, license=License.APACHE_2_0))


@pytest.mark.parametrize("runtime", RUNTIMES, ids=_runtime_name)
@pytest.mark.parametrize(
    ("expert", "expert_count"),
    [(VitPoseExpert.COCO, 1), (VitPoseExpert.COCO, 6), (VitPoseExpert.MPII, 6), (VitPoseExpert.COCO_WHOLEBODY, 6)],
)
def test_exported_vitpose_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime: ExportRuntime, expert: VitPoseExpert, expert_count: int
) -> None:
    settings: TopDownSettings = vitpose_settings(tmp_path, expert, expert_count)
    directory: Path = tmp_path / "export"
    exported_models: ExportedVitPoseModels = VitPoseExporter().export(settings, directory, runtime.export_settings)
    assert exported_models == ExportedVitPoseModels.read(directory)
    assert (exported_models.expert, exported_models.keypoint_count) == (expert, expert.layout.layout.size)
    server: InProcessTritonServer = runtime.serve(directory, monkeypatch)
    exported: TopDownSettings = runtime.load(settings, directory)
    # With the flip test, 3 persons run in batches of 4 and 2 crops; without it, 1 person is a batch of 1.
    for is_flip_test, person_count in ((True, 3), (False, 1)):
        actual, expected = (
            _estimate(replace(each, is_flip_test=is_flip_test), person_count) for each in (exported, settings)
        )
        np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-5)
        np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-2)
    assert set(server.requests) == (set() if runtime.kind is RuntimeKind.ONNX else {"tiny_estimator"})


@pytest.mark.parametrize("runtime", RUNTIMES, ids=_runtime_name)
def test_exported_rtmw3d_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime: ExportRuntime
) -> None:
    settings: TopDownSettings = rtmw3d_settings(tmp_path)
    directory: Path = tmp_path / "export"
    exported_models: ExportedRtmw3dModels = Rtmw3dExporter().export(settings, directory, runtime.export_settings)
    assert exported_models == ExportedRtmw3dModels.read(directory)
    assert (exported_models.input_width, exported_models.input_height) == (RTMW3D_WIDTH, RTMW3D_HEIGHT)
    server: InProcessTritonServer = runtime.serve(directory, monkeypatch)
    exported: TopDownSettings = runtime.load(settings, directory)
    for is_flip_test, person_count in ((True, 3), (False, 1)):
        actual, expected = (
            _estimate(replace(each, is_flip_test=is_flip_test), person_count) for each in (exported, settings)
        )
        np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-5)
        np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-6)
        assert actual.relative_depths is not None and expected.relative_depths is not None
        np.testing.assert_allclose(actual.relative_depths, expected.relative_depths, atol=1e-6)
    assert set(server.requests) == (set() if runtime.kind is RuntimeKind.ONNX else {"tiny_estimator"})
    with pytest.raises(ValueError, match="crops of 64x96, not 96x128"):
        TopDownLoader.load(replace(exported, input_width=96, input_height=128))
    with pytest.raises(ValueError, match="triton_model_name must be null"):
        TopDownLoader.load(replace(exported, triton_model_name="rtmw3d"))


@pytest.mark.parametrize("expert", list(VitPoseExpert))
def test_exported_model_runs_the_expert_of_the_settings(tmp_path: Path, expert: VitPoseExpert) -> None:
    settings: TopDownSettings = vitpose_settings(tmp_path, expert, 6)
    directory: Path = tmp_path / "export"
    exported_models: ExportedVitPoseModels = VitPoseExporter().export(settings, directory)
    model: ModelRuntime = ONNX.load(settings, directory).execution.open_model(directory, exported_models.graph)
    crops: torch.Tensor = torch.rand((5, 3, INPUT_HEIGHT, INPUT_WIDTH), generator=torch.Generator().manual_seed(0))
    heatmaps: torch.Tensor = model.run_tensors({VitPoseNetwork.INPUT_NAME: crops})["heatmaps"]
    for dataset_index in range(6):
        module: VitPoseNetwork = VitPoseNetwork.load(
            Path(settings.weights.name), tmp_path / "config.json", dataset_index
        )
        with torch.no_grad():
            difference: float = float((heatmaps - module(crops)).abs().max())
        assert (difference < 1e-5) == (dataset_index == expert.dataset_index)


@pytest.mark.parametrize("runtime", RUNTIMES, ids=_runtime_name)
@pytest.mark.parametrize("is_root_relative", [True, False])
def test_exported_motionbert_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime: ExportRuntime, is_root_relative: bool
) -> None:
    settings: LifterSettings = motionbert_settings(tmp_path, is_root_relative)
    directory: Path = tmp_path / "export"
    exported_models: ExportedMotionBertModels = MotionBertExporter().export(
        settings, directory, runtime.export_settings
    )
    assert exported_models == ExportedMotionBertModels.read(directory)
    assert exported_models.architecture == settings.parameters.architecture
    server: InProcessTritonServer = runtime.serve(directory, monkeypatch)
    exported: LifterSettings = runtime.load(settings, directory)
    # One frame, one whole clip, and two whole clips followed by a shorter one, in batches of 4 and 2 clips.
    for frames in (1, CLIP_LENGTH, 2 * CLIP_LENGTH + 5):
        torch.testing.assert_close(_lift(exported, frames), _lift(settings, frames), atol=1e-5, rtol=1e-5)
    assert set(server.requests) == (set() if runtime.kind is RuntimeKind.ONNX else {"tiny_lifter"})


def test_triton_models_are_named_after_the_weights_by_default(tmp_path: Path) -> None:
    settings: LifterSettings = motionbert_settings(tmp_path)
    exported_models: ExportedMotionBertModels = MotionBertExporter().export(
        settings, tmp_path / "export", OnnxExportSettings(runtime=RuntimeKind.TRITON)
    )
    assert exported_models.graph == "best_epoch_lifter"


def test_exports_load_only_with_settings_describing_them(tmp_path: Path) -> None:
    ExportedVitPoseModels(
        runtime=RuntimeKind.ONNX,
        source_weights="vitpose-plus-small",
        graph="estimator.onnx",
        expert=VitPoseExpert.COCO,
        keypoint_count=17,
        input_width=192,
        input_height=256,
    ).write(tmp_path)
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        weights=WeightsSettings(name=str(tmp_path)),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        execution=_ONNX_EXECUTION,
    )
    with pytest.raises(ValueError, match="exported for runtime onnx"):
        TopDownLoader.load(replace(settings, execution=RuntimeSettings(runtime=RuntimeKind.TRITON)))
    with pytest.raises(ValueError, match="coco expert, not mpii"):
        TopDownLoader.load(replace(settings, parameters={"expert": "mpii"}, layout=StandardLayout.MPII_16))
    with pytest.raises(ValueError, match="crops of 192x256, not 288x384"):
        TopDownLoader.load(replace(settings, input_width=288, input_height=384))
    lifter: LifterSettings = _write_exported_models(tmp_path, "motionbert-h36m")
    with pytest.raises(ValueError, match="was exported with"):
        LifterLoader.load(
            replace(lifter, parameters=MotionBertParameters(architecture=MotionBertArchitecture(depth=4)))
        )


def test_weights_that_are_not_exported_are_refused_by_the_other_runtimes() -> None:
    with pytest.raises(FileNotFoundError, match="no MotionBERT export"):
        LifterLoader.load(LifterSettings(weights=WeightsSettings(name="motionbert-h36m"), execution=_ONNX_EXECUTION))


def test_exports_record_the_triton_model_name_themselves() -> None:
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        weights=WeightsSettings(name="exports/vitpose"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        triton_model_name="vitpose",
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON),
    )
    with pytest.raises(ValueError, match="triton_model_name must be null"):
        TopDownLoader.load(settings)


def test_exports_have_the_license_of_the_weights_they_were_made_from(tmp_path: Path) -> None:
    # MotionBERT was trained on AMASS, which may not be used commercially.
    with pytest.raises(UseRestrictionError):
        LifterLoader.load(_write_exported_models(tmp_path, "motionbert-h36m"), _COMMERCIAL)
    with pytest.raises(ValueError, match="catalog"):
        LifterLoader.load(_licensed(_write_exported_models(tmp_path, "motionbert-h36m")))
    # Local weights without a declared license are refused; with one, only the missing model stops the export.
    local: LifterSettings = _write_exported_models(tmp_path, "/data/best_epoch.bin")
    with pytest.raises(UseRestrictionError):
        LifterLoader.load(local, _COMMERCIAL)
    with pytest.raises(FileNotFoundError, match=r"lifter\.onnx"):
        LifterLoader.load(_licensed(local), _COMMERCIAL)


def test_only_pytorch_checkpoints_of_the_backend_are_exported(tmp_path: Path) -> None:
    rtmpose: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name="rtmpose-m-body7-256x192"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        execution=_ONNX_EXECUTION,
    )
    with pytest.raises(ValueError, match="vitpose backend"):
        VitPoseExporter().export(rtmpose, tmp_path)
    with pytest.raises(ValueError, match="rtmw3d backend"):
        Rtmw3dExporter().export(rtmpose, tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        VitPoseExporter().export(replace(rtmpose, backend=TopDownBackend.VITPOSE), tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        MotionBertExporter().export(
            LifterSettings(weights=WeightsSettings(name="motionbert-h36m"), execution=_ONNX_EXECUTION), tmp_path
        )
    with pytest.raises(UseRestrictionError):
        MotionBertExporter().export(
            LifterSettings(weights=WeightsSettings(name="motionbert-h36m")),
            tmp_path / "refused",
            model_downloader=_COMMERCIAL,
        )
    assert not (tmp_path / "refused").exists()
