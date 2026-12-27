import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import (
    GraphExportSettings,
    GraphRuntime,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    RuntimeKind,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from license_kit import IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader
from PIL import Image
from tiny_checkpoints import CLIP_LENGTH, INPUT_HEIGHT, INPUT_WIDTH, motionbert_settings, vitpose_settings

from pose_estimation import ImageCoordinateSpace, PoseBatch, StandardLayout
from pose_estimation.models.lifting import LifterSettings, MotionBertArchitecture
from pose_estimation.models.lifting.backends.motionbert.export import MotionBertExporter, MotionBertExportManifest
from pose_estimation.models.top_down import TopDownBackend, TopDownSettings
from pose_estimation.models.top_down.backends.vitpose import VitPoseExpert
from pose_estimation.models.top_down.backends.vitpose.export import VitPoseExporter, VitPoseExportManifest
from pose_estimation.models.top_down.backends.vitpose.graph import VitPoseGraph

URL: str = "localhost:8000"
_ONNX_ON_CPU: OnnxRuntimeOptions = OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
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
    def export_settings(self) -> GraphExportSettings:
        return GraphExportSettings(runtime=self.kind, triton_model_name_prefix="tiny")

    def serve(self, directory: Path, monkeypatch: pytest.MonkeyPatch) -> InProcessTritonServer:
        server: InProcessTritonServer = InProcessTritonServer(
            directory / VitPoseExportManifest.TRITON_REPOSITORY_DIRECTORY, self.protocol, URL
        )
        monkeypatch.setitem(sys.modules, self.protocol.client_module, server.client_module())
        return server

    def load[SettingsT: (TopDownSettings, LifterSettings)](self, settings: SettingsT, directory: Path) -> SettingsT:
        return replace(
            settings,
            weights=str(directory),
            runtime=self.kind,
            onnx_runtime=_ONNX_ON_CPU,
            triton_url=URL,
            triton_protocol=self.protocol,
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
    return settings.build().estimate_boxes([image], boxes)


def _lift(settings: LifterSettings, frames: int) -> torch.Tensor:
    generator: torch.Generator = torch.Generator().manual_seed(frames)
    keypoints: torch.Tensor = torch.rand((3, frames, 17, 2), generator=generator) * 300.0
    scores: torch.Tensor = torch.rand((3, frames, 17), generator=generator)
    return settings.build().lift_tensors(keypoints, scores, (640.0, 360.0))


def _write_onnx_manifest(directory: Path, source_weights: str) -> LifterSettings:
    """Record an export without its graph, which is opened only after the use is assessed."""
    MotionBertExportManifest(
        runtime=RuntimeKind.ONNX,
        source_weights=source_weights,
        graph="lifter.onnx",
        architecture=MotionBertArchitecture(),
    ).write(directory)
    return LifterSettings(weights=str(directory), runtime=RuntimeKind.ONNX, onnx_runtime=_ONNX_ON_CPU)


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
    manifest: VitPoseExportManifest = VitPoseExporter().export(settings, directory, runtime.export_settings)
    assert manifest == VitPoseExportManifest.read(directory)
    assert (manifest.expert, manifest.keypoint_count) == (expert, expert.layout.layout.size)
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


@pytest.mark.parametrize("expert", list(VitPoseExpert))
def test_exported_graph_runs_the_expert_of_the_settings(tmp_path: Path, expert: VitPoseExpert) -> None:
    settings: TopDownSettings = vitpose_settings(tmp_path, expert, 6)
    directory: Path = tmp_path / "export"
    manifest: VitPoseExportManifest = VitPoseExporter().export(settings, directory)
    graph: GraphRuntime = ONNX.load(settings, directory).open_graph(directory, manifest.graph)
    crops: torch.Tensor = torch.rand((5, 3, INPUT_HEIGHT, INPUT_WIDTH), generator=torch.Generator().manual_seed(0))
    heatmaps: torch.Tensor = graph.run_tensors({VitPoseGraph.INPUT_NAME: crops})["heatmaps"]
    for dataset_index in range(6):
        module: VitPoseGraph = VitPoseGraph.load(Path(settings.weights), tmp_path / "config.json", dataset_index)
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
    manifest: MotionBertExportManifest = MotionBertExporter().export(settings, directory, runtime.export_settings)
    assert manifest == MotionBertExportManifest.read(directory)
    assert manifest.architecture == settings.backend_parameters.architecture
    server: InProcessTritonServer = runtime.serve(directory, monkeypatch)
    exported: LifterSettings = runtime.load(settings, directory)
    # One frame, one whole clip, and two whole clips followed by a shorter one, in batches of 4 and 2 clips.
    for frames in (1, CLIP_LENGTH, 2 * CLIP_LENGTH + 5):
        torch.testing.assert_close(_lift(exported, frames), _lift(settings, frames), atol=1e-5, rtol=1e-5)
    assert set(server.requests) == (set() if runtime.kind is RuntimeKind.ONNX else {"tiny_lifter"})


def test_triton_models_are_named_after_the_weights_by_default(tmp_path: Path) -> None:
    settings: LifterSettings = motionbert_settings(tmp_path)
    manifest: MotionBertExportManifest = MotionBertExporter().export(
        settings, tmp_path / "export", GraphExportSettings(runtime=RuntimeKind.TRITON)
    )
    assert manifest.graph == "best_epoch_lifter"


def test_exports_load_only_with_settings_describing_them(tmp_path: Path) -> None:
    VitPoseExportManifest(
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
        weights=str(tmp_path),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        runtime=RuntimeKind.ONNX,
        onnx_runtime=_ONNX_ON_CPU,
    )
    with pytest.raises(ValueError, match="exported for runtime onnx"):
        replace(settings, runtime=RuntimeKind.TRITON).build()
    with pytest.raises(ValueError, match="coco expert, not mpii"):
        replace(settings, parameters={"expert": "mpii"}, layout=StandardLayout.MPII_16).build()
    with pytest.raises(ValueError, match="crops of 192x256, not 288x384"):
        replace(settings, input_width=288, input_height=384).build()
    lifter: LifterSettings = _write_onnx_manifest(tmp_path, "motionbert-h36m")
    with pytest.raises(ValueError, match="was exported with"):
        replace(lifter, parameters={"architecture": {"depth": 4}}).build()


def test_weights_that_are_not_exported_are_refused_by_the_other_runtimes() -> None:
    with pytest.raises(FileNotFoundError, match="no MotionBERT export"):
        LifterSettings(weights="motionbert-h36m", runtime=RuntimeKind.ONNX, onnx_runtime=_ONNX_ON_CPU).build()


def test_exports_record_the_triton_model_name_themselves() -> None:
    with pytest.raises(ValueError, match="triton_model_name must be null"):
        TopDownSettings(
            backend=TopDownBackend.VITPOSE,
            weights="exports/vitpose",
            layout=StandardLayout.COCO_17,
            input_width=192,
            input_height=256,
            runtime=RuntimeKind.TRITON,
            triton_model_name="vitpose",
        )


def test_exports_are_assessed_by_the_weights_they_were_made_from(tmp_path: Path) -> None:
    # MotionBERT was trained on AMASS, which may not be used commercially.
    with pytest.raises(UseRestrictionError):
        _write_onnx_manifest(tmp_path, "motionbert-h36m").build(_COMMERCIAL)
    with pytest.raises(ValueError, match="catalog"):
        replace(_write_onnx_manifest(tmp_path, "motionbert-h36m"), weights_license=License.APACHE_2_0).build()
    # Local weights without a declared license are refused; with one, only the missing graph stops the export.
    local: LifterSettings = _write_onnx_manifest(tmp_path, "/data/best_epoch.bin")
    with pytest.raises(UseRestrictionError):
        local.build(_COMMERCIAL)
    with pytest.raises(FileNotFoundError, match=r"lifter\.onnx"):
        replace(local, weights_license=License.APACHE_2_0).build(_COMMERCIAL)


def test_only_pytorch_checkpoints_of_the_backend_are_exported(tmp_path: Path) -> None:
    rtmpose: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights="rtmpose-m-body7-256x192",
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
        runtime=RuntimeKind.ONNX,
        onnx_runtime=_ONNX_ON_CPU,
    )
    with pytest.raises(ValueError, match="vitpose backend"):
        VitPoseExporter().export(rtmpose, tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        VitPoseExporter().export(replace(rtmpose, backend=TopDownBackend.VITPOSE), tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        MotionBertExporter().export(LifterSettings(weights="motionbert-h36m", runtime=RuntimeKind.ONNX), tmp_path)
    with pytest.raises(UseRestrictionError):
        MotionBertExporter().export(
            LifterSettings(weights="motionbert-h36m"), tmp_path / "refused", model_downloader=_COMMERCIAL
        )
    assert not (tmp_path / "refused").exists()
