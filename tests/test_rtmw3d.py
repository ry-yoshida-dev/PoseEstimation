import importlib
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import numpy as np
import pytest
import torch
from array_type import BoolArray, FloatArray
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, Precision, RuntimeSettings, TorchDevicePlacement, TorchModelRuntime
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from PIL import Image
from tiny_checkpoints import rtmw3d_settings

from pose_estimation import (
    COCO_17,
    CocoKeypoint,
    CropSettings,
    ImageCoordinateSpace,
    PoseBatch,
    Rtmw3dArchitecture,
    Rtmw3dParameters,
    StandardLayout,
    TopDownBackend,
    TopDownLoader,
    TopDownPoseEstimator,
    TopDownSettings,
)
from pose_estimation.models.top_down.backends.rtmw3d.keypoint_decoder import Rtmw3dKeypointDecoder
from pose_estimation.models.top_down.backends.rtmw3d.network import Rtmw3dNetwork
from pose_estimation.models.top_down.crop_keypoints import CropKeypoints

_WIDTH: int = 96
_HEIGHT: int = 128
_PARAMETERS: Rtmw3dParameters = Rtmw3dParameters()


class DepthCodec(Protocol):
    def decode(self, x: FloatArray, y: FloatArray, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]: ...


def _mmpose_codec(input_size: tuple[int, int, int]) -> DepthCodec:
    # Vendored verbatim from mmpose 759b39c, loaded as a module so that it stays out of the type checkers.
    module: ModuleType = importlib.import_module("reference.mmpose_simcc_3d")
    return cast(DepthCodec, module.SimCC3DLabel(input_size, _PARAMETERS.simcc_split_ratio, _PARAMETERS.depth_range))


class BrightestPixelSimcc3d(torch.nn.Module):
    """
    Stand-in for RTMW3D: columns and rows peak at the brightest pixel, and keypoint ``k`` at depth bin ``288 + k``.
    """

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gray: torch.Tensor = crops.mean(dim=1)
        count: int = COCO_17.size
        columns: torch.Tensor = gray.amax(dim=1).repeat_interleave(2, dim=-1)[:, None].expand(-1, count, -1)
        rows: torch.Tensor = gray.amax(dim=2).repeat_interleave(2, dim=-1)[:, None].expand(-1, count, -1)
        depths: torch.Tensor = torch.eye(_PARAMETERS.depth_bin_count, device=crops.device)[288 : 288 + count]
        return columns, rows, depths.expand(len(crops), -1, -1)


def make_estimator(body_parts: tuple[str, ...] = (), batch_size: int = 64) -> TopDownPoseEstimator:
    decoder: Rtmw3dKeypointDecoder = Rtmw3dKeypointDecoder(_WIDTH, _HEIGHT, _PARAMETERS)
    return TopDownPoseEstimator(
        settings=TopDownSettings(
            backend=TopDownBackend.RTMW3D,
            weights=WeightsSettings(name="stand-in"),
            layout=StandardLayout.COCO_17,
            body_parts=body_parts,
            input_width=_WIDTH,
            input_height=_HEIGHT,
            cropping=CropSettings(padding=1.0),
            execution=RuntimeSettings(batch_size=batch_size),
        ),
        model=TorchModelRuntime(
            BrightestPixelSimcc3d(),
            TorchDevicePlacement(Device.CPU, Precision.FLOAT32),
            (Rtmw3dNetwork.INPUT_NAME,),
            decoder.output_names,
        ),
        decoder=decoder,
        license=UNDECLARED_LICENSE,
    )


def _outputs(seed: int) -> dict[str, torch.Tensor]:
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    bins: dict[str, int] = {"simcc_x": 2 * _WIDTH, "simcc_y": 2 * _HEIGHT, "simcc_z": _PARAMETERS.depth_bin_count}
    outputs: dict[str, torch.Tensor] = {
        name: torch.randn((3, COCO_17.size, count), generator=generator) for name, count in bins.items()
    }
    outputs["simcc_x"][1, 3] = -1.0  # Not found.
    return outputs


def test_keypoints_and_depths_match_mmpose() -> None:
    outputs: dict[str, torch.Tensor] = _outputs(0)
    expected, _, scores = _mmpose_codec((_WIDTH, _HEIGHT, _PARAMETERS.depth_bin_count // 2)).decode(
        *(outputs[name].numpy().copy() for name in ("simcc_x", "simcc_y", "simcc_z"))
    )
    keypoints: CropKeypoints = Rtmw3dKeypointDecoder(_WIDTH, _HEIGHT, _PARAMETERS).decode(outputs)
    is_valid: BoolArray = scores > 0.0
    np.testing.assert_array_equal(keypoints.is_valid.numpy(), is_valid)
    assert not is_valid[1, 3]
    pixels: FloatArray = keypoints.fractions.numpy() * np.asarray([_WIDTH, _HEIGHT])
    np.testing.assert_allclose(pixels[is_valid], expected[is_valid][:, :2], atol=1e-4)
    assert keypoints.relative_depths is not None
    np.testing.assert_allclose(keypoints.relative_depths.numpy()[is_valid], expected[is_valid][:, 2], atol=1e-6)


def test_mirrored_depths_swap_sides_only() -> None:
    outputs: dict[str, torch.Tensor] = _outputs(1)
    swapped: torch.Tensor = torch.from_numpy(COCO_17.flip_permutation.copy())
    unflipped: dict[str, torch.Tensor] = Rtmw3dKeypointDecoder(_WIDTH, _HEIGHT, _PARAMETERS).unflip(outputs, swapped)
    torch.testing.assert_close(unflipped["simcc_z"], outputs["simcc_z"][:, swapped])
    torch.testing.assert_close(unflipped["simcc_x"], outputs["simcc_x"][:, swapped].flip(-1))


def test_depth_scores_of_another_range_are_refused() -> None:
    outputs: dict[str, torch.Tensor] = _outputs(2)
    outputs["simcc_z"] = outputs["simcc_z"][:, :, :100]
    with pytest.raises(ValueError, match="depth scores must have shape"):
        Rtmw3dKeypointDecoder(_WIDTH, _HEIGHT, _PARAMETERS).decode(outputs)


@pytest.mark.parametrize("body_parts", [(), ("right_arm",)])
def test_depths_stay_on_the_rows_of_the_boxes(body_parts: tuple[str, ...]) -> None:
    pixels: np.ndarray = np.zeros((240, 320, 3), dtype=np.uint8)
    pixels[70, 40] = 255
    # The second box lies outside the image, so it has no keypoint and no depth.
    boxes: FloatArray = np.asarray([[10.0, 20.0, 106.0, 148.0], [900.0, 900.0, 996.0, 1028.0], [0.0, 0.0, 96.0, 128.0]])
    estimator: TopDownPoseEstimator = make_estimator(body_parts, batch_size=2)
    poses: PoseBatch[ImageCoordinateSpace] = estimator.estimate_boxes(
        [Image.fromarray(pixels)], Boxes2D(boxes, Box2DFormat.XYXY)
    )
    np.testing.assert_array_equal(poses.is_valid.all(axis=1), [True, False, True])
    indices: list[int] = (
        [CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST]
        if body_parts
        else list(CocoKeypoint)
    )
    # Bin 288 of 576 lies at the hips.
    expected: FloatArray = np.asarray(indices) / 288.0 * _PARAMETERS.depth_range
    assert poses.relative_depths is not None
    np.testing.assert_allclose(poses.relative_depths[[0, 2]], np.stack([expected, expected]), atol=1e-6)
    assert np.isnan(poses.relative_depths[1]).all()


def test_no_person_still_has_depths() -> None:
    estimator: TopDownPoseEstimator = make_estimator()
    assert estimator.has_relative_depths
    poses: PoseBatch[ImageCoordinateSpace] = estimator.estimate_boxes(
        [Image.new("RGB", (32, 32))],
        Boxes2D(np.empty((0, 4)), Box2DFormat.XYXY),
        RowGroups.from_counts(np.asarray([0], dtype=np.int64)),
    )
    assert poses.has_relative_depths
    assert poses.relative_depths is not None
    assert poses.relative_depths.shape == (0, COCO_17.size)


def test_checkpoints_load_strictly(tmp_path: Path) -> None:
    settings: TopDownSettings = rtmw3d_settings(tmp_path)
    crops: torch.Tensor = torch.rand((3, 3, settings.input_height, settings.input_width))
    estimator: TopDownPoseEstimator = TopDownLoader.load(settings)
    outputs = estimator.model.run_tensors({Rtmw3dNetwork.INPUT_NAME: crops})
    assert {name: tuple(scores.shape) for name, scores in outputs.items()} == {
        "simcc_x": (3, 17, 128),
        "simcc_y": (3, 17, 192),
        "simcc_z": (3, 17, 72),
    }
    # Persons do not influence each other.
    alone = estimator.model.run_tensors({Rtmw3dNetwork.INPUT_NAME: crops[1:2]})
    torch.testing.assert_close(alone["simcc_z"][0], outputs["simcc_z"][1], atol=1e-5, rtol=1e-4)
    with pytest.raises(RuntimeError):
        TopDownLoader.load(replace(settings, parameters={"depth_bin_count": 72}))
    with pytest.raises(ValueError, match="multiples of 32"):
        TopDownLoader.load(replace(settings, input_width=80))


def test_numbers_must_be_positive_and_finite() -> None:
    with pytest.raises(ValueError, match="depth_range"):
        Rtmw3dParameters(depth_range=float("nan"))
    with pytest.raises(ValueError, match="depth_bin_count"):
        Rtmw3dParameters(depth_bin_count=0)
    with pytest.raises(ValueError, match="architecture"):
        Rtmw3dArchitecture(widen_factor=0.0)
