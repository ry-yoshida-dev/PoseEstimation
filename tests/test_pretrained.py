import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from PIL import Image

from pose_estimation import ImageCoordinateSpace, PoseBatch
from pose_estimation.models.bottom_up import BottomUpLoader, RtmoPoseEstimator
from pose_estimation.models.lifting import LifterLoader, MotionBertLifter
from pose_estimation.models.top_down import TopDownLoader, TopDownPoseEstimator
from pose_estimation.presets import BOTTOM_UP_PRESETS, LIFTER_PRESETS, TOP_DOWN_PRESETS

type ImagePoses = PoseBatch[ImageCoordinateSpace]

# These tests download real weights (verified against the catalog digests) and only check that they load and run;
# parity with the reference implementations' outputs is still pending. Run them with --run-pretrained.
pytestmark = pytest.mark.pretrained


def _image() -> Image.Image:
    pixels: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]] = np.random.default_rng(0).integers(
        0, 256, (360, 480, 3), dtype=np.uint8
    )
    return Image.fromarray(pixels)


@pytest.mark.parametrize("name", ["top_down/vitpose/base_simple", "top_down/rtmpose/m_body7_256x192"])
def test_top_down_weights_load_and_run(name: str) -> None:
    estimator: TopDownPoseEstimator = TopDownLoader.load(TOP_DOWN_PRESETS.load(name))
    boxes: Boxes2D[FloatArray] = Boxes2D(
        np.asarray([[100.0, 40.0, 260.0, 340.0], [0.0, 0.0, 480.0, 360.0]]), Box2DFormat.XYXY
    )
    poses: ImagePoses = estimator.estimate_boxes([_image()], boxes)
    assert poses.coordinates.shape == (2, 17, 2)
    assert np.isfinite(poses.coordinates[poses.is_valid]).all()


def test_rtmw3d_weights_load_and_estimate_depths() -> None:
    estimator: TopDownPoseEstimator = TopDownLoader.load(TOP_DOWN_PRESETS.load("top_down/rtmw3d/l_cocktail14_384x288"))
    boxes: Boxes2D[FloatArray] = Boxes2D(np.asarray([[100.0, 40.0, 260.0, 340.0]]), Box2DFormat.XYXY)
    poses: ImagePoses = estimator.estimate_boxes([_image()], boxes)
    assert poses.coordinates.shape == (1, 133, 2)
    assert poses.relative_depths is not None
    assert (np.abs(poses.relative_depths[poses.is_valid]) <= 2.18).all()


def test_rtmo_weights_load_and_run() -> None:
    estimator: RtmoPoseEstimator = BottomUpLoader.load(BOTTOM_UP_PRESETS.load("bottom_up/rtmo/s_body7_640x640"))
    poses: ImagePoses = estimator.estimate_images([_image(), _image()])
    assert len(poses) == 2
    assert poses.coordinates.shape[1:] == (17, 2)


def test_motionbert_weights_load_and_run() -> None:
    lifter: MotionBertLifter = LifterLoader.load(LIFTER_PRESETS.load("lifting/motionbert/h36m"))
    generator: torch.Generator = torch.Generator().manual_seed(0)
    keypoints: torch.Tensor = torch.rand((2, 250, 17, 2), generator=generator) * 200.0 + 100.0
    lifted: torch.Tensor = lifter.lift_tensors(keypoints, torch.ones((2, 250, 17)), (480.0, 360.0))
    assert lifted.shape == (2, 250, 17, 3)
    assert torch.isfinite(lifted).all()
