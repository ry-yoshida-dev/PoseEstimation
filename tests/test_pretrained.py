import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from PIL import Image

from pose_estimation.models.bottom_up import BottomUpMethod, BottomUpPoseEstimator
from pose_estimation.models.lifting import LifterMethod, PoseLifter
from pose_estimation.models.top_down import TopDownMethod, TopDownPoseEstimator
from pose_estimation.poses import PackedPoseBatch
from pose_estimation.presets import BOTTOM_UP_PRESETS, LIFTER_PRESETS, TOP_DOWN_PRESETS

# These tests download real weights (verified against the catalog digests) and only check that they load and run;
# parity with the reference implementations' outputs is still pending. Run them with --run-pretrained.
pytestmark = pytest.mark.pretrained


def _image() -> Image.Image:
    pixels: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]] = np.random.default_rng(0).integers(
        0, 256, (360, 480, 3), dtype=np.uint8
    )
    return Image.fromarray(pixels)


@pytest.mark.parametrize(
    ("method", "name"), [(TopDownMethod.VITPOSE, "base_simple"), (TopDownMethod.RTMPOSE, "m_body7_256x192")]
)
def test_top_down_weights_load_and_run(method: TopDownMethod, name: str) -> None:
    estimator: TopDownPoseEstimator = TOP_DOWN_PRESETS.load(method, name).build()
    boxes: Boxes2D = Boxes2D.register(
        np.asarray([[100.0, 40.0, 260.0, 340.0], [0.0, 0.0, 480.0, 360.0]]), Box2DFormat.XYXY
    )
    poses: PackedPoseBatch = estimator.estimate_boxes([_image()], boxes)
    assert poses.coordinates.shape == (2, 17, 2)
    assert np.isfinite(poses.coordinates[poses.is_valid]).all()


def test_rtmo_weights_load_and_run() -> None:
    estimator: BottomUpPoseEstimator = BOTTOM_UP_PRESETS.load(BottomUpMethod.RTMO, "s_body7_640x640").build()
    poses: PackedPoseBatch = estimator.estimate_images([_image(), _image()])
    assert poses.image_count == 2
    assert poses.coordinates.shape[1:] == (17, 2)


def test_motionbert_weights_load_and_run() -> None:
    lifter: PoseLifter = LIFTER_PRESETS.load(LifterMethod.MOTIONBERT, "h36m").build()
    generator: torch.Generator = torch.Generator().manual_seed(0)
    keypoints: torch.Tensor = torch.rand((2, 250, 17, 2), generator=generator) * 200.0 + 100.0
    lifted: torch.Tensor = lifter.lift_tensors(keypoints, torch.ones((2, 250, 17)), (480.0, 360.0))
    assert lifted.shape == (2, 250, 17, 3)
    assert torch.isfinite(lifted).all()
