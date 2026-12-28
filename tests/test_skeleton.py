import numpy as np
import pytest
from color import CategoricalPalette

from pose_estimation import (
    COCO_17,
    COCO_WHOLEBODY_133,
    FACE_68,
    HAND_21,
    BodyPart,
    KeypointLayout,
    Side,
    StandardLayout,
)
from pose_estimation.visualization import ColorMode, PartScales, PoseStyle
from pose_estimation.visualization.skeleton import Skeleton


def test_whole_body_hands_and_face_are_finer_than_the_body() -> None:
    style = PoseStyle(part_scales=PartScales(hands=0.4, face=0.25))
    skeleton = Skeleton.prepare(COCO_WHOLEBODY_133, style)
    hands = COCO_WHOLEBODY_133.indices_of(BodyPart.HANDS)
    face = COCO_WHOLEBODY_133.indices_of(BodyPart.FACE)
    body = COCO_WHOLEBODY_133.indices_of(BodyPart.LEGS)
    np.testing.assert_array_equal(skeleton.keypoint_scales[hands], 0.4)
    np.testing.assert_array_equal(skeleton.keypoint_scales[face], 0.25)
    np.testing.assert_array_equal(skeleton.keypoint_scales[body], 1.0)
    is_hand_edge = np.isin(skeleton.edge_indices, hands).all(axis=1)
    np.testing.assert_array_equal(skeleton.edge_scales[is_hand_edge], 0.4)


def test_an_edge_between_parts_is_as_fine_as_the_finer_one() -> None:
    skeleton = Skeleton.prepare(COCO_17, PoseStyle(part_scales=PartScales(head=0.5)))
    is_neck_edge = np.isin(skeleton.edge_indices, COCO_17.indices_of(BodyPart.HEAD)).sum(axis=1) == 1
    assert is_neck_edge.any()
    np.testing.assert_array_equal(skeleton.edge_scales[is_neck_edge], 0.5)


@pytest.mark.parametrize("layout", [FACE_68, HAND_21])
def test_part_spanning_the_whole_layout_is_not_scaled(layout: KeypointLayout) -> None:
    skeleton = Skeleton.prepare(layout, PoseStyle())
    np.testing.assert_array_equal(skeleton.keypoint_scales, 1.0)


def test_side_colors_follow_the_layout() -> None:
    style = PoseStyle()
    skeleton = Skeleton.prepare(COCO_17, style)
    colors = skeleton.edge_colors(np.arange(2))
    assert colors.shape == (2, len(COCO_17.edges), 3)
    expected = CategoricalPalette.from_colors([style.side_palette.color_of(side) for side in COCO_17.edge_sides()]).rgb
    np.testing.assert_array_equal(colors[1], expected)
    left = COCO_17.indices_on(Side.LEFT)
    np.testing.assert_array_equal(
        skeleton.keypoint_colors(np.arange(1))[0, left],
        np.repeat(CategoricalPalette.from_colors([style.side_palette.left]).rgb, len(left), 0),
    )


def test_instance_colors_cycle_the_palette() -> None:
    style = PoseStyle(color_mode=ColorMode.BY_INSTANCE)
    skeleton = Skeleton.prepare(COCO_17, style)
    palette = style.palette.rgb
    colors = skeleton.keypoint_colors(np.asarray([0, 1, len(palette)], dtype=np.intp))
    np.testing.assert_array_equal(colors[:, 0], palette[[0, 1, 0]])
    assert (colors == colors[:, :1]).all()


def test_body_part_colors_use_the_most_specific_part() -> None:
    style = PoseStyle(color_mode=ColorMode.BY_BODY_PART)
    skeleton = Skeleton.prepare(HAND_21, style)
    thumb = HAND_21.indices_of(BodyPart.THUMB)
    index_finger = HAND_21.indices_of(BodyPart.INDEX_FINGER)
    keys = skeleton.keypoint_color_keys
    assert len(set(keys[thumb].tolist())) == 1
    assert keys[thumb[-1]] != keys[index_finger[-1]]


@pytest.mark.parametrize("standard", list(StandardLayout))
@pytest.mark.parametrize("mode", list(ColorMode))
def test_every_layout_prepares_in_every_mode(standard: StandardLayout, mode: ColorMode) -> None:
    layout = standard.layout
    skeleton = Skeleton.prepare(layout, PoseStyle(color_mode=mode))
    assert skeleton.edge_colors(np.arange(3)).shape == (3, len(layout.edges), 3)
    assert skeleton.keypoint_colors(np.arange(3)).shape == (3, layout.size, 3)
    assert (skeleton.keypoint_scales > 0).all()
