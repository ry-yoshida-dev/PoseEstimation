import re

import numpy as np
import pytest
from mmpose_reference import MMPOSE_DATASETS

from pose_estimation import (
    COCO_17,
    COCO_WHOLEBODY_133,
    FACE_68,
    HALPE_26,
    HAND_21,
    HUMAN36M_17,
    OPENPOSE_BODY_25,
    BodyPart,
    CocoKeypoint,
    EdgeSidePolicy,
    Human36mKeypoint,
    KeypointLayout,
    LateralName,
    Side,
    StandardLayout,
    WholeBodyKeypoint,
)

EXPECTED_SIZES: dict[StandardLayout, int] = {
    StandardLayout.COCO_17: 17,
    StandardLayout.COCO_WHOLEBODY_133: 133,
    StandardLayout.HALPE_26: 26,
    StandardLayout.MPII_16: 16,
    StandardLayout.HUMAN36M_17: 17,
    StandardLayout.OPENPOSE_BODY_25: 25,
    StandardLayout.HAND_21: 21,
    StandardLayout.FACE_68: 68,
}
# The face is eight contours (jawline, two eyebrows, nose, two eyes, outer and inner lips); whole-body adds them and
# both hands to the body skeleton.
EXPECTED_COMPONENTS: dict[StandardLayout, int] = {layout: 1 for layout in StandardLayout} | {
    StandardLayout.FACE_68: 8,
    StandardLayout.COCO_WHOLEBODY_133: 11,
}
BODY_LAYOUTS: tuple[StandardLayout, ...] = (
    StandardLayout.COCO_17,
    StandardLayout.COCO_WHOLEBODY_133,
    StandardLayout.HALPE_26,
    StandardLayout.MPII_16,
    StandardLayout.HUMAN36M_17,
    StandardLayout.OPENPOSE_BODY_25,
)
# OpenPose doc/02_output.md, POSE_BODY_25_BODY_PARTS without "Background".
OPENPOSE_BODY_25_NAMES: tuple[str, ...] = (
    "Nose", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow", "LWrist", "MidHip", "RHip", "RKnee",
    "RAnkle", "LHip", "LKnee", "LAnkle", "REye", "LEye", "REar", "LEar", "LBigToe", "LSmallToe", "LHeel", "RBigToe",
    "RSmallToe", "RHeel",
)  # fmt: skip
# OpenPose include/openpose/pose/poseParametersRender.hpp, POSE_BODY_25_PAIRS_RENDER_GPU.
OPENPOSE_BODY_25_PAIRS: tuple[int, ...] = (
    1, 8, 1, 2, 1, 5, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11, 8, 12, 12, 13, 13, 14, 1, 0, 0, 15, 15, 17, 0, 16,
    16, 18, 14, 19, 19, 20, 14, 21, 11, 22, 22, 23, 11, 24,
)  # fmt: skip
OPENPOSE_PREFIXES: dict[str, str] = {"R": "right_", "L": "left_"}


def undirected(pairs: object) -> set[frozenset[int]]:
    return {frozenset((int(start), int(end))) for start, end in np.asarray(pairs).reshape(-1, 2)}


def component_count(layout: KeypointLayout) -> int:
    parents: list[int] = list(range(layout.size))

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    for edge in layout.edges:
        parents[root(edge.start)] = root(edge.end)
    return len({root(index) for index in range(layout.size)})


@pytest.fixture(params=list(StandardLayout), ids=[layout.value for layout in StandardLayout])
def standard(request: pytest.FixtureRequest) -> StandardLayout:
    layout: StandardLayout = request.param
    return layout


def test_standard_layout_names_and_sizes(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    assert layout.name == standard.value
    assert StandardLayout(layout.name).layout is layout
    assert layout.size == len(layout) == EXPECTED_SIZES[standard]
    assert layout.reference


def test_names_are_unique_snake_case_and_index_ordered(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    assert len(set(layout.names)) == layout.size
    assert all(re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", name) for name in layout.names)
    for index, keypoint in enumerate(layout.keypoints):
        assert int(keypoint) == index
        assert layout.index_of(keypoint) == layout.index_of(layout.names[index]) == index
        assert layout.keypoint_at(index) is keypoint


def test_edges_are_valid_unique_and_connect_every_keypoint(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    indices = layout.edge_indices
    assert indices.shape == (len(layout.edges), 2)
    assert np.all((indices >= 0) & (indices < layout.size))
    assert np.all(indices[:, 0] != indices[:, 1])
    assert len(undirected(indices)) == len(layout.edges)
    assert set(np.unique(indices).tolist()) == set(range(layout.size))
    assert component_count(layout) == EXPECTED_COMPONENTS[standard]


def test_flip_permutation_is_involutive_and_side_consistent(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    permutation = layout.flip_permutation
    assert sorted(permutation.tolist()) == list(range(layout.size))
    np.testing.assert_array_equal(permutation[permutation], np.arange(layout.size))
    for index, mirror in enumerate(permutation.tolist()):
        assert layout.sides[mirror] is layout.sides[index].mirrored
        assert layout.names[mirror] == LateralName.mirror(layout.names[index])
    for left, right in layout.flip_pairs:
        assert layout.sides[left] is Side.LEFT
        assert layout.sides[right] is Side.RIGHT
    assert len(layout.flip_pairs) == layout.indices_on(Side.LEFT).size == layout.indices_on(Side.RIGHT).size


@pytest.mark.parametrize("standard", list(MMPOSE_DATASETS), ids=[layout.value for layout in MMPOSE_DATASETS])
def test_layout_matches_mmpose(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    reference = MMPOSE_DATASETS[standard]
    assert len(reference.names) == layout.size
    if standard in (
        StandardLayout.COCO_17,
        StandardLayout.HALPE_26,
        StandardLayout.MPII_16,
        StandardLayout.HUMAN36M_17,
    ):
        assert layout.names == reference.names
    assert {frozenset(pair) for pair in layout.flip_pairs} == undirected(reference.swaps)
    assert undirected(reference.links) <= undirected(layout.edge_indices)
    assert layout.oks_sigmas == (reference.sigmas or None)


def test_whole_body_adds_only_face_edges_to_mmpose() -> None:
    reference = MMPOSE_DATASETS[StandardLayout.COCO_WHOLEBODY_133]
    extra = undirected(COCO_WHOLEBODY_133.edge_indices) - undirected(reference.links)
    assert extra == {frozenset((edge.start + 23, edge.end + 23)) for edge in FACE_68.edges}
    assert COCO_WHOLEBODY_133.names[:23] == reference.names[:23]


def test_openpose_body25_matches_openpose() -> None:
    expected: list[str] = []
    for name in OPENPOSE_BODY_25_NAMES:
        prefix: str = OPENPOSE_PREFIXES.get(name[0], "") if name[1].isupper() else ""
        stem: str = name[1:] if prefix else name
        expected.append(prefix + re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower())
    assert OPENPOSE_BODY_25.names == tuple(expected)
    assert undirected(OPENPOSE_BODY_25.edge_indices) == undirected(OPENPOSE_BODY_25_PAIRS)
    assert OPENPOSE_BODY_25.oks_sigmas is None


def test_whole_body_blocks_repeat_face_and_hand_layouts() -> None:
    names = COCO_WHOLEBODY_133.names
    assert names[17:23] == (
        "left_big_toe",
        "left_small_toe",
        "left_heel",
        "right_big_toe",
        "right_small_toe",
        "right_heel",
    )
    assert names[23:91] == FACE_68.names
    assert names[91:112] == tuple("left_hand_" + name for name in HAND_21.names)
    assert names[112:133] == tuple("right_hand_" + name for name in HAND_21.names)
    assert COCO_WHOLEBODY_133.oks_sigmas is not None
    assert COCO_WHOLEBODY_133.oks_sigmas[23:91] == FACE_68.oks_sigmas
    assert COCO_WHOLEBODY_133.oks_sigmas[91:112] == HAND_21.oks_sigmas


def test_halpe_feet_alternate_sides() -> None:
    assert HALPE_26.names[20:26] == (
        "left_big_toe",
        "right_big_toe",
        "left_small_toe",
        "right_small_toe",
        "left_heel",
        "right_heel",
    )


def test_face_sides_are_the_subjects() -> None:
    assert FACE_68.sides[0] is Side.RIGHT
    assert FACE_68.sides[8] is Side.CENTER
    assert FACE_68.sides[16] is Side.LEFT
    assert FACE_68.side_of("right_eye_outer_corner") is Side.RIGHT
    assert all(side is Side.CENTER for side in HAND_21.sides)


def test_edge_sides_follow_endpoints() -> None:
    sides = dict(zip((edge.endpoints for edge in COCO_17.edges), COCO_17.edge_sides(), strict=True))
    assert sides[frozenset((CocoKeypoint.LEFT_ANKLE, CocoKeypoint.LEFT_KNEE))] is Side.LEFT
    assert sides[frozenset((CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW))] is Side.RIGHT
    assert sides[frozenset((CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.RIGHT_SHOULDER))] is Side.CENTER
    thorax_left = [
        index
        for index, edge in enumerate(HUMAN36M_17.edges)
        if edge.endpoints == frozenset((Human36mKeypoint.THORAX, Human36mKeypoint.LEFT_SHOULDER))
    ][0]
    assert HUMAN36M_17.edge_sides()[thorax_left] is Side.LEFT
    assert HUMAN36M_17.edge_sides(EdgeSidePolicy.CENTER_PRIORITY)[thorax_left] is Side.CENTER


def test_mirrored_parts_flip_onto_each_other(standard: StandardLayout) -> None:
    layout: KeypointLayout = standard.layout
    for part in layout.parts:
        assert layout.supports(part.mirrored), part
        mirrored = layout.flip_permutation[layout.indices_of(part)]
        assert set(mirrored.tolist()) == set(layout.indices_of(part.mirrored).tolist()), part
        for subpart in layout.groups[part].subparts:
            assert set(layout.indices_of(subpart).tolist()) <= set(layout.indices_of(part).tolist())


@pytest.mark.parametrize("standard_body", BODY_LAYOUTS, ids=[layout.value for layout in BODY_LAYOUTS])
def test_body_parts_cover_body_layouts(standard_body: StandardLayout) -> None:
    layout: KeypointLayout = standard_body.layout
    np.testing.assert_array_equal(layout.indices_of(BodyPart.BODY), np.arange(layout.size))
    for part in (BodyPart.LEFT_ARM, BodyPart.RIGHT_ARM, BodyPart.LEFT_LEG, BodyPart.RIGHT_LEG, BodyPart.HEAD):
        assert layout.indices_of(part).size > 0
    arms = set(layout.indices_of(BodyPart.ARMS).tolist())
    assert arms == set(layout.indices_of(BodyPart.LEFT_ARM).tolist()) | set(
        layout.indices_of(BodyPart.RIGHT_ARM).tolist()
    )
    assert arms <= set(layout.indices_of(BodyPart.UPPER_BODY).tolist())


def test_coco_parts() -> None:
    assert COCO_17.members_of(BodyPart.RIGHT_ARM) == (
        CocoKeypoint.RIGHT_SHOULDER,
        CocoKeypoint.RIGHT_ELBOW,
        CocoKeypoint.RIGHT_WRIST,
    )
    assert not COCO_17.supports(BodyPart.FEET)
    with pytest.raises(KeyError, match="does not define"):
        COCO_17.indices_of(BodyPart.FEET)


def test_whole_body_hierarchy() -> None:
    def members(part: BodyPart) -> set[int]:
        return set(COCO_WHOLEBODY_133.indices_of(part).tolist())

    assert members(BodyPart.RIGHT_HAND) == set(range(112, 133))
    assert members(BodyPart.RIGHT_HAND) < members(BodyPart.HANDS) < members(BodyPart.UPPER_BODY)
    assert members(BodyPart.FACE) == set(range(23, 91))
    assert members(BodyPart.FACE) < members(BodyPart.HEAD)
    assert members(BodyPart.LEFT_FOOT) == {17, 18, 19}
    assert WholeBodyKeypoint.LEFT_HAND_WRIST in COCO_WHOLEBODY_133.members_of(BodyPart.LEFT_HAND)


def test_single_part_layouts_are_covered_by_their_top_part() -> None:
    np.testing.assert_array_equal(HAND_21.indices_of(BodyPart.HAND), np.arange(21))
    np.testing.assert_array_equal(FACE_68.indices_of(BodyPart.FACE), np.arange(68))
    assert FACE_68.indices_of(BodyPart.RIGHT_EYE).tolist() == list(range(36, 42))
