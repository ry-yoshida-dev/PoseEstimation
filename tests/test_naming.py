import pytest

from pose_estimation import BodyPart, EdgeSidePolicy, LateralNameParser, Side


@pytest.mark.parametrize(
    ("side", "mirrored", "is_lateral"),
    [(Side.LEFT, Side.RIGHT, True), (Side.RIGHT, Side.LEFT, True), (Side.CENTER, Side.CENTER, False)],
)
def test_side_mirror_and_laterality(side: Side, mirrored: Side, is_lateral: bool) -> None:
    assert side.mirrored is mirrored
    assert side.is_lateral is is_lateral


@pytest.mark.parametrize(
    ("name", "side", "mirror"),
    [
        ("left_elbow", Side.LEFT, "right_elbow"),
        ("right_hand_thumb_tip", Side.RIGHT, "left_hand_thumb_tip"),
        ("nose", Side.CENTER, "nose"),
        ("leftover", Side.CENTER, "leftover"),
    ],
)
def test_lateral_name(name: str, side: Side, mirror: str) -> None:
    assert LateralNameParser.side_of(name) is side
    assert LateralNameParser.mirror(name) == mirror
    assert LateralNameParser.mirror(LateralNameParser.mirror(name)) == name


def test_body_part_mirrors_are_involutive_and_side_consistent() -> None:
    for part in BodyPart:
        assert part.mirrored.mirrored is part
        assert part.mirrored.side is part.side.mirrored
    assert BodyPart.LEFT_ARM.mirrored is BodyPart.RIGHT_ARM
    assert BodyPart.UPPER_BODY.side is Side.CENTER


@pytest.mark.parametrize(
    ("start", "end", "lateral", "center"),
    [
        (Side.LEFT, Side.LEFT, Side.LEFT, Side.LEFT),
        (Side.LEFT, Side.RIGHT, Side.CENTER, Side.CENTER),
        (Side.CENTER, Side.RIGHT, Side.RIGHT, Side.CENTER),
        (Side.LEFT, Side.CENTER, Side.LEFT, Side.CENTER),
        (Side.CENTER, Side.CENTER, Side.CENTER, Side.CENTER),
    ],
)
def test_edge_side_policies(start: Side, end: Side, lateral: Side, center: Side) -> None:
    assert EdgeSidePolicy.LATERAL_PRIORITY.resolve(start, end) is lateral
    assert EdgeSidePolicy.CENTER_PRIORITY.resolve(start, end) is center
