from enum import IntEnum

import numpy as np
import pytest

from pose_estimation import (
    COCO_17,
    HUMAN36M_17,
    BodyPart,
    CocoKeypoint,
    Edge,
    Human36mKeypoint,
    KeypointGroup,
    KeypointLayout,
    Side,
)

Toy = IntEnum("Toy", "CENTER_POINT LEFT_POINT RIGHT_POINT", start=0)
MissingMirror = IntEnum("MissingMirror", "CENTER_POINT LEFT_POINT", start=0)
Shifted = IntEnum("Shifted", "CENTER_POINT LEFT_POINT RIGHT_POINT", start=1)
LowerCase = IntEnum("LowerCase", "center_point", start=0)
Aliased = IntEnum("Aliased", {"CENTER_POINT": 0, "MIDDLE_POINT": 0})
Empty = IntEnum("Empty", {})  # type: ignore[misc]


def toy_layout(
    keypoint_type: type[IntEnum] = Toy,
    edges: tuple[Edge, ...] = (Edge(0, 1), Edge(0, 2)),
    groups: dict[BodyPart, KeypointGroup] | None = None,
    oks_sigmas: tuple[float, ...] | None = None,
) -> KeypointLayout:
    return KeypointLayout(
        name="toy",
        keypoint_type=keypoint_type,
        edges=edges,
        groups={} if groups is None else groups,
        oks_sigmas=oks_sigmas,
    )


def test_toy_layout_derives_sides_and_flips() -> None:
    layout = toy_layout()
    assert layout.sides == (Side.CENTER, Side.LEFT, Side.RIGHT)
    assert layout.flip_permutation.tolist() == [0, 2, 1]
    assert layout.flip_pairs == ((1, 2),)
    assert layout.edge_sides() == (Side.LEFT, Side.RIGHT)
    assert repr(layout) == "KeypointLayout(name='toy', size=3)"


def test_derived_arrays_are_read_only() -> None:
    with pytest.raises(ValueError, match="read-only"):
        COCO_17.flip_permutation[0] = 1
    with pytest.raises(ValueError, match="read-only"):
        COCO_17.indices_of(BodyPart.HEAD)[0] = 1
    with pytest.raises(TypeError):
        COCO_17.groups[BodyPart.HEAD] = KeypointGroup(keypoints=(CocoKeypoint.NOSE,))  # type: ignore[index]


@pytest.mark.parametrize(
    ("keypoint_type", "message"),
    [
        (MissingMirror, "has no mirror"),
        (Shifted, "must be 0..2"),
        (LowerCase, "upper case"),
        (Aliased, "aliases"),
        (Empty, "no keypoints"),
    ],
)
def test_invalid_keypoint_enums_are_rejected(keypoint_type: type[IntEnum], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        toy_layout(keypoint_type=keypoint_type, edges=())


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ((Edge(0, 3),), "outside"),
        ((Edge(0, 1), Edge(1, 0)), "listed twice"),
    ],
)
def test_invalid_edges_are_rejected(edges: tuple[Edge, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        toy_layout(edges=edges)


def test_edges_from_another_layout_are_rejected() -> None:
    with pytest.raises(TypeError, match="not a member"):
        toy_layout(edges=(Edge(CocoKeypoint.NOSE, CocoKeypoint.LEFT_EYE),))


@pytest.mark.parametrize(("start", "end"), [(-1, 0), (1, 1)])
def test_malformed_edge_is_rejected(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="Edge indices|different keypoints"):
        Edge(start, end)


def test_group_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        KeypointGroup()
    with pytest.raises(ValueError, match="twice"):
        KeypointGroup(keypoints=(Toy(0), Toy(0)))
    with pytest.raises(ValueError, match="twice"):
        KeypointGroup(subparts=(BodyPart.HEAD, BodyPart.HEAD))
    with pytest.raises(ValueError, match="cycle"):
        toy_layout(
            groups={
                BodyPart.BODY: KeypointGroup(subparts=(BodyPart.HEAD,)),
                BodyPart.HEAD: KeypointGroup(keypoints=(Toy(0),), subparts=(BodyPart.BODY,)),
            }
        )
    with pytest.raises(ValueError, match="undefined body part"):
        toy_layout(groups={BodyPart.BODY: KeypointGroup(subparts=(BodyPart.HEAD,))})
    with pytest.raises(TypeError, match="not a member"):
        toy_layout(groups={BodyPart.HEAD: KeypointGroup(keypoints=(CocoKeypoint.NOSE,))})


def test_nested_groups_resolve_to_sorted_unions() -> None:
    layout = toy_layout(
        groups={
            BodyPart.BODY: KeypointGroup(keypoints=(Toy(2),), subparts=(BodyPart.HEAD,)),
            BodyPart.HEAD: KeypointGroup(keypoints=(Toy(1), Toy(0))),
        }
    )
    assert layout.indices_of(BodyPart.BODY).tolist() == [0, 1, 2]
    assert layout.indices_of(BodyPart.HEAD).tolist() == [0, 1]
    assert layout.parts == (BodyPart.BODY, BodyPart.HEAD)


@pytest.mark.parametrize(("sigmas", "message"), [((0.1,), "OKS sigmas"), ((0.1, 0.1, 0.0), "positive")])
def test_invalid_sigmas_are_rejected(sigmas: tuple[float, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        toy_layout(oks_sigmas=sigmas)


def test_keypoint_lookup() -> None:
    assert COCO_17.index_of(CocoKeypoint.RIGHT_ELBOW) == 8
    assert COCO_17.index_of("right_elbow") == 8
    assert COCO_17.side_of(CocoKeypoint.RIGHT_ELBOW) is Side.RIGHT
    with pytest.raises(KeyError, match="no keypoint named"):
        COCO_17.index_of("pelvis")
    with pytest.raises(TypeError, match="not a member"):
        COCO_17.index_of(Human36mKeypoint.ROOT)
    with pytest.raises(IndexError):
        COCO_17.keypoint_at(17)
    with pytest.raises(IndexError):
        COCO_17.keypoints_at(np.array([-1], dtype=np.intp))


def test_selectors() -> None:
    assert COCO_17.indices_of(CocoKeypoint.NOSE).tolist() == [0]
    assert COCO_17.indices_of("nose").tolist() == [0]
    assert COCO_17.indices_of([CocoKeypoint.RIGHT_WRIST, "left_wrist"]).tolist() == [10, 9]
    assert HUMAN36M_17.indices_of(BodyPart.LEFT_LEG).tolist() == [4, 5, 6]
    assert COCO_17.indices_on(Side.CENTER).tolist() == [0]
