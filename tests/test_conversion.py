import numpy as np
import pytest
from array_type import FloatArray

from pose_estimation import (
    BODY25_TO_COCO,
    COCO_17,
    COCO_TO_BODY25,
    COCO_TO_HUMAN36M,
    COCO_WHOLEBODY_133,
    HALPE_26,
    HALPE_TO_BODY25,
    HALPE_TO_COCO,
    HAND_21,
    HUMAN36M_17,
    OPENPOSE_BODY_25,
    WHOLEBODY_TO_BODY25,
    WHOLEBODY_TO_COCO,
    WHOLEBODY_TO_FACE,
    WHOLEBODY_TO_LEFT_HAND,
    WHOLEBODY_TO_RIGHT_HAND,
    Body25Keypoint,
    CocoKeypoint,
    DerivedKeypoint,
    DerivedScorePolicy,
    HalpeKeypoint,
    Human36mKeypoint,
    ImageCoordinateSpace,
    KeypointLayout,
    LayoutConversion,
    PoseBatch,
    SpatialCoordinateSpace,
    SpatialReference,
    WholeBodyKeypoint,
)

IMAGE = ImageCoordinateSpace(width=640, height=480)


def poses_of(layout: KeypointLayout, count: int = 3, seed: int = 0) -> PoseBatch[ImageCoordinateSpace]:
    rng = np.random.default_rng(seed)
    return PoseBatch.create(
        layout,
        IMAGE,
        rng.uniform(0.0, 400.0, (count, layout.size, 2)),
        scores=rng.uniform(0.2, 1.0, (count, layout.size)),
        person_scores=rng.uniform(0.0, 1.0, count),
        boxes=np.tile([0.0, 0.0, 100.0, 200.0], (count, 1)),
        track_ids=np.arange(count, dtype=np.int64),
    )


def mean(coordinates: FloatArray, *indices: int) -> FloatArray:
    return coordinates[:, list(indices)].mean(axis=1)


def test_coco_to_human36m_derives_midpoints() -> None:
    coco = poses_of(COCO_17)
    human = COCO_TO_HUMAN36M.apply(coco)
    c, h = coco.coordinates, human.coordinates
    np.testing.assert_allclose(h[:, Human36mKeypoint.ROOT], mean(c, CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP))
    np.testing.assert_allclose(
        h[:, Human36mKeypoint.THORAX], mean(c, CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.RIGHT_SHOULDER)
    )
    np.testing.assert_allclose(
        h[:, Human36mKeypoint.SPINE], (h[:, Human36mKeypoint.ROOT] + h[:, Human36mKeypoint.THORAX]) / 2.0
    )
    np.testing.assert_allclose(h[:, Human36mKeypoint.RIGHT_FOOT], c[:, CocoKeypoint.RIGHT_ANKLE])
    np.testing.assert_allclose(h[:, Human36mKeypoint.LEFT_WRIST], c[:, CocoKeypoint.LEFT_WRIST])
    assert human.layout is HUMAN36M_17
    assert human.track_ids is not None and coco.track_ids is not None
    np.testing.assert_array_equal(human.track_ids, coco.track_ids)
    assert human.boxes is coco.boxes


def test_approximate_rules_apply_only_on_request() -> None:
    coco = poses_of(COCO_17)
    strict = COCO_TO_HUMAN36M.apply(coco)
    for keypoint in (Human36mKeypoint.NECK_BASE, Human36mKeypoint.HEAD):
        assert not strict.is_valid[:, keypoint].any()
        assert np.all(np.isnan(strict.coordinates[:, keypoint]))
        np.testing.assert_array_equal(strict.scores[:, keypoint], 0.0)
    assert COCO_TO_HUMAN36M.approximate_keypoints == (Human36mKeypoint.NECK_BASE, Human36mKeypoint.HEAD)
    approximated = COCO_TO_HUMAN36M.apply(coco, is_approximation_allowed=True)
    np.testing.assert_allclose(approximated.coordinates[:, Human36mKeypoint.NECK_BASE], coco.coordinates[:, 0])
    np.testing.assert_allclose(
        approximated.coordinates[:, Human36mKeypoint.HEAD],
        mean(coco.coordinates, CocoKeypoint.LEFT_EYE, CocoKeypoint.RIGHT_EYE),
    )
    assert approximated.is_valid.all()


def test_matches_mmpose_convert_keypoint_definition() -> None:
    keypoints = poses_of(COCO_17).coordinates
    expected = np.zeros((keypoints.shape[0], 17, 2))
    expected[:, 0] = (keypoints[:, 11] + keypoints[:, 12]) / 2
    expected[:, 8] = (keypoints[:, 5] + keypoints[:, 6]) / 2
    expected[:, 7] = (expected[:, 0] + expected[:, 8]) / 2
    expected[:, 10] = (keypoints[:, 1] + keypoints[:, 2]) / 2
    expected[:, [1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15, 16]] = keypoints[
        :, [12, 14, 16, 11, 13, 15, 0, 5, 7, 9, 6, 8, 10]
    ]
    converted = COCO_TO_HUMAN36M.apply(poses_of(COCO_17), is_approximation_allowed=True)
    np.testing.assert_allclose(converted.coordinates, expected)


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (DerivedScorePolicy.MINIMUM, 0.2),
        (DerivedScorePolicy.WEIGHTED_MEAN, 0.5),
        (DerivedScorePolicy.PRODUCT, 0.16),
    ],
)
def test_score_policies(policy: DerivedScorePolicy, expected: float) -> None:
    scores = np.full((1, 17), 0.9)
    scores[0, CocoKeypoint.LEFT_HIP] = 0.2
    scores[0, CocoKeypoint.RIGHT_HIP] = 0.8
    coco = PoseBatch.create(COCO_17, IMAGE, np.ones((1, 17, 2)), scores=scores)
    human = COCO_TO_HUMAN36M.apply(coco, score_policy=policy)
    np.testing.assert_allclose(human.scores[0, Human36mKeypoint.ROOT], expected)
    np.testing.assert_allclose(human.scores[0, Human36mKeypoint.RIGHT_HIP], 0.8)


def test_invalid_or_hidden_sources_propagate() -> None:
    coordinates = np.ones((2, 17, 2))
    is_valid = np.ones((2, 17), dtype=np.bool_)
    is_valid[0, CocoKeypoint.LEFT_HIP] = False
    is_visible = is_valid.copy()
    is_visible[1, CocoKeypoint.RIGHT_HIP] = False
    coordinates[0, CocoKeypoint.LEFT_HIP] = np.nan
    coco = PoseBatch.create(COCO_17, IMAGE, coordinates, is_valid=is_valid, is_visible=is_visible)
    human = COCO_TO_HUMAN36M.apply(coco)
    assert not human.is_valid[0, Human36mKeypoint.ROOT]
    assert not human.is_valid[0, Human36mKeypoint.SPINE]
    assert not human.is_valid[0, Human36mKeypoint.LEFT_HIP]
    assert np.all(np.isnan(human.coordinates[0, Human36mKeypoint.ROOT]))
    assert human.is_valid[0, Human36mKeypoint.THORAX]
    assert human.is_valid[1, Human36mKeypoint.ROOT]
    assert not human.is_visible[1, Human36mKeypoint.ROOT]
    assert human.is_visible[1, Human36mKeypoint.THORAX]


def test_coco_to_body25_marks_feet_missing() -> None:
    coco = poses_of(COCO_17)
    body = COCO_TO_BODY25.apply(coco)
    np.testing.assert_allclose(
        body.coordinates[:, Body25Keypoint.NECK], mean(coco.coordinates, CocoKeypoint.LEFT_SHOULDER, 6)
    )
    np.testing.assert_allclose(
        body.coordinates[:, Body25Keypoint.MID_HIP], mean(coco.coordinates, CocoKeypoint.LEFT_HIP, 12)
    )
    np.testing.assert_allclose(body.coordinates[:, Body25Keypoint.RIGHT_EAR], coco.coordinates[:, 4])
    feet = list(range(Body25Keypoint.LEFT_BIG_TOE, Body25Keypoint.RIGHT_HEEL + 1))
    assert COCO_TO_BODY25.missing_keypoints == tuple(OPENPOSE_BODY_25.keypoints[19:])
    assert not body.is_valid[:, feet].any()
    assert body.is_valid[:, :19].all()


def test_round_trip_through_body25() -> None:
    coco = poses_of(COCO_17)
    back = BODY25_TO_COCO.apply(COCO_TO_BODY25.apply(coco))
    np.testing.assert_allclose(back.coordinates, coco.coordinates)
    np.testing.assert_allclose(back.scores, coco.scores)


@pytest.mark.parametrize("conversion", [HALPE_TO_COCO, WHOLEBODY_TO_COCO], ids=["halpe", "wholebody"])
def test_supersets_of_coco_copy_the_body(conversion: LayoutConversion) -> None:
    source = poses_of(conversion.source)
    coco = conversion.apply(source)
    np.testing.assert_array_equal(coco.coordinates, source.coordinates[:, :17])
    assert conversion.missing_keypoints == ()


def test_feet_reach_body25_from_halpe_and_wholebody() -> None:
    halpe = poses_of(HALPE_26)
    body = HALPE_TO_BODY25.apply(halpe)
    assert HALPE_TO_BODY25.missing_keypoints == ()
    np.testing.assert_array_equal(body.coordinates[:, Body25Keypoint.MID_HIP], halpe.coordinates[:, HalpeKeypoint.HIP])
    np.testing.assert_array_equal(
        body.coordinates[:, Body25Keypoint.RIGHT_SMALL_TOE], halpe.coordinates[:, HalpeKeypoint.RIGHT_SMALL_TOE]
    )
    whole = poses_of(COCO_WHOLEBODY_133)
    body = WHOLEBODY_TO_BODY25.apply(whole)
    assert WHOLEBODY_TO_BODY25.missing_keypoints == ()
    np.testing.assert_array_equal(
        body.coordinates[:, Body25Keypoint.LEFT_HEEL], whole.coordinates[:, WholeBodyKeypoint.LEFT_HEEL]
    )


def test_whole_body_parts_extract_hands_and_face() -> None:
    whole = poses_of(COCO_WHOLEBODY_133)
    np.testing.assert_array_equal(WHOLEBODY_TO_LEFT_HAND.apply(whole).coordinates, whole.coordinates[:, 91:112])
    np.testing.assert_array_equal(WHOLEBODY_TO_RIGHT_HAND.apply(whole).coordinates, whole.coordinates[:, 112:133])
    np.testing.assert_array_equal(WHOLEBODY_TO_FACE.apply(whole).coordinates, whole.coordinates[:, 23:91])
    assert WHOLEBODY_TO_LEFT_HAND.target is HAND_21


def test_conversion_keeps_dtype_and_handles_empty_batches() -> None:
    coco = PoseBatch.create(COCO_17, IMAGE, np.ones((2, 17, 2), dtype=np.float32))
    assert COCO_TO_HUMAN36M.apply(coco).coordinates.dtype == np.float32
    assert len(COCO_TO_HUMAN36M.apply(PoseBatch.empty(COCO_17, IMAGE))) == 0


def test_conversion_rejects_other_layouts() -> None:
    with pytest.raises(ValueError, match="expects layout"):
        COCO_TO_HUMAN36M.apply(poses_of(HALPE_26))


def test_spatial_root_requires_an_explicit_target_space() -> None:
    root_relative = SpatialCoordinateSpace(reference=SpatialReference.ROOT_RELATIVE, root_name="root")
    human = PoseBatch.create(HUMAN36M_17, root_relative, np.ones((1, 17, 3)))
    to_coco = LayoutConversion.by_name(HUMAN36M_17, COCO_17)
    with pytest.raises(ValueError, match="not in layout"):
        to_coco.apply(human)
    unnamed = SpatialCoordinateSpace(reference=SpatialReference.ROOT_RELATIVE)
    assert to_coco.apply(human, space=unnamed).space is unnamed


def test_rules_are_validated() -> None:
    with pytest.raises(ValueError, match="at least one source"):
        DerivedKeypoint(Human36mKeypoint.ROOT, ())
    with pytest.raises(ValueError, match="twice"):
        DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_HIP))
    with pytest.raises(ValueError, match="weights"):
        DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP,), weights=(0.5, 0.5))
    with pytest.raises(ValueError, match="positive"):
        DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, 12), weights=(1.5, -0.5))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sum to one"):
        DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP), weights=(0.5, 0.6))
    rule = DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP))
    with pytest.raises(ValueError, match="two rules"):
        LayoutConversion(COCO_17, HUMAN36M_17, (rule, rule))
    with pytest.raises(TypeError, match="not a member"):
        LayoutConversion(HUMAN36M_17, COCO_17, (rule,))


def test_weighted_rules() -> None:
    rule = DerivedKeypoint(Human36mKeypoint.ROOT, (CocoKeypoint.LEFT_HIP, CocoKeypoint.RIGHT_HIP), weights=(0.25, 0.75))
    conversion = LayoutConversion(COCO_17, HUMAN36M_17, (rule,))
    coco = poses_of(COCO_17)
    root = conversion.apply(coco).coordinates[:, Human36mKeypoint.ROOT]
    np.testing.assert_allclose(root, 0.25 * coco.coordinates[:, 11] + 0.75 * coco.coordinates[:, 12])
    assert conversion.weights.shape == (17, 17)
    assert len(conversion.missing_keypoints) == 16
