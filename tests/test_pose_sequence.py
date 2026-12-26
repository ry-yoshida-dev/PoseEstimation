import numpy as np
import pytest

from pose_estimation import COCO_17, HALPE_26, ImageCoordinateSpace, PoseBatch, PoseSequence

IMAGE = ImageCoordinateSpace(width=64, height=48)


def frame(track_ids: list[int], offset: float, is_boxed: bool = True) -> PoseBatch[ImageCoordinateSpace]:
    count: int = len(track_ids)
    coordinates = np.full((count, 17, 2), offset) + np.arange(count, dtype=np.float64)[:, np.newaxis, np.newaxis]
    return PoseBatch.create(
        COCO_17,
        IMAGE,
        coordinates,
        person_scores=np.full(count, offset / 10.0),
        boxes=np.tile([0.0, 0.0, 10.0, 10.0], (count, 1)) if is_boxed else None,
        track_ids=np.asarray(track_ids, dtype=np.int64),
    )


def test_track_gathers_one_person_over_frames() -> None:
    sequence = PoseSequence((frame([1, 2], 1.0), frame([2], 2.0), frame([], 3.0), frame([3, 1], 4.0)))
    assert len(sequence) == 4
    assert sequence.layout is COCO_17
    assert sequence.space == IMAGE
    assert sequence.track_ids().tolist() == [1, 2, 3]
    track = sequence.track(1)
    assert len(track) == 4
    assert track.is_valid.any(axis=1).tolist() == [True, False, False, True]
    np.testing.assert_allclose(track.coordinates[0], 1.0)
    np.testing.assert_allclose(track.coordinates[3], 5.0)
    assert np.all(np.isnan(track.coordinates[1]))
    np.testing.assert_allclose(track.scores[1], 0.0)
    assert track.person_scores is not None
    np.testing.assert_allclose(track.person_scores, [0.1, np.nan, np.nan, 0.4])
    assert track.boxes is not None
    assert np.all(np.isnan(track.boxes[1]))
    assert track.track_ids is None
    assert [len(batch) for batch in sequence] == [2, 1, 0, 2]
    assert sequence[1] is sequence.frames[1]


def test_track_without_boxes_in_every_frame_has_none() -> None:
    sequence = PoseSequence((frame([1], 1.0), frame([1], 2.0, is_boxed=False)))
    assert sequence.track(1).boxes is None


def test_track_errors() -> None:
    sequence = PoseSequence((frame([1], 1.0),))
    with pytest.raises(KeyError, match="no frame"):
        sequence.track(5)
    untracked = PoseSequence((PoseBatch.create(COCO_17, IMAGE, np.zeros((1, 17, 2))),))
    with pytest.raises(ValueError, match="no track ids"):
        untracked.track_ids()


def test_sequence_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        PoseSequence(())
    with pytest.raises(ValueError, match="layout"):
        PoseSequence((frame([1], 1.0), PoseBatch.empty(HALPE_26, IMAGE)))
    with pytest.raises(ValueError, match="space"):
        PoseSequence((frame([1], 1.0), PoseBatch.empty(COCO_17, ImageCoordinateSpace(width=1, height=1))))
