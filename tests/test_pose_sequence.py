import numpy as np
import pytest

from pose_estimation import COCO_17, HALPE_26, ImageCoordinateSpace, PoseBatch, PoseSequence

IMAGE = ImageCoordinateSpace(width=64, height=48)


def frame(track_ids: list[int], offset: float) -> PoseBatch[ImageCoordinateSpace]:
    count: int = len(track_ids)
    coordinates = np.full((count, 17, 2), offset) + np.arange(count, dtype=np.float64)[:, np.newaxis, np.newaxis]
    return PoseBatch.create(
        COCO_17,
        IMAGE,
        coordinates,
        person_scores=np.full(count, offset / 10.0),
        boxes=np.tile([0.0, 0.0, 10.0, 10.0], (count, 1)),
        track_ids=np.asarray(track_ids, dtype=np.int64),
    )


def test_frames_share_a_layout_and_space() -> None:
    sequence = PoseSequence((frame([1, 2], 1.0), frame([2], 2.0), frame([], 3.0), frame([3, 1], 4.0)))
    assert len(sequence) == 4
    assert sequence.layout is COCO_17
    assert sequence.space == IMAGE
    assert sequence.track_ids().tolist() == [1, 2, 3]
    assert [len(batch) for batch in sequence] == [2, 1, 0, 2]
    assert sequence[1] is sequence.frames[1]


def test_track_ids_are_needed_in_every_frame() -> None:
    untracked = PoseSequence((frame([1], 1.0), PoseBatch.create(COCO_17, IMAGE, np.zeros((1, 17, 2)))))
    with pytest.raises(ValueError, match="Frame 1 has no track ids"):
        untracked.track_ids()


def test_sequence_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        PoseSequence(())
    with pytest.raises(ValueError, match="layout"):
        PoseSequence((frame([1], 1.0), PoseBatch.empty(HALPE_26, IMAGE)))
    with pytest.raises(ValueError, match="space"):
        PoseSequence((frame([1], 1.0), PoseBatch.empty(COCO_17, ImageCoordinateSpace(width=1, height=1))))
