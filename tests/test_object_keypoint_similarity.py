import numpy as np
import pytest
from array_type import FloatArray, IntegerArray

from pose_estimation import (
    COCO_17,
    HALPE_26,
    HUMAN36M_17,
    ImageCoordinateSpace,
    ObjectKeypointSimilarity,
    PoseBatch,
)

IMAGE = ImageCoordinateSpace(width=640, height=480)
SIGMAS: FloatArray = np.asarray(COCO_17.oks_sigmas)


def pycocotools_oks(
    predictions: FloatArray, references: FloatArray, visibilities: IntegerArray, boxes: FloatArray, areas: FloatArray
) -> FloatArray:
    """Line-by-line port of COCOeval.computeOks, with boxes as x, y, w, h."""
    variances = (SIGMAS * 2) ** 2
    result = np.zeros((len(predictions), len(references)))
    for j, (reference, visibility, box, area) in enumerate(zip(references, visibilities, boxes, areas, strict=True)):
        xg, yg = reference[:, 0], reference[:, 1]
        k1 = np.count_nonzero(visibility > 0)
        x0, x1 = box[0] - box[2], box[0] + box[2] * 2
        y0, y1 = box[1] - box[3], box[1] + box[3] * 2
        for i, prediction in enumerate(predictions):
            xd, yd = prediction[:, 0], prediction[:, 1]
            if k1 > 0:
                dx, dy = xd - xg, yd - yg
            else:
                z = np.zeros(len(SIGMAS))
                dx = np.max((z, x0 - xd), axis=0) + np.max((z, xd - x1), axis=0)
                dy = np.max((z, y0 - yd), axis=0) + np.max((z, yd - y1), axis=0)
            e = (dx**2 + dy**2) / variances / (area + np.spacing(1)) / 2
            if k1 > 0:
                e = e[visibility > 0]
            result[i, j] = np.sum(np.exp(-e)) / e.shape[0]
    return result


def test_matches_pycocotools_including_unlabeled_references() -> None:
    rng = np.random.default_rng(3)
    predictions = rng.uniform(50.0, 250.0, (4, 17, 2))
    references = predictions[:3] + rng.normal(0.0, 8.0, (3, 17, 2))
    visibilities = rng.integers(0, 3, (3, 17))
    visibilities[2] = 0
    boxes_xywh = np.array([[40.0, 30.0, 150.0, 220.0], [60.0, 50.0, 120.0, 200.0], [200.0, 200.0, 20.0, 30.0]])
    areas = np.array([9000.0, 15000.0, 400.0])
    boxes_xyxy = boxes_xywh.copy()
    boxes_xyxy[:, 2:] += boxes_xywh[:, :2]
    predicted = PoseBatch.create(COCO_17, IMAGE, predictions)
    reference = PoseBatch.create(
        COCO_17,
        IMAGE,
        references,
        is_valid=visibilities > 0,
        is_visible=visibilities == 2,
        boxes=boxes_xyxy,
    )
    expected = pycocotools_oks(predictions, references, visibilities, boxes_xywh, areas)
    np.testing.assert_allclose(ObjectKeypointSimilarity().compute(predicted, reference, areas), expected)


def test_identical_poses_have_similarity_one_and_box_areas_by_default() -> None:
    poses = PoseBatch.create(
        COCO_17, IMAGE, np.random.default_rng(0).uniform(0, 100, (2, 17, 2)), boxes=np.tile([0, 0, 50, 80.0], (2, 1))
    )
    similarity = ObjectKeypointSimilarity().compute(poses, poses)
    np.testing.assert_allclose(np.diag(similarity), 1.0)
    assert similarity.shape == (2, 2)
    assert np.all((similarity >= 0) & (similarity <= 1))


def test_invalid_predicted_keypoints_contribute_zero() -> None:
    coordinates = np.full((1, 17, 2), 10.0)
    reference = PoseBatch.create(COCO_17, IMAGE, coordinates)
    predicted_coordinates = coordinates.copy()
    predicted_coordinates[0, :5] = np.nan
    predicted = PoseBatch.create(COCO_17, IMAGE, predicted_coordinates)
    similarity = ObjectKeypointSimilarity().compute(predicted, reference, np.array([100.0]))
    np.testing.assert_allclose(similarity, [[12.0 / 17.0]])


def test_unlabeled_reference_without_box_is_undefined() -> None:
    reference = PoseBatch.create(COCO_17, IMAGE, np.zeros((1, 17, 2)), is_valid=np.zeros((1, 17), dtype=np.bool_))
    predicted = PoseBatch.create(COCO_17, IMAGE, np.zeros((1, 17, 2)))
    assert np.isnan(ObjectKeypointSimilarity().compute(predicted, reference, np.array([10.0]))[0, 0])


def test_errors() -> None:
    coco = PoseBatch.create(COCO_17, IMAGE, np.zeros((1, 17, 2)))
    halpe = PoseBatch.create(HALPE_26, IMAGE, np.zeros((1, 26, 2)))
    human = PoseBatch.create(HUMAN36M_17, IMAGE, np.zeros((1, 17, 2)))
    similarity = ObjectKeypointSimilarity()
    with pytest.raises(ValueError, match="layout"):
        similarity.compute(coco, halpe, np.ones(1))
    with pytest.raises(ValueError, match="no OKS sigmas"):
        similarity.compute(human, human, np.ones(1))
    with pytest.raises(ValueError, match="boxes"):
        similarity.compute(coco, coco)
    with pytest.raises(ValueError, match="shape"):
        similarity.compute(coco, coco, np.ones(2))
    with pytest.raises(ValueError, match="non-negative"):
        similarity.compute(coco, coco, -np.ones(1))
    with pytest.raises(ValueError, match="epsilon"):
        ObjectKeypointSimilarity(area_epsilon=-1.0)
