import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D


class BoxFileReader:
    """
    Reads the person boxes ``pose-estimate`` gives a top-down estimator from ``object-detect``'s JSON files.

    A file ``<stem>.json`` holds ``{"box_format": "xyxy", "detections": [{"box": [...], "confidence": 0.9,
    "class_name": "person"}, ...]}``; ``box_format`` is any ``Box2DFormat`` value, and ``confidence`` and
    ``class_name`` are optional. Detections whose class is not wanted, or whose confidence is below the minimum, are
    left out.
    """

    @staticmethod
    def read(path: Path, class_names: Sequence[str], minimum_score: float) -> tuple[Boxes2D[FloatArray], FloatArray]:
        """
        Read the wanted boxes of one file.

        Parameters
        ----------
        path : Path
            JSON file of one image.
        class_names : Sequence[str]
            Classes kept; empty keeps every detection. Detections without a class are always kept.
        minimum_score : float
            Lowest confidence kept; detections without a confidence are always kept.

        Returns
        -------
        tuple[Boxes2D[FloatArray], FloatArray]
            The kept boxes in file order and in the format the file states, shape (N, 4), and the score of each, NaN
            where the file has none, shape (N,).

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        TypeError
            If the document or a detection is not a mapping, or a box is not four numbers.
        ValueError
            If the box format is unknown.
        """
        if not path.is_file():
            raise FileNotFoundError(f"no box file at {path}")
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, Mapping):
            raise TypeError(f"{path} must hold a mapping.")
        mapping: Mapping[str, object] = cast(Mapping[str, object], document)
        box_format: Box2DFormat = Box2DFormat(str(mapping.get("box_format", Box2DFormat.XYXY.value)))
        detections: object = mapping.get("detections", [])
        if not isinstance(detections, list):
            raise TypeError(f"{path}: detections must be a list.")
        values: list[list[float]] = []
        scores: list[float] = []
        for detection in cast(list[object], detections):
            if not isinstance(detection, Mapping):
                raise TypeError(f"{path}: every detection must be a mapping.")
            fields: Mapping[str, object] = cast(Mapping[str, object], detection)
            class_name: object = fields.get("class_name")
            if class_names and class_name is not None and class_name not in class_names:
                continue
            confidence: object = fields.get("confidence")
            score: float = float(confidence) if isinstance(confidence, int | float) else float("nan")
            if score < minimum_score:
                continue
            box: object = fields.get("box")
            if not isinstance(box, list) or len(cast(list[object], box)) != 4:
                raise TypeError(f"{path}: every box must be a list of four numbers.")
            values.append([float(cast(float, value)) for value in cast(list[object], box)])
            scores.append(score)
        boxes: Boxes2D[FloatArray] = Boxes2D(np.asarray(values, dtype=np.float64).reshape(-1, 4), box_format)
        return boxes, np.asarray(scores, dtype=np.float64)
