import json
import math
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

    @classmethod
    def read(
        cls, path: Path, class_names: Sequence[str], minimum_score: float
    ) -> tuple[Boxes2D[FloatArray], FloatArray]:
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
            If the document or a detection is not a mapping, a box is not four numbers, or a confidence is neither a
            number nor null.
        ValueError
            If the file is not JSON, the box format is unknown or a confidence is not finite.
        OverflowError
            If a number is too large for a float.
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
            if confidence is not None and not cls._is_number(confidence):
                raise TypeError(f"{path}: every confidence must be a number. got {confidence!r}")
            score: float = float("nan") if confidence is None else float(cast(float, confidence))
            if confidence is not None and not math.isfinite(score):
                raise ValueError(f"{path}: every confidence must be finite, or null where unknown. got {score}")
            if score < minimum_score:
                continue
            box: object = fields.get("box")
            coordinates: list[object] = cast(list[object], box) if isinstance(box, list) else []
            if len(coordinates) != 4 or not all(cls._is_number(value) for value in coordinates):
                raise TypeError(f"{path}: every box must be a list of four numbers. got {box!r}")
            values.append([float(cast(float, value)) for value in coordinates])
            scores.append(score)
        boxes: Boxes2D[FloatArray] = Boxes2D(np.asarray(values, dtype=np.float64).reshape(-1, 4), box_format)
        return boxes, np.asarray(scores, dtype=np.float64)

    @staticmethod
    def _is_number(value: object) -> bool:
        return isinstance(value, int | float) and not isinstance(value, bool)
