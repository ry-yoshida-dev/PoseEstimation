from __future__ import annotations

from enum import Enum


class ReferenceLength(Enum):
    """
    Length that drawn line widths, joints and labels are proportional to: each person's size or the image's.

    Sizes given as ratios of a length measured in the image, rather than in pixels, make a drawing look the same at
    every resolution: rendering a scene at four times the size gives strokes four times as wide.

    Attributes
    ----------
    PER_POSE : str
        Each person's own scale: the diagonal of its box, or of the tight box around its drawn keypoints when it
        has no box. Near and far persons get proportionally thick skeletons. The diagonal is used instead of the
        square root of the area because it stays stable when arms spread or a person is seen from the side, and
        does not collapse for a pose whose keypoints lie on one line.
    IMAGE_DIAGONAL : str
        A share of the image diagonal, the same for every person.
    """

    PER_POSE = "per_pose"
    IMAGE_DIAGONAL = "image_diagonal"
