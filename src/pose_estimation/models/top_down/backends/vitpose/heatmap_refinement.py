from enum import Enum


class VitPoseHeatmapRefinement(Enum):
    """
    Whether ViTPose keypoints are located between heatmap pixels or at the highest one.

    A ViTPose heatmap is four times smaller than the crop, so taking its highest pixel alone rounds every keypoint to
    a grid of four input pixels.

    Attributes
    ----------
    NONE : str
        The highest pixel of each heatmap.
    DARK : str
        The peak between the pixels, found by ``VitPoseDarkRefinement``: mmpose 0.x ``post_dark_udp``, the decoder the
        ViTPose paper was evaluated with, also used by rtmlib.
    """

    NONE = "none"
    DARK = "dark"
