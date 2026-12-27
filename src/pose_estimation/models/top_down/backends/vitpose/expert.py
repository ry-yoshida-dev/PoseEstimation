from __future__ import annotations

from enum import Enum

from .....keypoints import StandardLayout


class VitPoseExpert(Enum):
    """
    Which dataset's keypoints a ViTPose++ checkpoint predicts.

    ViTPose++ shares one backbone among six datasets, each with its own mixture-of-experts layers and keypoint set;
    these are the experts whose keypoints this package has a layout for. Single-expert ViTPose checkpoints are COCO
    models.

    Attributes
    ----------
    COCO : str
        COCO: the 17 COCO keypoints.
    MPII : str
        MPII Human Pose: the 16 MPII keypoints.
    COCO_WHOLEBODY : str
        COCO-WholeBody: the 133 whole-body keypoints.
    """

    COCO = "coco"
    MPII = "mpii"
    COCO_WHOLEBODY = "coco_wholebody"

    @property
    def dataset_index(self) -> int:
        """
        Index of the expert in the checkpoint, transformers' ``dataset_index``.

        Returns
        -------
        int
            0, 2 or 5; the checkpoints hold AI Challenger, AP-10K and APT-36K at 1, 3 and 4.
        """
        match self:
            case VitPoseExpert.COCO:
                return 0
            case VitPoseExpert.MPII:
                return 2
            case VitPoseExpert.COCO_WHOLEBODY:
                return 5

    @property
    def layout(self) -> StandardLayout:
        """
        Keypoint layout the expert's dataset annotates.

        Returns
        -------
        StandardLayout
            The layout.
        """
        match self:
            case VitPoseExpert.COCO:
                return StandardLayout.COCO_17
            case VitPoseExpert.MPII:
                return StandardLayout.MPII_16
            case VitPoseExpert.COCO_WHOLEBODY:
                return StandardLayout.COCO_WHOLEBODY_133
