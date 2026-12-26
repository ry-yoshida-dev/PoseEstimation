from __future__ import annotations

from enum import Enum

from .....keypoints import StandardLayout


class VitPoseExpert(Enum):
    """
    Training dataset whose expert a ViTPose++ checkpoint runs, which decides the keypoints it predicts.

    ViTPose++ shares one backbone among six datasets, each with its own mixture-of-experts layers and keypoint set
    (transformers ``dataset_index``, in the order below); single-expert ViTPose checkpoints are COCO models.

    Attributes
    ----------
    COCO : str
        COCO, ``dataset_index`` 0: the 17 COCO keypoints.
    AI_CHALLENGER : str
        AI Challenger, 1: 14 keypoints, a layout this package does not define.
    MPII : str
        MPII Human Pose, 2: the 16 MPII keypoints.
    AP_10K : str
        AP-10K, 3: 17 animal keypoints, a layout this package does not define.
    APT_36K : str
        APT-36K, 4: 17 animal keypoints, a layout this package does not define.
    COCO_WHOLEBODY : str
        COCO-WholeBody, 5: the 133 whole-body keypoints.
    """

    COCO = "coco"
    AI_CHALLENGER = "ai_challenger"
    MPII = "mpii"
    AP_10K = "ap_10k"
    APT_36K = "apt_36k"
    COCO_WHOLEBODY = "coco_wholebody"

    @property
    def dataset_index(self) -> int:
        """
        Index of the expert in the checkpoint, transformers' ``dataset_index``.

        Returns
        -------
        int
            0 to 5, in the order of the members.
        """
        return list(VitPoseExpert).index(self)

    @property
    def layout(self) -> StandardLayout | None:
        """
        Keypoint layout the expert's dataset annotates.

        Returns
        -------
        StandardLayout | None
            The layout, or None for keypoint sets this package does not define.
        """
        match self:
            case VitPoseExpert.COCO:
                return StandardLayout.COCO_17
            case VitPoseExpert.MPII:
                return StandardLayout.MPII_16
            case VitPoseExpert.COCO_WHOLEBODY:
                return StandardLayout.COCO_WHOLEBODY_133
            case VitPoseExpert.AI_CHALLENGER | VitPoseExpert.AP_10K | VitPoseExpert.APT_36K:
                return None
