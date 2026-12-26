from __future__ import annotations

import torch
from inference_engine import GraphRuntime
from license_kit import UseAssessment

from ..keypoints import KeypointLayout
from ..tensors import DeviceConstant


class PoseModel:
    """
    What the estimators and the lifter have in common: graph, device, keypoint layout and use assessment.

    The top-down and bottom-up estimators and the lifter share these properties through this class. A model always
    computes every keypoint of its format; when ``layout`` is restricted to body parts, the results are narrowed to them
    on the device.

    Parameters
    ----------
    graph : GraphRuntime
        The model graph.
    layout : KeypointLayout
        Keypoint layout of the results: the layout the model predicts or lifts, or a restriction of it
        (``KeypointLayout.restricted_to``).
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, when a use policy was checked.
    """

    def __init__(self, graph: GraphRuntime, layout: KeypointLayout, use_assessment: UseAssessment | None) -> None:
        self._graph: GraphRuntime = graph
        self._layout: KeypointLayout = layout
        self._use_assessment: UseAssessment | None = use_assessment
        self._kept_indices: DeviceConstant | None = (
            None
            if layout.restriction is None
            else DeviceConstant(tuple(int(index) for index in layout.restriction.indices), (layout.size,))
        )

    @property
    def layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results.

        Returns
        -------
        KeypointLayout
            ``model_layout``, or its restriction to the configured body parts.
        """
        return self._layout

    @property
    def model_layout(self) -> KeypointLayout:
        """
        Keypoint layout the model predicts or lifts.

        Returns
        -------
        KeypointLayout
            The whole layout.
        """
        return self._layout.full

    @property
    def device(self) -> torch.device:
        """
        Device the model computes on, where the tensor API returns its results.

        Returns
        -------
        torch.device
            The graph's tensor device.
        """
        return self._graph.tensor_device

    @property
    def use_assessment(self) -> UseAssessment | None:
        """
        Requirements, such as attribution, the intended use of the weights brings into effect.

        Returns
        -------
        UseAssessment | None
            The assessment, or None when no use policy was checked.
        """
        return self._use_assessment

    def _narrow(self, values: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Keep the keypoints of ``layout`` along the keypoint axis, on the device of the values.
        """
        if self._kept_indices is None:
            return values
        return values.index_select(dim, self._kept_indices.on(values.device, torch.int64))
