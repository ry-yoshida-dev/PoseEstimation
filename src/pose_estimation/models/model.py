from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from inference_engine import DeviceConstant, ModelRuntime
from license_kit import LicenseExpression

from ..keypoints import KeypointLayout

if TYPE_CHECKING:
    from .bottom_up.settings import BottomUpSettings
    from .lifting.settings import LifterSettings
    from .top_down.settings import TopDownSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class PoseModel:
    """
    What the estimators and the lifter have in common: settings, model, license, device and keypoint layout.

    A model always computes every keypoint of its format; when the settings name body parts, the results are narrowed
    to them on the device.

    Attributes
    ----------
    settings : TopDownSettings | BottomUpSettings | LifterSettings
        Settings the model was loaded with.
    model : ModelRuntime
        The running model.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    """

    settings: TopDownSettings | BottomUpSettings | LifterSettings
    model: ModelRuntime
    license: LicenseExpression

    @cached_property
    def layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results.

        Returns
        -------
        KeypointLayout
            ``model_layout``, or its restriction to the configured body parts.
        """
        return self.settings.output_layout

    @property
    def model_layout(self) -> KeypointLayout:
        """
        Keypoint layout the model predicts or lifts.

        Returns
        -------
        KeypointLayout
            The whole layout.
        """
        return self.layout.full

    @property
    def device(self) -> torch.device:
        """
        Device the model computes on, where the tensor API returns its results.

        Returns
        -------
        torch.device
            The tensor device of the running model.
        """
        return self.model.tensor_device

    @property
    def has_relative_depths(self) -> bool:
        """
        Whether the results have ``relative_depths``, known before anything is estimated.

        Returns
        -------
        bool
            False unless a model says otherwise.
        """
        return False

    @cached_property
    def _kept_indices(self) -> DeviceConstant | None:
        return None if self.layout.restriction is None else DeviceConstant(self.layout.restriction.indices)

    def _narrow(self, values: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Keep the keypoints of ``layout`` along the keypoint axis, on the device of the values.
        """
        if self._kept_indices is None:
            return values
        return values.index_select(dim, self._kept_indices.on(values.device, torch.int64))
