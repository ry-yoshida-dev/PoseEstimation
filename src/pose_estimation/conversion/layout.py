from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum

import numpy as np
from array_type import BoolArray, FloatArray
from array_utility import create_read_only_view

from ..coordinates import CoordinateSpace
from ..keypoints import KeypointLayout
from ..results import Poses
from .derived_keypoint import DerivedKeypoint


@dataclass(frozen=True, eq=False)
class LayoutConverter:
    """
    Converts poses between keypoint formats, such as COCO poses to the Human3.6M poses the lifter takes.

    Every target keypoint is either derived by one :class:`DerivedKeypoint` rule or missing. A derived keypoint is
    valid only when all its sources are valid and scores as its weakest source; missing keypoints and those with an
    invalid source get NaN coordinates, score 0 and no validity, so nothing is ever fabricated. The rules
    are compiled into a (Kt, Ks) weight matrix, and conversion is one vectorized pass over all persons.

    Parameters
    ----------
    source : KeypointLayout
        Layout converted from.
    target : KeypointLayout
        Layout converted to.
    rules : tuple[DerivedKeypoint, ...]
        At most one rule per target keypoint.

    Raises
    ------
    TypeError
        If a rule uses members of the wrong layout's enum.
    ValueError
        If a target keypoint has two rules.
    """

    source: KeypointLayout
    target: KeypointLayout
    rules: tuple[DerivedKeypoint, ...]
    _weights: FloatArray = field(init=False, repr=False)
    _is_approximate: BoolArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        weights: FloatArray = np.zeros((self.target.size, self.source.size), dtype=np.float64)
        is_approximate: BoolArray = np.zeros(self.target.size, dtype=np.bool_)
        seen: set[int] = set()
        for rule in self.rules:
            target_index: int = self.target.index_of(rule.target)
            if target_index in seen:
                raise ValueError(f"Target keypoint {rule.target!r} of {self.target.name!r} has two rules.")
            seen.add(target_index)
            source_indices: list[int] = [self.source.index_of(source) for source in rule.sources]
            weights[target_index, source_indices] = 1.0 / len(source_indices)
            is_approximate[target_index] = rule.is_approximate
        object.__setattr__(self, "_weights", create_read_only_view(weights))
        object.__setattr__(self, "_is_approximate", create_read_only_view(is_approximate))

    @classmethod
    def by_name(
        cls, source: KeypointLayout, target: KeypointLayout, derived: Sequence[DerivedKeypoint] = ()
    ) -> LayoutConverter:
        """
        Build a converter that copies keypoints of the same name and applies explicit rules for the rest.

        Parameters
        ----------
        source : KeypointLayout
            Layout converted from.
        target : KeypointLayout
            Layout converted to.
        derived : Sequence[DerivedKeypoint]
            Rules for target keypoints; they take precedence over name matches.

        Returns
        -------
        LayoutConverter
            The converter.
        """
        derived_targets: set[IntEnum] = {rule.target for rule in derived}
        by_name: dict[str, IntEnum] = {keypoint.name: keypoint for keypoint in source.keypoints}
        copies: list[DerivedKeypoint] = [
            DerivedKeypoint(target=keypoint, sources=(by_name[keypoint.name],))
            for keypoint in target.keypoints
            if keypoint.name in by_name and keypoint not in derived_targets
        ]
        return cls(source=source, target=target, rules=(*copies, *derived))

    @property
    def weights(self) -> FloatArray:
        """
        Compiled derivation weights.

        Returns
        -------
        FloatArray
            Read-only array of shape (Kt, Ks); row t holds the weight of each source in target keypoint t.
        """
        return self._weights

    @property
    def missing_keypoints(self) -> tuple[IntEnum, ...]:
        """
        Target keypoints that no rule derives.

        Returns
        -------
        tuple[IntEnum, ...]
            Members of the target enum, in index order.
        """
        is_derived: BoolArray = self._weights.any(axis=1)
        return tuple(
            keypoint for keypoint, derived in zip(self.target.keypoints, is_derived, strict=True) if not derived
        )

    @property
    def approximate_keypoints(self) -> tuple[IntEnum, ...]:
        """
        Target keypoints derived only by approximate rules.

        Returns
        -------
        tuple[IntEnum, ...]
            Members of the target enum, in index order.
        """
        return tuple(
            keypoint
            for keypoint, approximate in zip(self.target.keypoints, self._is_approximate, strict=True)
            if approximate
        )

    def convert[PosesT: Poses[CoordinateSpace[object]]](
        self, poses: PosesT, is_approximation_allowed: bool = False
    ) -> PosesT:
        """
        Convert poses to the target layout.

        Parameters
        ----------
        poses : PosesT
            Poses of one image or of a batch, in the source layout. Poses relative to a root keypoint the target
            layout lacks need another space first.
        is_approximation_allowed : bool
            Whether to apply approximate rules; otherwise their targets are missing.

        Returns
        -------
        PosesT
            The same persons in the target layout, keeping person scores, boxes and track ids. Relative depths are
            derived as the coordinates are.

        Raises
        ------
        ValueError
            If ``poses`` is not in the source layout.
        """
        if poses.layout is not self.source:
            raise ValueError(f"Conversion expects layout {self.source.name!r}, got {poses.layout.name!r}.")
        is_active: BoolArray = ~self._is_approximate | is_approximation_allowed
        weights: FloatArray = self._weights * is_active[:, np.newaxis]
        is_required: BoolArray = weights > 0
        is_derived: BoolArray = is_required.any(axis=1)
        is_valid_source: BoolArray = poses.is_valid[:, np.newaxis, :]
        is_valid: BoolArray = is_derived & ~(is_required & ~is_valid_source).any(axis=2)
        known_coordinates: FloatArray = np.where(poses.is_valid[:, :, np.newaxis], poses.coordinates, 0.0)
        coordinates: FloatArray = np.einsum("ts,nsd->ntd", weights, known_coordinates)
        coordinates[~is_valid] = np.nan
        depths: FloatArray | None = None
        if poses.relative_depths is not None:
            depths = np.where(poses.is_valid, poses.relative_depths, 0.0) @ weights.T
            depths = np.where(is_valid, depths, np.nan).astype(poses.relative_depths.dtype, copy=False)
        source_scores: FloatArray = np.where(is_required, poses.scores[:, np.newaxis, :], np.inf).min(axis=2)
        scores: FloatArray = np.where(is_valid, source_scores, 0.0)
        return replace(
            poses,
            layout=self.target,
            coordinates=coordinates.astype(poses.coordinates.dtype, copy=False),
            scores=scores.astype(poses.scores.dtype, copy=False),
            is_valid=is_valid,
            relative_depths=depths,
        )
