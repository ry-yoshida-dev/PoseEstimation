from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType

import numpy as np
from array_type import IndexArray

from ..read_only_array import ReadOnlyArray
from .body_part import BodyPart
from .edge import Edge
from .edge_side_policy import EdgeSidePolicy
from .group import KeypointGroup
from .lateral_name import LateralName
from .layout_restriction import LayoutRestriction
from .selector import KeypointReference, KeypointSelector
from .side import Side


@dataclass(frozen=True, eq=False)
class KeypointLayout:
    """
    What each keypoint index of a pose format means, for every pose, estimator and drawing.

    The order comes from an ``IntEnum`` whose member values are the keypoint indices (``CocoKeypoint.RIGHT_ELBOW
    == 8``), so code that knows the format indexes arrays type-safely, while generic code, conversions and
    visualizers work through this object. Names are the lowercase member names and follow :class:`LateralName`:
    sides and left-right flip pairs are derived from them, never written as separate tables. Everything is
    validated at construction, so a new format is added as data alone.

    Layouts compare by identity: each format has one layout object, and :meth:`restricted_to` gives one object per set
    of keypoints. A restricted layout keeps the enum of the whole format, so its members and names still find their
    keypoints (:meth:`index_of`, :meth:`indices_of`), but their integer values are indices of the whole format only.

    Parameters
    ----------
    name : str
        Identifier of the format, such as ``"coco_17"``.
    keypoint_type : type[IntEnum]
        Enum of the keypoints; member values must be ``0..K-1`` in definition order.
    edges : tuple[Edge, ...]
        Skeleton edges, each listed once in either direction.
    groups : Mapping[BodyPart, KeypointGroup]
        Body parts the format can express.
    reference : str
        Where the order and skeleton come from.
    restriction : LayoutRestriction | None
        What :meth:`restricted_to` restricted the layout from; None for a whole format.

    Raises
    ------
    ValueError
        If the enum, names, edges or groups are inconsistent.
    TypeError
        If an edge or group uses members of another layout's enum.
    """

    name: str
    keypoint_type: type[IntEnum]
    edges: tuple[Edge, ...]
    groups: Mapping[BodyPart, KeypointGroup]
    reference: str = ""
    restriction: LayoutRestriction | None = field(default=None, repr=False, kw_only=True)
    _keypoints: tuple[IntEnum, ...] = field(init=False, repr=False)
    _index_by_name: Mapping[str, int] = field(init=False, repr=False)
    _sides: tuple[Side, ...] = field(init=False, repr=False)
    _flip_permutation: IndexArray | None = field(init=False, repr=False)
    _edge_indices: IndexArray = field(init=False, repr=False)
    _group_indices: Mapping[BodyPart, IndexArray] = field(init=False, repr=False)
    _restrictions: dict[tuple[int, ...], KeypointLayout] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A layout needs a name.")
        keypoints: tuple[IntEnum, ...]
        if self.restriction is None:
            keypoints = tuple(self.keypoint_type)
            self._validate_keypoints(keypoints)
        else:
            keypoints = self.restriction.full.keypoints_at(self.restriction.indices)
        names: tuple[str, ...] = tuple(keypoint.name.lower() for keypoint in keypoints)
        index_by_name: dict[str, int] = {name: index for index, name in enumerate(names)}
        flip_permutation: IndexArray | None = self._derive_flip_permutation(names, index_by_name)
        edge_indices: IndexArray = self._validate_edges(len(keypoints))
        group_indices: dict[BodyPart, IndexArray] = self._resolve_groups(index_by_name)
        object.__setattr__(self, "groups", MappingProxyType(dict(self.groups)))
        object.__setattr__(self, "_keypoints", keypoints)
        object.__setattr__(self, "_index_by_name", MappingProxyType(index_by_name))
        object.__setattr__(self, "_sides", tuple(LateralName.side_of(name) for name in names))
        object.__setattr__(
            self, "_flip_permutation", None if flip_permutation is None else ReadOnlyArray.of(flip_permutation)
        )
        object.__setattr__(self, "_edge_indices", ReadOnlyArray.of(edge_indices))
        object.__setattr__(self, "_group_indices", MappingProxyType(group_indices))

    def _validate_keypoints(self, keypoints: tuple[IntEnum, ...]) -> None:
        if not keypoints:
            raise ValueError(f"Layout {self.name!r} has no keypoints.")
        if len(self.keypoint_type.__members__) != len(keypoints):
            raise ValueError(f"Layout {self.name!r} uses enum aliases; every keypoint needs its own value.")
        values: list[int] = [int(keypoint) for keypoint in keypoints]
        if values != list(range(len(keypoints))):
            raise ValueError(f"Keypoint values of layout {self.name!r} must be 0..{len(keypoints) - 1} in order.")
        for keypoint in keypoints:
            if keypoint.name != keypoint.name.upper():
                raise ValueError(f"Keypoint member {keypoint.name!r} of layout {self.name!r} must be upper case.")

    def _derive_flip_permutation(self, names: tuple[str, ...], index_by_name: Mapping[str, int]) -> IndexArray | None:
        mirrored: list[int] = []
        for name in names:
            mirror_index: int | None = index_by_name.get(LateralName.mirror(name))
            if mirror_index is None:
                if self.restriction is not None:
                    return None
                raise ValueError(
                    f"Keypoint {name!r} of layout {self.name!r} has no mirror {LateralName.mirror(name)!r}."
                )
            mirrored.append(mirror_index)
        return np.asarray(mirrored, dtype=np.intp)

    def _check_member(self, keypoint: int, context: str) -> None:
        if isinstance(keypoint, IntEnum) and not isinstance(keypoint, self.keypoint_type):
            raise TypeError(
                f"{context} of layout {self.name!r} uses {keypoint!r}, not a member of {self.keypoint_type.__name__}."
            )

    def _validate_edges(self, size: int) -> IndexArray:
        seen: set[frozenset[int]] = set()
        for edge in self.edges:
            for endpoint in (edge.start, edge.end):
                self._check_member(endpoint, "An edge")
                if endpoint >= size:
                    raise ValueError(f"Edge {edge} of layout {self.name!r} is outside 0..{size - 1}.")
            if edge.endpoints in seen:
                raise ValueError(f"Edge {edge} of layout {self.name!r} is listed twice.")
            seen.add(edge.endpoints)
        return np.asarray([(edge.start, edge.end) for edge in self.edges], dtype=np.intp).reshape(-1, 2)

    def _resolve_groups(self, index_by_name: Mapping[str, int]) -> dict[BodyPart, IndexArray]:
        resolved: dict[BodyPart, frozenset[int]] = {}

        def resolve(part: BodyPart, path: tuple[BodyPart, ...]) -> frozenset[int]:
            if part in path:
                raise ValueError(f"Body parts of layout {self.name!r} nest in a cycle: {(*path, part)}.")
            cached: frozenset[int] | None = resolved.get(part)
            if cached is not None:
                return cached
            group: KeypointGroup | None = self.groups.get(part)
            if group is None:
                raise ValueError(f"Layout {self.name!r} nests undefined body part {part} in {path[-1]}.")
            for keypoint in group.keypoints:
                self._check_member(keypoint, f"Body part {part}")
            members: set[int] = {index_by_name[keypoint.name.lower()] for keypoint in group.keypoints}
            for subpart in group.subparts:
                members |= resolve(subpart, (*path, part))
            resolved[part] = frozenset(members)
            return resolved[part]

        return {part: ReadOnlyArray.of(np.asarray(sorted(resolve(part, ())), dtype=np.intp)) for part in self.groups}

    def __len__(self) -> int:
        return len(self._keypoints)

    def __repr__(self) -> str:
        return f"KeypointLayout(name={self.name!r}, size={len(self)})"

    @property
    def size(self) -> int:
        """
        Number of keypoints.

        Returns
        -------
        int
            K.
        """
        return len(self._keypoints)

    @property
    def full(self) -> KeypointLayout:
        """
        The whole layout of the format.

        Returns
        -------
        KeypointLayout
            The layout this one was restricted from, or the layout itself when it is not restricted.
        """
        return self if self.restriction is None else self.restriction.full

    @property
    def keypoints(self) -> tuple[IntEnum, ...]:
        """
        Keypoint enum members in index order.

        Returns
        -------
        tuple[IntEnum, ...]
            K members.
        """
        return self._keypoints

    @property
    def names(self) -> tuple[str, ...]:
        """
        Snake_case keypoint names in index order.

        Returns
        -------
        tuple[str, ...]
            K names.
        """
        return tuple(self._index_by_name)

    @property
    def sides(self) -> tuple[Side, ...]:
        """
        Side of every keypoint, derived from its name.

        Returns
        -------
        tuple[Side, ...]
            K sides.
        """
        return self._sides

    @property
    def flip_permutation(self) -> IndexArray:
        """
        Index of each keypoint's left-right mirror, for reordering after a horizontal flip.

        ``flipped[..., k, :] = mirrored_coordinates[..., flip_permutation[k], :]``. The permutation is its own
        inverse, and midline keypoints map to themselves.

        Returns
        -------
        IndexArray
            Read-only array of shape (K,).

        Raises
        ------
        ValueError
            If the layout is restricted to one side, such as the right hand, whose mirror images it lacks.
        """
        if self._flip_permutation is None:
            raise ValueError(f"Layout {self.name!r} lacks the mirror images of some keypoints.")
        return self._flip_permutation

    @property
    def flip_pairs(self) -> tuple[tuple[int, int], ...]:
        """
        Pairs of mirrored keypoints, as (left index, right index) sorted by the left index.

        Returns
        -------
        tuple[tuple[int, int], ...]
            One pair per left keypoint; a restricted layout leaves out keypoints without their mirror image.
        """
        return tuple(
            (index, self._index_by_name[LateralName.mirror(name)])
            for name, index in self._index_by_name.items()
            if self._sides[index] is Side.LEFT and LateralName.mirror(name) in self._index_by_name
        )

    @property
    def edge_indices(self) -> IndexArray:
        """
        Skeleton edges as index pairs.

        Returns
        -------
        IndexArray
            Read-only array of shape (E, 2) with the start and end index of each edge.
        """
        return self._edge_indices

    @property
    def parts(self) -> tuple[BodyPart, ...]:
        """
        Body parts the layout defines.

        Returns
        -------
        tuple[BodyPart, ...]
            Parts in definition order.
        """
        return tuple(self.groups)

    def supports(self, part: BodyPart) -> bool:
        """
        Whether the layout defines a body part.

        Parameters
        ----------
        part : BodyPart
            Part to look up.

        Returns
        -------
        bool
            True if ``part`` can be selected.
        """
        return part in self._group_indices

    def restricted_to(self, parts: Collection[BodyPart]) -> KeypointLayout:
        """
        Layout of the keypoints of some body parts only.

        The keypoints are the union of the parts in the order of this layout, whatever the order, overlap or nesting
        of ``parts``. Names, sides and flip pairs stay as they are; edges are kept when both ends are, and body parts
        when all their keypoints are, both re-indexed. The same keypoints always give the same layout object, also
        when a restricted layout is restricted further, and all keypoints give the whole layout itself.

        Parameters
        ----------
        parts : Collection[BodyPart]
            Parts to keep; none keeps every keypoint.

        Returns
        -------
        KeypointLayout
            The restricted layout, named after the whole one and the outermost parts it holds, such as
            ``coco_wholebody_133:right_hand+face``.

        Raises
        ------
        ValueError
            If the layout does not define a part; the message lists the parts it supports.
        """
        unsupported: list[str] = [part.value for part in parts if not self.supports(part)]
        if unsupported:
            supported: str = ", ".join(part.value for part in self.parts)
            raise ValueError(f"Layout {self.name!r} has no body parts {unsupported}. supported: {supported}")
        if not parts:
            return self
        full: KeypointLayout = self.full
        indices: tuple[int, ...] = tuple(sorted({index for part in parts for index in full.indices_of(part).tolist()}))
        if len(indices) == full.size:
            return full
        cached: KeypointLayout | None = full._restrictions.get(indices)
        # ``setdefault`` keeps the first layout when two threads restrict to the same keypoints at once.
        return full._restrictions.setdefault(indices, full._restrict(indices)) if cached is None else cached

    def _restrict(self, indices: tuple[int, ...]) -> KeypointLayout:
        positions: dict[int, int] = {index: position for position, index in enumerate(indices)}
        members: dict[BodyPart, frozenset[int]] = {
            part: frozenset(self._group_indices[part].tolist()) for part in self.groups
        }
        kept: dict[BodyPart, frozenset[int]] = {part: own for part, own in members.items() if own <= positions.keys()}
        outermost: list[str] = [
            part.value for part, own in kept.items() if not any(own < other for other in kept.values())
        ]
        return KeypointLayout(
            name=f"{self.name}:{'+'.join(outermost)}",
            keypoint_type=self.keypoint_type,
            edges=tuple(
                Edge(positions[int(edge.start)], positions[int(edge.end)])
                for edge in self.edges
                if edge.endpoints <= positions.keys()
            ),
            groups={part: self.groups[part] for part in kept},
            reference=self.reference,
            restriction=LayoutRestriction(full=self, indices=ReadOnlyArray.of(np.asarray(indices, dtype=np.intp))),
        )

    def index_of(self, keypoint: KeypointReference) -> int:
        """
        Index of one keypoint.

        Parameters
        ----------
        keypoint : KeypointReference
            Member of this layout's enum, or a snake_case name.

        Returns
        -------
        int
            Index in ``0..K-1``.

        Raises
        ------
        TypeError
            If ``keypoint`` is a member of another layout's enum.
        KeyError
            If the layout has no such keypoint.
        """
        name: str
        if isinstance(keypoint, IntEnum):
            self._check_member(keypoint, "A keypoint reference")
            name = keypoint.name.lower()
        else:
            name = keypoint
        index: int | None = self._index_by_name.get(name)
        if index is None:
            raise KeyError(f"Layout {self.name!r} has no keypoint named {name!r}.")
        return index

    def keypoint_at(self, index: int) -> IntEnum:
        """
        Keypoint enum member at an index.

        Parameters
        ----------
        index : int
            Index in ``0..K-1``.

        Returns
        -------
        IntEnum
            The member.

        Raises
        ------
        IndexError
            If ``index`` is outside the layout.
        """
        if not 0 <= index < len(self._keypoints):
            raise IndexError(f"Layout {self.name!r} has no keypoint {index}; it has {len(self._keypoints)}.")
        return self._keypoints[index]

    def keypoints_at(self, indices: IndexArray) -> tuple[IntEnum, ...]:
        """
        Look up the keypoint enum members at several indices.

        Parameters
        ----------
        indices : IndexArray
            Indices in ``0..K-1``, shape (M,).

        Returns
        -------
        tuple[IntEnum, ...]
            M members, in the order of ``indices``.

        Raises
        ------
        IndexError
            If an index is outside the layout.
        """
        positions: list[int] = indices.tolist()
        return tuple(self.keypoint_at(position) for position in positions)

    def side_of(self, keypoint: KeypointReference) -> Side:
        """
        Side of one keypoint.

        Parameters
        ----------
        keypoint : KeypointReference
            Member of this layout's enum, or a snake_case name.

        Returns
        -------
        Side
            The keypoint's side.
        """
        return self._sides[self.index_of(keypoint)]

    def indices_on(self, side: Side) -> IndexArray:
        """
        Find the indices of every keypoint on one side.

        Parameters
        ----------
        side : Side
            Side to select.

        Returns
        -------
        IndexArray
            Ascending indices.
        """
        return np.asarray([index for index, own in enumerate(self._sides) if own is side], dtype=np.intp)

    def members_of(self, part: BodyPart) -> tuple[IntEnum, ...]:
        """
        Resolve the keypoints of a body part, including its nested parts.

        Parameters
        ----------
        part : BodyPart
            Part to resolve.

        Returns
        -------
        tuple[IntEnum, ...]
            Members in index order.
        """
        return self.keypoints_at(self.indices_of(part))

    def indices_of(self, selector: KeypointSelector) -> IndexArray:
        """
        Resolve the indices selected by a body part, one keypoint, or a sequence of keypoints.

        Parameters
        ----------
        selector : KeypointSelector
            A body part gives its members in index order; a sequence gives its keypoints in the given order.

        Returns
        -------
        IndexArray
            Read-only array of shape (M,).

        Raises
        ------
        KeyError
            If the layout does not define the body part or a keypoint name.
        TypeError
            If a keypoint is a member of another layout's enum.
        """
        if isinstance(selector, BodyPart):
            indices: IndexArray | None = self._group_indices.get(selector)
            if indices is None:
                raise KeyError(f"Layout {self.name!r} does not define body part {selector}.")
            return indices
        references: Sequence[KeypointReference] = (selector,) if isinstance(selector, IntEnum | str) else selector
        return ReadOnlyArray.of(np.asarray([self.index_of(keypoint) for keypoint in references], dtype=np.intp))

    def edge_sides(self, policy: EdgeSidePolicy = EdgeSidePolicy.LATERAL_PRIORITY) -> tuple[Side, ...]:
        """
        Side of every edge, derived from the sides of its endpoints, for coloring the skeleton.

        Parameters
        ----------
        policy : EdgeSidePolicy
            Rule for edges between the midline and one side.

        Returns
        -------
        tuple[Side, ...]
            One side per edge, in the order of ``edges``.
        """
        return tuple(policy.resolve(self._sides[edge.start], self._sides[edge.end]) for edge in self.edges)
