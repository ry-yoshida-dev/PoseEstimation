from __future__ import annotations

import numpy as np


class ReadOnlyArray:
    """
    Keeps the arrays of poses, layouts and conversions from being changed after they were checked.

    ``np.asarray`` returns the caller's own array untouched whenever its dtype already fits. Storing that array
    directly makes ``frozen=True`` a statement about the fields alone: the contents stay writable, so
    ``poses.coordinates[0, 0] = 0`` would quietly rewrite an object documented as immutable.

    Taking a read-only view copies no data and closes that door. What it cannot close is the caller's own reference:
    whoever built the array can still write through it. Hand a value type an array and treat it as given away, or
    pass a copy.
    """

    @staticmethod
    def of[ArrayT: np.ndarray](values: ArrayT) -> ArrayT:
        """
        View an array so that it cannot be written through.

        Parameters
        ----------
        values : ArrayT
            Array to protect. Already read-only arrays are returned unchanged.

        Returns
        -------
        ArrayT
            View sharing ``values``' memory with writing disabled.
        """
        if not values.flags.writeable:
            return values
        view = values.view()
        view.flags.writeable = False
        return view
