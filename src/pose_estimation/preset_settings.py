from typing import Protocol


class PresetSettings(Protocol):
    """
    What ``PresetCatalog`` needs of the settings it reads a preset into: that they name their weights.

    Attributes
    ----------
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local file.
    """

    @property
    def weights(self) -> str:
        """
        Name of catalog weights, or path of a local file.

        Returns
        -------
        str
            The weights.
        """
        ...
