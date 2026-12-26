from typing import Protocol


class PresetSettings(Protocol):
    """
    Settings a preset holds: any settings dataclass naming its weights.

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
