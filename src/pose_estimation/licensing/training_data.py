from __future__ import annotations

from license_kit import DatasetTerms, LicenseCombination, LicenseDefinition, LicenseExpression


class TrainingData:
    """
    Combines the license of weights with the terms of every dataset they were trained on, pre-training included.
    """

    @staticmethod
    def licensing(weights_license: LicenseExpression, datasets: tuple[DatasetTerms, ...]) -> LicenseExpression:
        """
        Combine the licensing of weights, as ``license_kit.UsePolicy`` assesses it.

        Parameters
        ----------
        weights_license : LicenseExpression
            License the weights are published under, combined with the license of weights they were initialized
            from when that differs.
        datasets : tuple[DatasetTerms, ...]
            Training datasets, without repeats.

        Returns
        -------
        LicenseExpression
            ``LicenseCombination(parts=(weights_license, *dataset terms))``.

        Raises
        ------
        ValueError
            If a dataset repeats.
        """
        if len(set(datasets)) != len(datasets):
            raise ValueError(f"datasets must not repeat. got {datasets}")
        terms: tuple[LicenseDefinition, ...] = tuple(dataset.definition for dataset in datasets)
        return LicenseCombination(parts=(weights_license, *terms))
