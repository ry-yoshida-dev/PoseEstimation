# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Removed

- **Breaking:** `ObjectKeypointSimilarity`, the `metrics` package and `KeypointLayout.oks_sigmas`. Scoring poses
  against ground truth is not part of estimating them.

## [0.2.0] - 2026-12-27

### Changed

- **Breaking:** `PoseStyleConfig.palette` is a `color.CategoricalPalette`, which Color 0.2.0 builds directly from the
  YAML section in place of the removed `PaletteConfig`: `{preset: okabe_ito}` is unchanged, and custom colors are
  written `colors: [{value: '#ff0000'}]` in place of `hex_colors: ['#ff0000']`.
- The `visualization` extra requires Color 0.2.0 and ImageDrawing 0.2.1; installing 0.1.0 now resolves Color 0.2.0,
  whose missing `PaletteConfig` breaks `pose_estimation.visualization`.

## [0.1.0] - 2026-12-26

### Added

- `POSE_WEIGHTS`, the `model_downloader.ModelCatalog` of every packaged checkpoint; the ViTPose checkpoints are
  declared as Hub snapshots and also found by their repository id.
- `method_parameters` on `TopDownSettings`, `BottomUpSettings` and `LifterSettings`: the method's parameter
  dataclass, built once on construction and compared in place of the `parameters` mapping.
- `weights_license` on `TopDownSettings`, `BottomUpSettings` and `LifterSettings`: the `license_kit.License` of local
  weights, checked against the use policy in place of `license_kit.UNDECLARED_LICENSE`; a `ValueError` for catalog
  weights. The presets write it as `null`.
- The release workflow and the CI `install` job, which installs the package from the package index.

### Changed

- **Breaking:** `TopDownSettings.build`, `BottomUpSettings.build` and `LifterSettings.build` take only a
  `ModelDownloader`, which carries the Hub settings and the use policy; `None` takes `ModelDownloader()`.
- **Breaking:** `PoseConfig` holds one `model_downloader`, built from a `model_downloader` section (with its
  `hub_settings`) and the `use_policy` section, in place of the `hub` and `use_policy` fields; estimators are built
  with `config.top_down.build(config.model_downloader)`.
- **Breaking:** local weights without a `weights_license` are checked against `license_kit.UNDECLARED_LICENSE` when a
  use policy is given: a use needing any permission is refused unless the policy accepts unspecified uses.
- **Breaking:** RTMO's `nms_score_threshold` is held by `RtmoParameters` alone: the presets no longer write it, and
  `BottomUpPoseEstimator` requires it.
- **Breaking:** `TopDownParameters.open_graph` and `LifterParameters.open_graph` take a `model_downloader.DownloadedModel`;
  `BottomUpParameters.build_estimator` and `LifterParameters.build_lifter` take the graph and its use assessment.
- **Breaking:** the dependencies on the sibling packages are versions from the package index: license-kit 0.3.0,
  hugging-face-account 0.2.0, file-downloader 0.2.0, model-downloader 0.2.0, color 0.1.1 and image-drawing 0.1.1;
  the visualization configs take `color.ReadableTextColor` and `image_drawing.BoxLabelPlacement` sections directly.

### Removed

- **Breaking:** `PoseWeightsCatalog`; use `POSE_WEIGHTS`.
- **Breaking:** `ResolvedWeights`, `WeightsResolver` and `DownloaderChoice`; `ModelDownloader.resolve` and
  `ModelDownloader.assess` take their place.
- **Breaking:** `PoseConfig.build_top_down`, `build_bottom_up` and `build_lifter`, and the `licensing`, `hub_settings`
  and `use_policy` arguments of the settings' `build`; the license of local weights is the `weights_license` field.
- **Breaking:** `TrainingData` and the `licensing` package; weights declare `training_datasets`.
- **Breaking:** `build_parameters()` of the settings (use `method_parameters`), `LoadedGraph`, `MethodSettingsKey`,
  `BottomUpParameters.check_weights` and `OpenMmlabOnnxArchive.nms_score_threshold`.
