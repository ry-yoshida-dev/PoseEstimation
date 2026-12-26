# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `body_parts` on `TopDownSettings`, `BottomUpSettings` and `LifterSettings`, and `pose-estimate --body-parts`: the
  body parts the results hold, by name, such as `[face, right_hand]`; empty, the default and the value of every preset,
  keeps every keypoint. Unknown names and parts the layout lacks are reported when the settings are made.
- `KeypointLayout.restricted_to`, `full` and `restriction`, `LayoutRestriction` and `BodyPart.from_names`: the layout of
  some body parts of a format, one object per set of keypoints.
- `model_layout` on the estimators and the lifter: the whole layout the model works in; `layout` is that of the results.

### Changed

- **Breaking:** `HeatmapRefinement.DARK` (`dark`) is the refinement the ViTPose paper was evaluated with, named
  `DARK_LEGACY` (`dark_legacy`) before. Replace `dark_legacy` by `dark`; results do not change.
- **Breaking:** the `cropping` package is `input_sampling`, since whole images are cut with it too. `CropRegions` is
  `InputRegions`, `CropAlignment` is `InputAlignment`, `CropSampler` is `SamplingLibrary`, `TorchCropper` is
  `TorchSampler` and `OpenCvCropper` is `OpenCvSampler`, the latter two with `sample` in place of `crop`. The
  configuration keys and values are unchanged.
- **Breaking:** the `decoding` package is gone: `KeypointDecoder` and `CropKeypoints`, like `CropPlacement` and
  `CropSettings` of `cropping`, live in `models.top_down`, `HeatmapKeypointDecoder` in
  `models.top_down.methods.vitpose` and `SimccKeypointDecoder` in `models.top_down.methods.rtmpose`.
  `HeatmapRefinement`, `SimccScoreRule`, `CropPlacement` and `CropSettings` are still imported from `pose_estimation`.
- **Breaking:** `BoxShape` is `image_drawing.BoxShape`, with the same values.
- Boxes are drawn by ImageDrawing: corner brackets are pixel-aligned, `box_corner_length` is measured on the drawn
  outline, and boxes cover each other in person order. Labels of all sizes are placed in one order of person scores.
- A derived keypoint always scores as its weakest source, the former default.

### Fixed

- `HostUpload` waits for every copy that does not go to CUDA. On Apple MPS, images or boxes the caller overwrote right
  after the call could reach the model with the new values.

### Removed

- **Breaking:** `HeatmapRefinement.DARK` in the sense of mmpose 1.x and `DARK_TRANSFORMERS`, `BlurBorder`,
  `GaussianBlur`, `TaylorRefinement` and `VitPoseParameters.is_shifting_flipped_heatmaps`; no preset used them.
- **Breaking:** `VitPoseExpert.AI_CHALLENGER`, `AP_10K` and `APT_36K`, whose keypoints have no layout here.
- **Breaking:** `TopDownMethod.trained_alignment`; the presets write the alignment.
- **Breaking:** `PoseBatch.flip_horizontal`, `CoordinateSpace.mirror` and `mirror_boxes`, and `PixelOrigin.mirror_sum`.
- **Breaking:** `is_visible` of `PoseBatch` and `PoseSelection`; use `is_valid`.
- **Breaking:** `PoseSequence.track`; select a person by `track_ids` in each frame.
- **Breaking:** `DerivedScorePolicy`, the `score_policy` argument of `LayoutConversion.apply`, and
  `DerivedKeypoint.weights`; sources are averaged with equal weights.
- **Breaking:** `ReferenceLength.FIXED_PIXELS`, `SizeReference.fixed_pixels`, `PoseStyle.uniform` and `PoseStyle.flat`.
  Use a `SizeRule` with `ratio=0` and equal bounds for fixed sizes,
  `SizeReference(kind=ReferenceLength.IMAGE_DIAGONAL)` for `uniform`, and
  `PoseStyle(outline_color=None, confidence_opacity=ConfidenceOpacity(minimum_opacity=1.0))` for `flat`.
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
