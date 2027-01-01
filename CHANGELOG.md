# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.13.0] - 2027-01-01

### Changed

- ArrayUtility 0.3.0 is needed, which replaces `ReadOnlyArray` with `create_read_only_view`.

## [0.12.0] - 2026-12-31

### Changed

- ModelDownloader 0.8.0 is needed, whose declaration of weights is not compatible with earlier versions.

## [0.11.0] - 2026-12-31

### Added

- `has_relative_depths` of the estimators, the poses and their tensors: whether there are depths, for an estimator before it
  estimates anything.

## [0.10.0] - 2026-12-30

### Added

- RTMW3D (`top_down/rtmw3d/l_cocktail14_384x288` and `x_cocktail14_384x288`): 133 whole-body keypoints with the depth of
  each from the hips, on PyTorch, or ONNX Runtime and Triton after `Rtmw3dExporter`.
- `relative_depths` in the poses, their tensors and the JSON files of `pose-estimate`.
- `SpatialPoseReconstructor` turns such poses into 3D poses in meters, in front of the camera when its matrix is known.
- `SpatialPoseVisualizer` draws 3D poses from any side; `pose-estimate --spatial-drawing-directory` writes the drawings.

### Changed

- Needs ModelLoader 0.2.1.

## [0.9.0] - 2026-12-29

### Changed

- Images given to an estimator that runs on the CPU are cropped by OpenCV, as mmpose does, unless `sampler` names a library.
  Crops take about a tenth of the time. Keypoints of a few crops move, confident ones by about a pixel at most in a trial
  with RTMPose; the tensor API still samples with PyTorch.
  `cropping.sampler` and the `sampler` of RTMO are `null` by default and in the presets; `torch` keeps the former results.

### Fixed

- `select` of `PoseBatch` and `PoseResult` takes lists of rows again, which 0.8.0 stopped with an `AttributeError`.

## [0.8.0] - 2026-12-29

Needs ImageTools 0.3.0.

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- PyTorch crops the inputs without copying whole images to `float32`, and the same whatever the number of images. Input
  pixels, and so keypoints, change slightly.
- `estimate_boxes`, `estimate_crops` and `estimate_images` load images as the mini-batches need them, at most
  `InputSampler.MAX_LOADED_PIXELS` at once, instead of padding all of them to one size and uploading them together.
  Images without a box are not loaded.
- `MotionBertLifter.lift` allocates memory for the frames a track spans, not for every track in every frame.
- **Breaking:** `MotionBertLifter.lift` marks the poses of tracks with fewer than 4 located keypoints in all their
  frames as invalid, with NaN coordinates, instead of returning the model's answer to an empty input as valid.
- **Breaking:** `select` of `PoseBatch`, `PoseResult` and, on the CPU, `PoseTensors` raises `IndexError` for negative
  rows, which took persons from the end. `PoseTensors.select` also does for rows past the end.
- **Breaking:** `triton_model_name` with another runtime than Triton raises `ValueError`; it was ignored.
- **Breaking:** `CropPlacement.from_slices` raises `ValueError` for empty, inverted or non-finite regions, and
  `CropPlacement` for image sizes that are not finite.
- **Breaking:** `estimate_boxes` raises `ValueError` for infinite box scores before the model runs.
- **Breaking:** `pose-estimate` refuses `--boxes-directory` with a bottom-up estimator, configs with both a `top_down`
  and a `bottom_up` section, and confidences in box files that are not finite numbers or null.
- **Breaking:** the boxes of `RtmoPoseEstimator` are clipped to the image, as those of ObjectDetection are, and persons
  whose box is wholly outside it, on the border around the scaled image, are dropped. Keypoints are not clipped.
- **Breaking:** `pose-estimate` refuses an `--output-directory` or `--drawing-directory` in which a written file would
  replace a box file or an image, which it overwrote without a warning, and `--min-box-score nan`, which kept every box.
- **Breaking:** `pose-estimate` refuses images whose names differ only in case or in the Unicode form of accents; where
  the file system keeps one file for both, the poses of one were lost. It also refuses directories and files it cannot write to before the
  model is loaded, and stops with an error message when a file cannot be written later.
- **Breaking:** `PoseTensors.select` takes `int64` or `int32` rows only. `uint8` rows were taken for a mask.
- **Breaking:** settings that only failed at the first image, or made every pose invalid, are refused: a `padding` or
  `simcc_split_ratio` that is not finite, an RTMO `fill_value` outside `[0, 255]`, MotionBERT sizes that are not finite
  or leave no hidden unit, and, when ViTPose is loaded, an input size other than the checkpoint's or a
  `dark_kernel_size` too wide for the heatmaps.
- **Breaking:** `CropPlacement.from_slices` raises `ValueError` for infinite crop sizes, and `MotionBertLifter` with
  `IMAGE` normalization for image sizes that are not positive and finite.
- `pose-estimate` reads the box files before it loads the model, and reports and skips images without one; it stops
  when no image has one.

### Fixed

- Models with another number of keypoints than the layout of the settings are refused. With `body_parts` or a flip
  test, keypoints of the wrong meaning were returned.
- SimCC outputs whose bins do not fit the input size and split ratio of the settings are refused. Every keypoint was
  scaled by the ratio of the sizes.
- `pose-estimate` reports weights that cannot be loaded, and output directories that are files, as an error message
  instead of a traceback, the directories before the model is loaded.
- `PoseTensors.to_batch` copies on the CPU too: changing the keypoints, scores or boxes of the tensors, or the boxes
  given to the estimator, afterwards changed the batch.
- The confidences `MotionBertLifter.lift` gives its model are limited to 1 with either normalization.
- The coordinates invalid keypoints hold no longer change what `MotionBertLifter.lift` returns, and infinite ones no
  longer raise.
- `MotionBertLifter.lift_tensors` returns an empty tensor without tracks or frames, instead of failing.
- The boxes and box scores `estimate_box_tensors` returns are copies without a gradient: changing the caller's tensors
  afterwards changed the result.
- Changing the `parameters` mapping given to `TopDownSettings` afterwards no longer changes the settings `replace` makes.
- Bare arrays given as images raise a `TypeError` that names the image.
- `pose-estimate` reports broken configuration files, and box files with unreadable, huge or deeply nested content, as an
  error message instead of a traceback.

## [0.7.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `PoseExportManifest` | `ExportedPoseModels` |
  | `VitPoseExportManifest` | `ExportedVitPoseModels` |
  | `MotionBertExportManifest` | `ExportedMotionBertModels` |
  | `models.export_manifest` | `export` |
  | `manifest` in the `export` folder of a model | `models` in the same folder |

## [0.6.0] - 2026-12-28

### Added

- `ConfidencePalette`, the colors of the keypoint scores.
- `normalized_scores` of `PoseResult` and `PoseBatch`: the scores limited to `[0, 1]`, which `PoseVisualizer` uses.
  `scores` stay as the model gave them.

### Changed

- `PoseRows`, what `PoseBatch` and `PoseResult` share, is now `Poses`.
- `PoseVisualizer` colors joints by their score, from purple at 0 to yellow at 1 (viridis), and draws them opaque over all edges.
  `PoseStyle(is_joint_colored_by_confidence=False)` colors them like the edges, as before.
- The default `SidePalette` is magenta for the left side, cyan for the right side and yellow for the midline.

## [0.5.0] - 2026-12-28

### Changed

- **Breaking:** `SamplingLibrary` is imported from `image_tools`, and `InputAlignment` is `image_tools.CropAlignment`. The
  regions and samplers of `pose_estimation.input_sampling` moved to ImageTools 0.2.0, which the `estimation` extra
  installs. Settings files and results are unchanged.

## [0.4.0] - 2026-12-28

InferenceEngine 0.4.0 and the ModelDownloader release with `WeightsSettings` are needed. Export directories written by 0.3.0 still load, and results are the same, up to
floating-point rounding for the top-down estimators.

### Added

- `TopDownLoader`, `BottomUpLoader` and `LifterLoader`, which load the estimator or lifter of their settings.
- `VitPoseExporter` and `MotionBertExporter` are imported from `pose_estimation`.

### Changed

- **Breaking:** settings are plain values, and `execution` holds `inference_engine.RuntimeSettings`, which the settings
  inherited before. In YAML files and overrides, `device`, `precision`, `runtime`, `onnx_runtime`, `triton_url` and
  `triton_protocol` move into an `execution:` section, and `max_batch_size` is its `batch_size`. The default batch size is
  16, instead of 64 (top-down), 8 (bottom-up) and 32 (lifter); the presets keep theirs.
- **Breaking:** the estimators and the lifter take their settings and the running model:
  `TopDownPoseEstimator(settings=, model=, decoder=, license=)`, `RtmoPoseEstimator(settings=, model=, license=)` and
  `MotionBertLifter(settings=, model=, license=)`, frozen dataclasses built by keyword; the decoders take the parameters of their backend.
- **Breaking:** `BottomUpSettings` and `LifterSettings` have one model each, so they have no `backend`, and `parameters`
  is a `RtmoParameters` or `MotionBertParameters`.
- **Breaking:** what depends on the backend is checked when an estimator is loaded, before anything is downloaded, and no
  longer when the settings are made: a runtime the model does not have, a missing `triton_model_name`, one given for
  ViTPose, now refused with every runtime, a ViTPose expert of another layout, and a license for catalog weights.
  Local ViTPose weights without `config_path` are refused before the weights are looked for.
- **Breaking:** the channel order and the normalization of model inputs are separate settings, and `PixelNormalization` is
  gone. `TopDownSettings` has `channel_order` and `normalization`, a `data_scaler.FixedStandardizer`;
  `BottomUpSettings` has only `channel_order`, as RTMO takes pixels that are not normalized. `InputSampler` takes both.
- The `estimation` extra installs `data-scaler`, and needs its release with `FixedStandardizer`.
- `import pose_estimation.models` and a ViTPose export run without importing transformers.
- MotionBERT checkpoints are read by `model_loader.StateDictLoader`, so the `estimation` extra installs `model-loader`.
- The `estimation` extra needs `model-downloader` 0.4.0, whose `TransformersWeightsFactory` declares the ViTPose weights.
- **Breaking:** the classes below are named after what they do or hold; results are the same.

  | Before | Now |
  | --- | --- |
  | `LayoutConversion`, `LayoutConversion.apply(poses)` | `LayoutConverter`, `LayoutConverter.convert(poses)` |
  | `LateralName` of `keypoints.lateral_name` | `LateralNameParser` of `keypoints.lateral_name_parser` |
  | `PoseSelection` | `SelectedKeypoints` of `results.selected_keypoints` |
  | `VitPoseDarkRefinement` of `models.top_down.backends.vitpose.dark_refinement` | `VitPoseDarkRefiner` of `models.top_down.backends.vitpose.dark_refiner` |
  | `PublishedOnnxModel.open(...)` of `models.published_model` | `PublishedOnnxModelLoader.load(...)` of `models.published_onnx_loader` |
  | `BoxFiles` of `cli.box_files` | `BoxFileReader` of `cli.box_file_reader` |

- `visualizer.style.readable_text_color` keeps its key and is a `color.TextColorChooser`, named `ReadableTextColor` before.

### Removed

- **Breaking:** the names below.

| Before | Now |
| --- | --- |
| `settings.build(downloader)` | `TopDownLoader.load(settings, downloader)`, `BottomUpLoader`, `LifterLoader` |
| `TopDownSettings(..., max_batch_size=8, device=Device.CPU)` | `TopDownSettings(..., execution=RuntimeSettings(batch_size=8, device=Device.CPU))` |
| `settings.max_batch_size`, `.device`, `.runtime` and so on | `settings.execution.batch_size`, `.device`, `.runtime` and so on |
| `backend: rtmo`, `backend: motionbert`, `BottomUpBackend`, `LifterBackend` | None: leave the key out |
| `backend_parameters` of `BottomUpSettings` and `LifterSettings` | `parameters` |
| `weights="name"`, `weights: name` | `weights=WeightsSettings(name="name")` of `model_downloader`, `weights: {name: name}` |
| `weights_license` | `weights.license` |
| `estimator.use_assessment` | `estimator.license`, always set; `license_kit.UseAssessment.of(estimator.license, use)` gives the requirements of a use |
| `pixels: {mean: ..., std: ..., channel_order: rgb}` of `top_down` | `channel_order: rgb`, `normalization: {mean: ..., standard_deviation: ...}` |
| `pixels: {mean: ..., std: ..., channel_order: bgr}` of `bottom_up` | `channel_order: bgr` |
| `PixelNormalization(mean, std, channel_order)` | `data_scaler.FixedStandardizer(mean=mean, standard_deviation=std)` and the setting `channel_order` |
| `heatmap_refinement: none`, `VitPoseHeatmapRefinement` | `dark_kernel_size: null` |
| `heatmap_refinement: dark` | None: leave the key out |
| `pose-estimate --max-batch-size` | `pose-estimate --batch-size` |
| `Device`, `Precision`, `RuntimeKind`, `OnnxAccelerator`, `OnnxRuntimeOptions`, `CudaOptions`, `CoreMLOptions`, `TensorRTOptions`, `TritonProtocol` of `pose_estimation` | the same names of `inference_engine` |
| `GraphExportSettings` given to `VitPoseExporter` or `MotionBertExporter` | `inference_engine.OnnxExportSettings` |
| `TopDownParameters`, `parameters.build_decoder(width, height)` | `VitPoseParameters` or `RtmPoseParameters`; `VitPoseKeypointDecoder(parameters)`, `RtmPoseKeypointDecoder(width, height, parameters)` |
| `pose_estimation.config.PoseConfig` | `pose_estimation.PoseConfig` |
| `pose_estimation.result` | `pose_estimation.results`, its modules no longer in `array` and `tensor` folders |
| `pose_estimation.runtime.ModelRuntime` | the loaders |
| `pose_estimation.runtime.PoseExportManifest`, `.PoseModel` | `pose_estimation.models.export_manifest`, `.model` |
| `models.bottom_up.backends.rtmo`, `models.lifting.backends.motionbert` | `models.bottom_up`, `models.lifting` |
| `models.top_down.backends.vitpose.graph.VitPoseGraph` | `models.top_down.backends.vitpose.network.VitPoseNetwork` |
| `RtmPoseOutput`, `RtmoOutput` | `RtmPoseKeypointDecoder.COLUMN_SCORES`, `.ROW_SCORES`; `RtmoPoseEstimator.PERSONS_OUTPUT`, `.KEYPOINTS_OUTPUT` |
| `AttentionAxis`, `BlockOrder` of the MotionBERT network | `is_temporal` of `MotionBertAttention`, `is_spatial_first` of `MotionBertBlock` |
| `DSTformer(dim_feat=...)` | `DSTformer(MotionBertArchitecture(dim_feat=...))` |
| `MotionBertCheckpoint` | `model_loader.StateDictLoader(state_key="model_pos", is_state_key_required=True).load(path)` |
| `OpenMmlabOnnxArchive` of `pose_estimation.weights` | the `model_downloader.ModelWeights` in `POSE_WEIGHTS` |
| `InputRegions.around_boxes` | `InputRegions.from_boxes` |

## [0.3.0] - 2026-12-27

### Added

- `body_parts` on `TopDownSettings`, `BottomUpSettings` and `LifterSettings`, and `pose-estimate --body-parts`: the
  body parts the results hold, by name, such as `[face, right_hand]`; empty, the default and the value of every preset,
  keeps every keypoint. Unknown names and parts the layout lacks are reported when the settings are made.
- `KeypointLayout.restricted_to`, `full` and `restriction`, `LayoutRestriction` and `BodyPart.from_names`: the layout of
  some body parts of a format, one object per set of keypoints.
- `model_layout` on the estimators and the lifter: the whole layout the model works in; `layout` is that of the results.
- `select(rows)` on `PoseBatch`, `PoseResult` and `PoseTensors`: keeps persons by their rows, so detections or embeddings
  of the same persons follow as `array[rows]`.
- `ImageCoordinateSpace.of_sizes`: one space per image size.
- ViTPose and MotionBERT run on ONNX Runtime and Triton: `VitPoseExporter().export(settings, directory)` and
  `MotionBertExporter().export(settings, directory)` write the graph and a manifest, for Triton with
  `GraphExportSettings(runtime=RuntimeKind.TRITON)`; the settings then load it with the directory as `weights` and
  `runtime` `onnx` or `triton`. Its use is assessed by the licensing of the weights it was made from.
- The `triton` extra, which installs the client of a Triton server.

### Changed

- **Breaking:** the estimators and the lifter return one `PoseBatch` over all images, in place of `PackedPoseBatch`,
  `PoseSequence` and the former `PoseBatch` of one image, which is now `PoseResult`. `batch[i]` is the `PoseResult` of
  image `i` (before: `image(i)`), `len(batch)` counts images (before: persons, now `person_count`), `row_groups` holds
  the rows of each image (before: `offsets` and `person_counts`) and `spaces` the image sizes (before: `image_sizes`).
  `PoseBatch.from_results` packs single images, such as tracked frames for the lifter.
- **Breaking:** `select(selector)` of poses is `select_keypoints(selector)`, and `take(rows)` is `select(rows)`.
- **Breaking:** `PoseTensors` holds `row_groups` (`inference_engine.TensorRowGroups`) in place of `offsets`, `spaces` in
  place of `image_sizes`, and `to_batch()` replaces `to_packed()`.
- **Breaking:** boxes are `geometry.Boxes2D` everywhere, value and format together: in `boxes` of poses, in
  `PoseVisualizer.draw`, in `CropPlacement.from_slices` and in `estimate_box_tensors`, which loses its `box_format`
  argument. Results keep the format the boxes were given in; `boxes.to_format(...)` replaces `boxes_in(...)`.
- **Breaking:** `estimate_boxes(images, boxes, row_groups, box_scores)` and `estimate_box_tensors(images, boxes,
  row_groups, box_scores)` take row groups in place of `offsets`, as does `CropPlacement` in place of `image_indices`.
  The tensor entry points take an `image_container.ImageBatch` in place of tensors and a channel order.
- A top-down result has one row per box also for boxes that are empty, inverted, not finite or outside their image: their
  keypoints are invalid with score 0. Before, such boxes gave arbitrary keypoints or an error.
- **Breaking:** the `poses` package is split into `coordinates` and `result` (`result.array`, `result.tensor`).
- **Breaking:** `SpatialCoordinateSpace.root_name` is `root`, a member of the layout's keypoint enum.
- **Breaking:** keypoints are chosen by the members of the layout's enum, no longer by their names as text.
- **Breaking:** `LayoutConversion.apply` takes poses of one or many images and keeps their spaces; its `space` argument is
  gone.
- **Breaking:** RTMW and DWPose are checkpoints of `backend: rtmpose`, whose implementation they always shared:
  `TopDownMethod.RTMW` and `DWPOSE` are gone, and the presets are `top_down/rtmpose/rtmw_*` and `dwpose_*`.
- **Breaking:** the alignment of the model input is `parameters.input_alignment` of `vitpose` and `rtmpose`, in place of
  `cropping.alignment`.
- **Breaking:** what only one backend uses carries its name: `RtmPoseKeypointDecoder` (`SimccKeypointDecoder`),
  `RtmPoseScoreRule` (`SimccScoreRule`), `VitPoseKeypointDecoder` (`HeatmapKeypointDecoder`),
  `VitPoseHeatmapRefinement` (`HeatmapRefinement`), `RtmoPoseEstimator` (`BottomUpPoseEstimator`), `MotionBertLifter`
  (`PoseLifter`) and `MotionBertNormalization` (`LiftingNormalization`).
- **Breaking:** `VitPoseHeatmapRefinement.DARK` (`dark`) is the refinement the ViTPose paper was evaluated with, named
  `DARK_LEGACY` (`dark_legacy`) before. Replace `dark_legacy` by `dark`; results do not change.
- **Breaking:** the `cropping` package is `input_sampling`, since whole images are cut with it too. `CropRegions` is
  `InputRegions`, `CropAlignment` is `InputAlignment`, `CropSampler` is `SamplingLibrary`, `TorchCropper` is
  `TorchSampler` and `OpenCvCropper` is `OpenCvSampler`, the latter two with `sample` in place of `crop`.
  `PixelNormalization` belongs to it.
- **Breaking:** the choice of the model implementation is called `backend` instead of `method`: the key `backend` of the
  settings and presets, `TopDownBackend`, `BottomUpBackend` and `LifterBackend`, `backend_parameters` of the settings, and
  the folders `models.<group>.backends`.
- **Breaking:** module files no longer repeat their folder or `pose`: `pose_config` is `config`, `keypoints.keypoint_layout`
  is `keypoints.layout` and `visualization.pose_visualizer` is `visualization.visualizer`. Class names stay; import them
  from the package or its sub-packages.
- **Breaking:** the `decoding` package is gone: `KeypointDecoder` and `CropKeypoints`, like `CropPlacement` and
  `CropSettings`, live in `models.top_down`, `KeypointDecoder` beside its backends and each decoder with its backend.
- **Breaking:** `TOP_DOWN_PRESETS`, `BOTTOM_UP_PRESETS` and `LIFTER_PRESETS` are `dictconfig_handler.PresetCatalog`s:
  `load("top_down/rtmpose/m_body7_256x192")` replaces `load(TopDownMethod.RTMPOSE, "m_body7_256x192")`, and `names()`
  lists every preset of the group by such a name.
- **Breaking:** `PoseStyle` is the `visualizer.style` section itself, in place of `PoseStyleConfig`: colors are written
  `{value: '#rrggbb'}`, `left_color`, `right_color` and `center_color` are `side_palette: {left, right, center}`,
  `part_scales` has the fixed parts `head`, `hands`, `feet` and `face`, `outline_opacity: 0` draws no outline,
  `is_box_color_fixed: true` applies `box_color`, and `readable_text_color` with one color twice replaces
  `label_text_color`. `image_reference_share` replaces `SizeReference` and `ReferenceLength`; `None` measures each person.
- **Breaking:** `BoxShape` is `image_drawing.BoxShape`, with the same values.
- Boxes are drawn by ImageDrawing: corner brackets are pixel-aligned, `box_corner_length` is measured on the drawn
  outline, and boxes cover each other in person order. Labels of all sizes are placed in one order of person scores.
- A derived keypoint always scores as its weakest source, the former default.
- Images are converted by ImageContainer; PIL images of a high bit depth are refused as before. **Breaking:** the tensor
  entry points take 8-bit images only.
- Requires ArrayUtility 0.1.0, Geometry 0.3.0, DictConfigHandler 0.3.0, ImageContainer 0.2.0 and InferenceEngine 0.2.0.

### Fixed

- On Apple MPS, images or boxes the caller overwrote right after the call could reach the model with the new values.

### Removed

- **Breaking:** the `images` and `tensors` packages, `ReadOnlyArray` and the package's own `PresetCatalog` and
  `PresetSettings`; use ImageContainer, InferenceEngine, ArrayUtility and DictConfigHandler.
- **Breaking:** the `BottomUpParameters` and `LifterParameters` base classes, which had one implementation each.
- **Breaking:** `HeatmapRefinement.DARK` in the sense of mmpose 1.x and `DARK_TRANSFORMERS`, `BlurBorder`,
  `GaussianBlur`, `TaylorRefinement` and `VitPoseParameters.is_shifting_flipped_heatmaps`; no preset used them.
- **Breaking:** `VitPoseExpert.AI_CHALLENGER`, `AP_10K` and `APT_36K`, whose keypoints have no layout here.
- **Breaking:** `TopDownMethod.trained_alignment`; the presets write the alignment.
- **Breaking:** `PoseBatch.flip_horizontal`, `CoordinateSpace.mirror` and `mirror_boxes`, and `PixelOrigin.mirror_sum`.
- **Breaking:** `is_visible` of poses and `PoseSelection`; use `is_valid`.
- **Breaking:** `PoseSequence.track`; select the rows with `np.flatnonzero(batch.track_ids == track_id)`.
- **Breaking:** `DerivedScorePolicy`, the `score_policy` argument of `LayoutConversion.apply`, and
  `DerivedKeypoint.weights`; sources are averaged with equal weights.
- **Breaking:** `ReferenceLength.FIXED_PIXELS`, `SizeReference.fixed_pixels`, `PoseStyle.uniform` and `PoseStyle.flat`.
  Use a `SizeRule` with `ratio=0` and equal bounds for fixed sizes, `PoseStyle(image_reference_share=0.5)` for `uniform`,
  and `PoseStyle(outline_opacity=0.0, confidence_opacity=ConfidenceOpacity(minimum_opacity=1.0))` for `flat`.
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
