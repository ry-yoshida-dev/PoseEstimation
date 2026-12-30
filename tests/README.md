# tests

## Overview

Unit tests; they need no network and no model weights. Tests marked `pretrained` download real weights and run only
with `pytest --run-pretrained`; tests on CUDA or MPS run only where the device exists.

## Components

| Component | Description |
| --------- | ----------- |
| [mmpose_reference.py](mmpose_reference.py) | Names, links and swap pairs copied from mmpose's dataset configs. |
| [test_layouts.py](test_layouts.py) | Every standard layout: sizes, names, edges, connectivity, flips, sides, body parts and agreement with mmpose and OpenPose. |
| [test_keypoint_layout.py](test_keypoint_layout.py) | `KeypointLayout` validation and lookups on toy layouts. |
| [test_naming.py](test_naming.py) | `Side`, `LateralNameParser`, `BodyPart` mirrors and `EdgeSidePolicy`. |
| [test_coordinates.py](test_coordinates.py) | Image and 3D spaces: point types, pixel origins, units, roots and boxes. |
| [test_batch.py](test_batch.py) | `PoseBatch`: images as views, slices, `select(rows)`, packing of single results and validation. |
| [test_conversion.py](test_conversion.py) | Every preset conversion, derived and missing keypoints, their scores and rule validation. |
| [test_package_import.py](test_package_import.py) | Importing the package loads no deep-learning, ONNX, OpenCV, drawing or config module; lazy names load on access. |
| [synthetic_scene.py](synthetic_scene.py) | `SyntheticScene`: standing persons, spread poses and gradients that scale exactly with the image. |
| [test_visualization_styles.py](test_visualization_styles.py) | Size rules, part scales, confidence opacity, labels, palettes and `PoseStyle` validation. |
| [test_skeleton.py](test_skeleton.py) | Part scales for whole-body and standalone layouts, and side, instance and body-part colors for every layout. |
| [test_visualizer.py](test_visualizer.py) | Resolution independence, hidden and faded keypoints, pixel mapping, boxes, label priorities, narrowed whole-body poses, image kinds and every layout. |
| [conftest.py](conftest.py) | The `--run-pretrained` option, which enables the tests marked `pretrained`. |
| [reference/](reference/README.md) | Verbatim mmpose, rtmlib and MotionBERT code the ports are compared with. |
| [motionbert_reference.py](motionbert_reference.py) | `MotionBertReference`: typed access to the vendored MotionBERT model, data functions and `infer_wild.py` loop. |
| [test_keypoint_decoders.py](test_keypoint_decoders.py) | RTMPose's SimCC decoder and ViTPose's heatmap decoder with DARK, against mmpose, rtmlib and OpenCV. |
| [test_input_sampling.py](test_input_sampling.py) | The regions and warps of ImageTools against mmpose and rtmlib, the channels of model inputs, and `CropPlacement`. |
| [test_body_parts.py](test_body_parts.py) | `body_parts`: restricted layouts, narrowed results of every estimator and the lifter, overrides, errors, and the README's table of parts. |
| [test_top_down_estimator.py](test_top_down_estimator.py) | Top-down entry points with stand-in models: geometry, one row per box also for invisible boxes, box formats, samplers, devices, flip, chunking, images loaded per mini-batch, models of another keypoint format, crops, and a tensor path that reads no device value. |
| [test_rtmw3d.py](test_rtmw3d.py) | RTMW3D: depths against mmpose and through the estimator, mirrored crops, body parts, invisible boxes, and checkpoints loaded strictly. |
| [test_reconstruction.py](test_reconstruction.py) | `SpatialPoseReconstructor`: exact recovery of projected bodies with and without a camera, known distances, unreliable keypoints and refused arguments. |
| [test_spatial_visualizer.py](test_spatial_visualizer.py) | `SpatialPoseVisualizer`: view angles, fit, every coordinate system, covering, side-by-side poses, the floor and labels. |
| [test_bottom_up_estimator.py](test_bottom_up_estimator.py) | RTMO entry points with stand-in models: letterbox geometry, clipped boxes, thresholds, boxes and poses on the same rows, chunking, masking chunks of different row counts, images loaded per mini-batch and devices. |
| [test_motionbert.py](test_motionbert.py) | DSTformer port vs MotionBERT's own module, and checkpoints loaded or refused by `LifterLoader`. |
| [test_lifter.py](test_lifter.py) | `MotionBertLifter` vs `infer_wild.py`: normalizations, flip, rootrel/Lite anchoring, clip batching, videos with their memory, unlocated persons and confidences above 1; `LifterSettings` and presets. |
| [test_presets_and_config.py](test_presets_and_config.py) | Every preset through `DictConfigHandler` with all parameters and the whole `execution` section written out, backend parameters (defaults, rejection, equality), ViTPose experts, RTMO thresholds, overrides, catalog licensing and origins, `PoseConfig` with its one `ModelDownloader`, and the visualizer configs. |
| [tiny_checkpoints.py](tiny_checkpoints.py) | Randomly initialized ViTPose, RTMW3D and MotionBERT checkpoints, small enough to load and export within a test. |
| [test_exports.py](test_exports.py) | Exports of ViTPose, each expert included, RTMW3D and MotionBERT on ONNX Runtime and an in-process Triton server against PyTorch, with other batch sizes and clip lengths; refused exports and settings, and the license of exports. |
| [test_weights_loading.py](test_weights_loading.py) | Weights through `ModelDownloader`: use checks before Triton and local loading, local weights with a `weights.license` from YAML or undeclared, no license for catalog weights, refused companions of catalog weights, refused runtimes, Hub repository lookup. |
| [test_cli.py](test_cli.py) | `pose-estimate` with stand-in estimators: missing and unusable box files, outputs, drawings, unreadable files, configs, Hub options reaching the downloader and argument errors. |
| [test_pretrained.py](test_pretrained.py) | Opt-in (`--run-pretrained`) load-and-run checks of real ViTPose, RTMPose, RTMW3D, RTMO and MotionBERT weights. |
| [test_result.py](test_result.py) | `PoseResult` and the shared `Poses`: validation, defaults, boxes, selections, bounds and Geometry points. |
| [test_tensors.py](test_tensors.py) | `PoseTensors` on every available device: rows, `select(rows)`, conversion to `PoseBatch` and validation. |
