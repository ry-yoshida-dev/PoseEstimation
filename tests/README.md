# tests

## Overview

Unit tests; they need no network and no model weights. Tests marked `pretrained` download real weights and run only
with `pytest --run-pretrained`; tests on CUDA or MPS run only where the device exists.

## Components

| Component | Description |
| --------- | ----------- |
| [mmpose_reference.py](mmpose_reference.py) | Names, links, swap pairs and sigmas copied from mmpose's dataset configs. |
| [test_layouts.py](test_layouts.py) | Every standard layout: sizes, names, edges, connectivity, flips, sides, body parts and agreement with mmpose and OpenPose. |
| [test_keypoint_layout.py](test_keypoint_layout.py) | `KeypointLayout` validation and lookups on toy layouts. |
| [test_naming.py](test_naming.py) | `Side`, `LateralName`, `BodyPart` mirrors and `EdgeSidePolicy`. |
| [test_coordinate_spaces.py](test_coordinate_spaces.py) | Image and 3D spaces: mirroring, pixel origins, units, roots and boxes. |
| [test_pose_batch.py](test_pose_batch.py) | `PoseBatch` validation, defaults, selection, subsets, flips, bounds and Geometry conversion. |
| [test_pose_sequence.py](test_pose_sequence.py) | `PoseSequence` validation and per-track gathering. |
| [test_conversion.py](test_conversion.py) | Every preset conversion, derived and missing keypoints, score policies and rule validation. |
| [test_object_keypoint_similarity.py](test_object_keypoint_similarity.py) | OKS against a port of pycocotools. |
| [test_package_import.py](test_package_import.py) | Importing the package loads no deep-learning, ONNX, OpenCV, drawing or config module; lazy names load on access. |
| [synthetic_scene.py](synthetic_scene.py) | `SyntheticScene`: standing persons, spread poses and gradients that scale exactly with the image. |
| [test_visualization_styles.py](test_visualization_styles.py) | Size rules, references, confidence opacity, labels, palettes and `PoseStyle` validation and presets. |
| [test_skeleton.py](test_skeleton.py) | Part scales for whole-body and standalone layouts, and side, instance and body-part colors for every layout. |
| [test_pose_visualizer.py](test_pose_visualizer.py) | Resolution independence, hidden and faded keypoints, pixel mapping, boxes, labels and their size-group order, image kinds and every layout. |
| [conftest.py](conftest.py) | The `--run-pretrained` option, which enables the tests marked `pretrained`. |
| [reference/](reference/README.md) | Verbatim mmpose, rtmlib, transformers and MotionBERT code the ports are compared with. |
| [motionbert_reference.py](motionbert_reference.py) | `MotionBertReference`: typed access to the vendored MotionBERT model, data functions and `infer_wild.py` loop. |
| [test_decoding.py](test_decoding.py) | SimCC and heatmap decoders, flips and every DARK variant against their references. |
| [test_gaussian_blur.py](test_gaussian_blur.py) | `GaussianBlur` against `cv2.GaussianBlur` and `scipy.ndimage.gaussian_filter`. |
| [test_cropping.py](test_cropping.py) | Crop regions and warps against mmpose and rtmlib, `TorchCropper` against OpenCV, and `CropPlacement`. |
| [test_top_down_estimator.py](test_top_down_estimator.py) | Top-down entry points with stand-in graphs: geometry, box formats, samplers, devices, flip, chunking, crops and placed box edges. |
| [test_bottom_up_estimator.py](test_bottom_up_estimator.py) | RTMO entry points with stand-in graphs: letterbox geometry, thresholds, chunking, masking chunks of different row counts and devices. |
| [test_packed_poses.py](test_packed_poses.py) | `PackedPoseBatch` and `PoseTensors`: views, offsets, conversion and validation. |
| [test_motionbert.py](test_motionbert.py) | DSTformer port vs MotionBERT's own module, and `MotionBertCheckpoint` loading. |
| [test_pose_lifter.py](test_pose_lifter.py) | `PoseLifter` vs `infer_wild.py`: normalizations, flip, rootrel/Lite anchoring, clip batching, sequences; `LifterSettings` and presets. |
| [test_presets_and_config.py](test_presets_and_config.py) | Every preset through `DictConfigHandler` with all parameters and the default `onnx_runtime` written out, method parameters (defaults, rejection, equality), ViTPose experts, RTMO thresholds, trained alignments, overrides, catalog licensing and origins, `PoseConfig` with its one `ModelDownloader`, and the visualizer configs. |
| [test_tensors.py](test_tensors.py) | `HostUpload`, `DeviceConstant` and `CoordinateDtype` on every available device. |
| [test_weights_loading.py](test_weights_loading.py) | Weights through `ModelDownloader`: use checks before Triton and local loading, local weights with a `weights_license` from YAML or undeclared, no license for catalog weights, refused companions of catalog weights, Hub repository lookup. |
| [test_cli.py](test_cli.py) | `pose-estimate` with stand-in estimators: boxes files, outputs, drawings, configs, Hub options reaching the downloader and argument errors. |
| [test_pretrained.py](test_pretrained.py) | Opt-in (`--run-pretrained`) load-and-run checks of real ViTPose, RTMPose, RTMO and MotionBERT weights. |
