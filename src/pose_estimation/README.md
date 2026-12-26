# pose_estimation

## Overview

The package root re-exports the public API of the sub-packages below. Visualization and estimation names are imported on first access, so importing the package needs NumPy only; drawing needs the `visualization` extra, the estimators the `estimation` extra (and `onnx` for the ONNX graphs).

## Components

| Component | Description |
| --------- | ----------- |
| [keypoints/](keypoints/README.md) | Keypoint layouts: order, names, sides, skeleton edges, body parts and OKS sigmas. |
| [poses/](poses/README.md) | Validated pose containers and the coordinate spaces they are expressed in. |
| [conversion/](conversion/README.md) | Data-defined conversion of poses between layouts, with ready-made conversions. |
| [metrics/](metrics/README.md) | Object Keypoint Similarity. |
| [visualization/](visualization/README.md) | Resolution-independent pose drawing; needs the `visualization` extra. |
| [models/](models/README.md) | Top-down (ViTPose, RTMPose, RTMW, DWPose), bottom-up (RTMO) and lifting (MotionBERT) models, their methods, parameters and settings. |
| [runtime/](runtime/README.md) | Runtime checks, weights resolution and graph loading shared by the models. |
| [cropping/](cropping/README.md) | Affine person crops and letterboxes, batched on the host or the device. |
| [decoding/](decoding/README.md) | SimCC and heatmap decoding with the DARK refinements. |
| [images/](images/README.md) | Image inputs, device upload and pixel normalization. |
| [tensors/](tensors/README.md) | `PoseTensors`, device-resident results of the tensor entry points, and host-to-device upload helpers. |
| [weights/](weights/README.md) | Catalog of the packaged checkpoints and their resolution to local files. |
| [licensing/](licensing/README.md) | Terms of the training datasets of the packaged weights. |
| [config/](config/README.md) | YAML presets of every catalog checkpoint, in folders mirroring `models/`. |
| [cli/](cli/README.md) | The `pose-estimate` command. |
| [pose_config.py](pose_config.py) | `PoseConfig`: estimators, Hub access, use policy and visualizer from one configuration. |
| [preset_catalog.py](preset_catalog.py) | `PresetCatalog`: reads presets into one settings type. |
| [presets.py](presets.py) | `TOP_DOWN_PRESETS`, `BOTTOM_UP_PRESETS` and `LIFTER_PRESETS`. |
| [preset_settings.py](preset_settings.py) | `PresetSettings`: what the settings of a preset provide. |
| [read_only_array.py](read_only_array.py) | Read-only views of the arrays immutable value types store. |
