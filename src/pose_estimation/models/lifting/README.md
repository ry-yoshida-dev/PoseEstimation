# lifting

## Overview

Turns tracked 2D Human3.6M poses into 3D with MotionBERT, a DSTformer port run with PyTorch, or exported once and run with ONNX Runtime or Triton. Lifting needs all 17 keypoints; `body_parts` in the settings narrows its 3D output only.

Tracks are normalized as MotionBERT's `infer_wild.py` does (a bounding square of the whole track, or the image), cut into clips of up to 243 frames, batched, optionally averaged with their mirror images, and returned root-relative, or with the root depth of each clip's first frame set to 0 for the Lite checkpoint. `lift` takes a `PoseBatch` whose images are the frames of a video; `lift_tensors` takes (P, T, 17, 2) tensors.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](settings.py) | `LifterSettings`: Everything needed to load and run the 3D pose lifter MotionBERT: the `lifter` section of a configuration. |
| [parameters.py](parameters.py) | `MotionBertParameters`: Parameters of MotionBERT: the `parameters` section of `LifterSettings`. |
| [architecture.py](architecture.py) | `MotionBertArchitecture`: Size of the MotionBERT network a checkpoint holds, the `architecture` section of its parameters. |
| [normalization.py](normalization.py) | `MotionBertNormalization`: How 2D keypoints are scaled before MotionBERT lifts them: by the person's bounding square or by the image. |
| [loader.py](loader.py) | `LifterLoader`: Loads the MotionBERT lifter of its settings: a checkpoint run by PyTorch, or its export by ONNX Runtime or Triton. |
| [lifter.py](lifter.py) | `MotionBertLifter`: Lifts 2D Human3.6M-17 motion of tracked persons to 3D with MotionBERT, as its `infer_wild.py` does. |
| [network/](network/README.md) | The MotionBERT network. |
| [export/](export/README.md) | Export of checkpoints for ONNX Runtime and Triton. |
