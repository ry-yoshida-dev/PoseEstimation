# lifting

## Overview

Lifting of 2D Human3.6M tracks to 3D. `LifterSettings` names the `LifterMethod` and its parameters. Tracks are normalized as MotionBERT's `infer_wild.py` does (a bounding square of the whole track, or the image), cut into clips of up to 243 frames, batched, optionally averaged with their mirror images, and returned root-relative, or with the root depth of each clip's first frame set to 0 for the Lite checkpoint. `lift` takes a `PoseSequence`; `lift_tensors` takes (P, T, 17, 2) tensors. Lifting needs all 17 keypoints; `body_parts` in the settings narrows its 3D output only.

## Components

| Component | Description |
| --------- | ----------- |
| [lifter.py](lifter.py) | `PoseLifter`: Lifts 2D Human3.6M-17 motion of tracked persons to 3D with MotionBERT, as its `infer_wild.py` does. |
| [settings.py](settings.py) | `LifterSettings`: Everything needed to load and run a 3D pose lifter: the `lifter` section of a configuration. |
| [method.py](method.py) | `LifterMethod`: Model family of a 3D pose lifter. |
| [parameter.py](parameter.py) | `LifterParameters`: Base class of the parameters of one lifting method: what only that method needs to load and run its model. |
| [lifting_normalization.py](lifting_normalization.py) | `LiftingNormalization`: How 2D keypoints are scaled before MotionBERT lifts them: by the person's bounding square or by the image. |
| [methods/](methods/README.md) | What only one lifting method uses. |
