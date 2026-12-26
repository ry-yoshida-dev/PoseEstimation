# lifting

## Overview

Lifting of 2D Human3.6M tracks to 3D. `LifterSettings` names the `LifterMethod` and its parameters. Tracks are normalized as MotionBERT's `infer_wild.py` does (a bounding square of the whole track, or the image), cut into clips of up to 243 frames, batched, optionally averaged with their mirror images, and returned root-relative, or with the root depth of each clip's first frame set to 0 for the Lite checkpoint. `lift` takes a `PoseSequence`; `lift_tensors` takes (P, T, 17, 2) tensors.

## Components

| Component | Description |
| --------- | ----------- |
| [lifter.py](lifter.py) | `PoseLifter`: normalization, clip batching, flip test and the 3D output space. |
| [settings.py](settings.py) | `LifterSettings`: the `lifter` section of a configuration, built into a lifter. |
| [method.py](method.py) | `LifterMethod`: MotionBERT, with its parameter type. |
| [parameter.py](parameter.py) | `LifterParameters`: what each method's parameters provide: runtimes, graph loading and lifter. |
| [lifting_normalization.py](lifting_normalization.py) | `LiftingNormalization`: bounding square or image. |
| [methods/](methods/README.md) | The parameters of each method and what only that method uses. |
