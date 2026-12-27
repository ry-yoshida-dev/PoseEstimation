# lifting

## Overview

Turns tracked 2D poses into 3D. `LifterSettings` names the `LifterBackend` and its parameters; MotionBERT is the only backend, so its lifter lives with it in [backends/motionbert/](backends/motionbert/README.md). Lifting needs all 17 keypoints; `body_parts` in the settings narrows its 3D output only.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](settings.py) | `LifterSettings`: Everything needed to load and run a 3D pose lifter: the `lifter` section of a configuration. |
| [backends/](backends/README.md) | The choice of backend, and what only one lifting backend uses, the lifter included. |
