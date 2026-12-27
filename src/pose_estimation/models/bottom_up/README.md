# bottom_up

## Overview

Finds every person of whole images together with their keypoints. `BottomUpSettings` names the `BottomUpBackend` and its parameters; RTMO is the only backend, so its estimator lives with it in [backends/rtmo/](backends/rtmo/README.md). `body_parts` in the settings narrows the results to body parts named as in `BodyPart`.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](settings.py) | `BottomUpSettings`: Everything needed to load and run a one-stage estimator: the `bottom_up` section of a configuration. |
| [backends/](backends/README.md) | The choice of backend, and what only one bottom-up backend uses, the estimator included. |
