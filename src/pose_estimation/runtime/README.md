# runtime

## Overview

What every model of [models/](../models/README.md) shares: the base of the loaded estimators and lifter (graph, layout, device and use assessment), and the runtime checks and graph loading of their settings.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_model.py](pose_model.py) | `PoseModel`: What the estimators and the lifter have in common: graph, device, keypoint layout and use assessment. |
| [model_runtime.py](model_runtime.py) | `ModelRuntime`: Checks the runtime and loads the weights of a pose model, for the settings of all three kinds of models. |
