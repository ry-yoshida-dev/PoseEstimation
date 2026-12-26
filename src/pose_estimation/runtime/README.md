# runtime

## Overview

What every model of [models/](../models/README.md) shares: the base of the loaded estimators and lifter (graph, layout, device and use assessment), and the runtime checks and graph loading of their settings.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_model.py](pose_model.py) | `PoseModel`: graph, keypoint layout, device and use assessment of a loaded model. |
| [model_runtime.py](model_runtime.py) | `ModelRuntime`: supported runtimes, and the Triton or local loading of a graph with its use check. |
