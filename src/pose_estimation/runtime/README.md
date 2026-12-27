# runtime

## Overview

What every model of [models/](../models/README.md) shares: the base of the loaded estimators and lifter (graph, layout, device and use assessment), the runtime checks and graph loading of their settings, and what every export records.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](loader.py) | `ModelRuntime`: Checks the runtime and loads the weights of a pose model, for the settings of all three kinds of models. |
| [manifest.py](manifest.py) | `PoseExportManifest`: What every export of a pose model records, the base of the manifest of each backend that can be exported. |
| [model.py](model.py) | `PoseModel`: What the estimators and the lifter have in common: graph, device, keypoint layout and use assessment. |
