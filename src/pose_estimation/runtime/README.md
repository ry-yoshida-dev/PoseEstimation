# runtime

## Overview

What every model of [models/](../models/README.md) shares: the base of the loaded estimators and lifter (graph, layout, device and use assessment), the runtime checks and graph loading of their settings, and the equality of settings that hold a method's parameters as a config mapping.

## Components

| Component | Description |
| --------- | ----------- |
| [pose_model.py](pose_model.py) | `PoseModel`: graph, keypoint layout, device and use assessment of a loaded model. |
| [model_runtime.py](model_runtime.py) | `ModelRuntime`: supported runtimes, and the Triton or local loading of a graph with its use check. |
| [loaded_graph.py](loaded_graph.py) | `LoadedGraph`: an opened graph and the use assessment of its weights. |
| [method_settings_key.py](method_settings_key.py) | `MethodSettingsKey`: settings compared by their built parameters and every other field. |
