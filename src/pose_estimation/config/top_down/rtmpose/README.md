# rtmpose

## Overview

RTMPose ONNX models (ONNX Runtime), SimCC with split ratio 2: Body7 COCO-17, Body7 Halpe-26 and Hand5 hand-21, and the whole-body (COCO-WholeBody 133) checkpoints of RTMW (`rtmw_*`), trained on Cocktail14, and DWPose (`dwpose_*`), distilled on UBody and COCO-WholeBody. Each file holds a `top_down` section with `backend: rtmpose`.

## Components

| Component | Weights |
| --------- | ------- |
| [dwpose_l_ucoco_256x192.yaml](dwpose_l_ucoco_256x192.yaml) | `dwpose-l-ucoco-256x192` |
| [dwpose_l_ucoco_384x288.yaml](dwpose_l_ucoco_384x288.yaml) | `dwpose-l-ucoco-384x288` |
| [dwpose_m_ucoco_256x192.yaml](dwpose_m_ucoco_256x192.yaml) | `dwpose-m-ucoco-256x192` |
| [dwpose_s_ucoco_256x192.yaml](dwpose_s_ucoco_256x192.yaml) | `dwpose-s-ucoco-256x192` |
| [dwpose_t_ucoco_256x192.yaml](dwpose_t_ucoco_256x192.yaml) | `dwpose-t-ucoco-256x192` |
| [l_body7_256x192.yaml](l_body7_256x192.yaml) | `rtmpose-l-body7-256x192` |
| [l_body7_384x288.yaml](l_body7_384x288.yaml) | `rtmpose-l-body7-384x288` |
| [l_body7_halpe26_256x192.yaml](l_body7_halpe26_256x192.yaml) | `rtmpose-l-body7-halpe26-256x192` |
| [l_body7_halpe26_384x288.yaml](l_body7_halpe26_384x288.yaml) | `rtmpose-l-body7-halpe26-384x288` |
| [m_body7_256x192.yaml](m_body7_256x192.yaml) | `rtmpose-m-body7-256x192` |
| [m_body7_384x288.yaml](m_body7_384x288.yaml) | `rtmpose-m-body7-384x288` |
| [m_body7_halpe26_256x192.yaml](m_body7_halpe26_256x192.yaml) | `rtmpose-m-body7-halpe26-256x192` |
| [m_body7_halpe26_384x288.yaml](m_body7_halpe26_384x288.yaml) | `rtmpose-m-body7-halpe26-384x288` |
| [m_hand5_256x256.yaml](m_hand5_256x256.yaml) | `rtmpose-m-hand5-256x256` |
| [rtmw_m_s_cocktail14_256x192.yaml](rtmw_m_s_cocktail14_256x192.yaml) | `rtmw-m-s-cocktail14-256x192` |
| [rtmw_x_l_cocktail14_256x192.yaml](rtmw_x_l_cocktail14_256x192.yaml) | `rtmw-x-l-cocktail14-256x192` |
| [rtmw_x_l_cocktail14_384x288.yaml](rtmw_x_l_cocktail14_384x288.yaml) | `rtmw-x-l-cocktail14-384x288` |
| [s_body7_256x192.yaml](s_body7_256x192.yaml) | `rtmpose-s-body7-256x192` |
| [s_body7_halpe26_256x192.yaml](s_body7_halpe26_256x192.yaml) | `rtmpose-s-body7-halpe26-256x192` |
| [t_body7_256x192.yaml](t_body7_256x192.yaml) | `rtmpose-t-body7-256x192` |
| [t_body7_halpe26_256x192.yaml](t_body7_halpe26_256x192.yaml) | `rtmpose-t-body7-halpe26-256x192` |
| [x_body7_384x288.yaml](x_body7_384x288.yaml) | `rtmpose-x-body7-384x288` |
| [x_body7_halpe26_384x288.yaml](x_body7_halpe26_384x288.yaml) | `rtmpose-x-body7-halpe26-384x288` |
