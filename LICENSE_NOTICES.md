# License & Attribution Notices

This repository bundles WebGPU-ready derived weights and runtime metadata from four upstream research projects under a mixed open-source and non-commercial research license set.

## Summary by Component

| Component | Files | Upstream License | Derivative / Export Modifications |
| :--- | :--- | :--- | :--- |
| **Solv3R** (`ubc-vision/solv3r`) | `onnx/solv3r_{encoder,step,decoder}_fp16.onnx`, `litert/solv3r_378x504/solv3r_{encoder,step,decoder}_378x504_int8.tflite`, `onnx/solv3r_tokens.json` | Source code: **Apache-2.0**<br>Pretrained weights: **Non-Commercial Research / NVIDIA License** | Split into fixed-resolution `378x504` encoder, looped step, and decoder graphs for both ONNX FP16 and Weight-Only INT8 `.tflite`; removed WebGPU-incompatible ops and moved pinhole unprojection to JS. |
| **MoGe-2 ViT-S** (`Ruicheng/moge-2-vits-normal`) | `onnx/moge2_vits_fp16.onnx`, `litert/moge2_480x640/moge2_vits_480x640_int8.tflite` | **MIT License** | Exported at `420x560 -> 480x640` into WebGPU-compatible FP16 ONNX and pure <=4D Weight-Only INT8 `.tflite`. |
| **MoGe-3** (`Ruicheng/moge-3-vitl` derived) | `litert/moge3_480x640/moge3_stage1_480x640_s*_int8.tflite`, `moge3_stage2_distilled_480x640_fp16.tflite` | **MIT License** | Refactored ViT-L/14 + ConvStack into 4 pure-2D/4D Weight-Only INT8 `.tflite` shards (`<= 109 MB`/shard) plus a `bf16`-distilled 2D U-Net refiner (`MoGe3DistilledRefinerV2`, FP16 `20.22 MB`). |
| **Apple Depth Pro 2 S** (`apple/ml-depth-pro-2`) | `onnx/depthpro2s_fov_fp16.onnx`, `onnx/depthpro2s_depth_fp16.onnx` | **Apple Machine Learning Research Model License Agreement** (see [LICENSE_APPLE_ML_RESEARCH.txt](./LICENSE_APPLE_ML_RESEARCH.txt) & [LICENSE_APPLE_CODE.txt](./LICENSE_APPLE_CODE.txt)) | Exported at `288x384` into split FOV and 4-view inverse-depth ONNX FP16 Model Derivatives restricted strictly to non-commercial Research Purposes. |

## Required Apple Attribution Notice

> Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

Any redistribution or derived artifact using `depthpro2s_fov_fp16.onnx` or `depthpro2s_depth_fp16.onnx` must remain strictly within non-commercial Research Purposes, include the full text of [LICENSE_APPLE_ML_RESEARCH.txt](./LICENSE_APPLE_ML_RESEARCH.txt), and retain explicit disclosure of all Model Derivatives modifications.
