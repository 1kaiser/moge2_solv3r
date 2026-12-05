# License & Attribution Notices

This web application runs **Solv3R + MoGe-2 ViT-S** purely client-side on WebGPU. Note that the shared Hugging Face model repository (`1kaiser/solv3r-moge-depthpro2-webgpu`) also stores archived experimental weights (`litert/moge3_480x640/*`, `onnx/depthpro2s_*`) under their respective upstream licenses.

## Active Web App Components (Solv3R + MoGe-2)

| Component | Files | Upstream License | Derivative / Export Modifications |
| :--- | :--- | :--- | :--- |
| **Solv3R** (`ubc-vision/solv3r`) | `onnx/solv3r_{encoder,step,decoder}_fp16.onnx`, `litert/solv3r_378x504/solv3r_{encoder,step,decoder}_378x504_int8.tflite`, `onnx/solv3r_tokens.json` | Source code: **Apache-2.0**<br>Pretrained weights: **Non-Commercial Research / NVIDIA License** | Split into fixed-resolution `378x504` encoder, looped step, and decoder graphs for both ONNX FP16 and Weight-Only INT8 `.tflite`; removed WebGPU-incompatible ops and moved pinhole unprojection to JS. |
| **MoGe-2 ViT-S** (`Ruicheng/moge-2-vits-normal`) | `onnx/moge2_vits_fp16.onnx`, `litert/moge2_480x640/moge2_vits_480x640_int8.tflite` | **MIT License** | Exported at `420x560 -> 480x640` into WebGPU-compatible FP16 ONNX and pure `<=4D` Weight-Only INT8 `.tflite`. |

## Shared Hugging Face Hub Archived Models (Not Used by This Web App)

- **MoGe-3** (`Ruicheng/moge-3-vitl` derived): **MIT License** (archived under `litert/moge3_480x640/` on HF).
- **Apple Depth Pro 2 S** (`apple/ml-depth-pro-2` derived): Restricted to non-commercial Research Purposes under the **Apple Machine Learning Research Model License Agreement** (`LICENSE_APPLE_ML_RESEARCH.txt` & `LICENSE_APPLE_CODE.txt`, archived under `onnx/depthpro2s_*` on HF; not loaded or referenced by the web app).
