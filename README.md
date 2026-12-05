# Solv3R + MoGe-2 / MoGe-3 & Apple Depth Pro 2 S — Browser WebGPU

Client-side 4-view metric 3D reconstruction running directly in WebGPU browsers with dual interchangeable runtimes:

- **Live Hosted App:** [https://1kaiser.github.io/solv3r-webgpu/](https://1kaiser.github.io/solv3r-webgpu/) ([Portfolio Index](https://1kaiser.github.io/))
- **Hugging Face Model Hub:** [https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu](https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu)
- **Agent Skill (`agentskills.io`):** [`web/skills/solv3r-moge-dp2-webgpu/SKILL.md`](./web/skills/solv3r-moge-dp2-webgpu/SKILL.md)

## Architecture

1. **Compact All-LiteRT WebGPU (`backend=litert`, default hosted mode):** Phased GPU-resident Solv3R (`89.80 MB` encoder, `15.54 MB` loop step ×16 calls, `18.18 MB` decoder) paired with MoGe-2 ViT-S INT8 (`40.70 MB`) inside dedicated ES-module Web Workers (`@litertjs/core@2.6.0`, **`164.22 MB` total** cached via Browser Cache API).
2. **ONNX WebGPU FP16 (`backend=onnx`):** Runs Solv3R (`227 MB`), MoGe-2 ViT-S (`72.04 MB`), and Apple Depth Pro 2 S FOV + inverse depth (`96.72 MB`) via `onnxruntime-web@1.21.0`.
3. **MoGe-3 Sharded Hybrid (`mode=moge3|all`):** Executes 4 Stage-1 INT8 shards + a `20.22 MB` distilled Stage-2 FP16 boundary refiner in a dedicated crash-resilient Web Worker (with automatic streaming respawn on memory-constrained devices).
4. **Stage A → B → C Cross-View Alignment & Ground-Truth Audit:** Recovers focal lengths and depth shifts in JavaScript, aligns multi-view scale via Huber IRLS Sim(3) and `18×24` smooth grid warping, renders in Three.js with optional 4-view COLMAP SfM overlay, and exports binary `.ply` point clouds.

## Local Development

```bash
npm install
npm run serve   # Starts pure Node.js HTTP Range (206) server at http://127.0.0.1:8899
```

Verification checks:

```bash
node scripts/test_webapp_and_skill.mjs
# On a hardware WebGPU GPU host (Colab L4/T4 or workstation GPU):
node scripts/verify_webgpu_browser.mjs --backend=both --mode=moge2 --source=hf
```

## Upstream Licenses & Attribution

This project bundles code and links to derived model weights under mixed open-source and **Non-Commercial Research-Use-Only** terms:

- **MoGe-2 & MoGe-3:** MIT License.
- **Solv3R (`ubc-vision/solv3r`):** Apache-2.0 source code; pretrained weights restricted to non-commercial research/evaluation.
- **Apple Depth Pro 2 S (`apple/ml-depth-pro-2`):** *Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.*

See [`LICENSE_NOTICES.md`](./LICENSE_NOTICES.md), [`LICENSE_APPLE_ML_RESEARCH.txt`](./LICENSE_APPLE_ML_RESEARCH.txt), and [`LICENSE_APPLE_CODE.txt`](./LICENSE_APPLE_CODE.txt) for complete terms.
