# Solv3R + MoGe-2 ViT-S — Browser WebGPU

Client-side 4-view metric 3D reconstruction powered by **Solv3R + MoGe-2 ViT-S** running directly in WebGPU browsers with dual interchangeable runtimes:

- **Live Hosted App:** [https://1kaiser.github.io/solv3r-webgpu/](https://1kaiser.github.io/solv3r-webgpu/) ([Portfolio Index](https://1kaiser.github.io/))
- **Hugging Face Model Hub:** [https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu](https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu)
- **Agent Skill (`agentskills.io`):** [`web/skills/solv3r-moge2-webgpu/SKILL.md`](./web/skills/solv3r-moge2-webgpu/SKILL.md)

## Architecture

1. **Compact All-LiteRT WebGPU (`backend=litert`, default hosted mode):** Phased GPU-resident Solv3R (`89.80 MB` encoder, `15.54 MB` loop step ×16 calls, `18.18 MB` decoder) paired with MoGe-2 ViT-S INT8 (`40.70 MB`) inside a dedicated ES-module Web Worker (`@litertjs/core@2.6.0`, **`164.22 MB` total** cached via Browser Cache API).
2. **ONNX WebGPU FP16 (`backend=onnx`):** Runs Solv3R (`236.84 MB` + tokens) and MoGe-2 ViT-S (`72.04 MB`, `308.88 MB` total) via `onnxruntime-web@1.21.0`.
3. **Exact `4:3` Center-Cropping, Close-Range Alignment & UV-Textured `.glb` Export (`v2.1.0`):** Center-crops mixed portrait/landscape uploads to `4:3` prior to resizing, retains near-field geometry down to `MIN_DEPTH_M = 0.03` m, aligns multi-view scale via 6-iteration Huber IRLS `Sim(3)` + `18×24` smooth grid warping (`sceneSpan >= 0.15` m, `ovRad >= 0.035` m), triangulates aligned per-view depth grids with 6-edge discontinuity pruning into UV-textured meshes in Three.js (`Textured Mesh` / `Point Cloud` toggle), and exports both binary glTF 2.0 `.glb` meshes and `.ply` point clouds.

## Local Development

```bash
npm install
npm run serve   # Starts pure Node.js HTTP Range (206) server at http://127.0.0.1:8899
```

Verification checks:

```bash
node scripts/test_webapp_and_skill.mjs
# On a hardware WebGPU GPU host (Colab L4/T4 or workstation GPU):
node scripts/verify_webgpu_browser.mjs --backend=both --source=hf
```

## Upstream Licenses & Attribution

- **MoGe-2 (`Ruicheng/moge-2-vits-normal`):** MIT License.
- **Solv3R (`ubc-vision/solv3r`):** Apache-2.0 source code; pretrained weights restricted to non-commercial research and evaluation purposes.

See [`LICENSE_NOTICES.md`](./LICENSE_NOTICES.md) for complete component notices and shared Hugging Face model hub disclosures.
