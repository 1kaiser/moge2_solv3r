---
name: solv3r-moge2-webgpu
description: >-
  Run client-side 4-view metric 3D reconstruction (Solv3R + MoGe-2 ViT-S) in a WebGPU browser
  tab using dual interchangeable runtimes: Compact All-LiteRT INT8 WebGPU (164.22 MB total, default
  on hosted GitHub Pages) OR ONNX WebGPU FP16 (308.88 MB), with exact 4:3 center-cropping,
  close-range adaptive Stage A->B->C alignment, Hugging Face Cache API loading, and SOLV3R_AGENT_API.
license: >-
  See LICENSE_NOTICES.md (MoGe-2 weights and code are MIT; Solv3R code is Apache-2.0 with
  Non-Commercial Research pretrained weights).
compatibility: >-
  Requires Chromium 113+ with WebGPU over HTTPS (including GitHub Pages) or http://localhost,
  optional COOP same-origin / COEP credentialless headers (single-threaded WASM + WebGPU runs without COOP/COEP),
  and at least 2 GB free RAM/VRAM.
metadata:
  standard: "agentskills.io"
  version: "2.1.0"
  author: "1kaiser"
  hf-repo: "1kaiser/solv3r-moge-depthpro2-webgpu"
  runtimes: "@litertjs/core@2.6.0, onnxruntime-web@1.21.0"
  models: "solv3r-litert-int8, moge2-litert-int8, solv3r-onnx-fp16, moge2-onnx-fp16"
---

# Solv3R + MoGe-2 ViT-S (Browser WebGPU)

Automates 4-view client-side metric 3D reconstruction in a single WebGPU browser page powered strictly by **Solv3R + MoGe-2 ViT-S** with **dual runtime backends** (`backend=litert` OR `backend=onnx`). On hosted origins, **`backend=litert`** is selected by default (`164.22 MB` total fetched from Hugging Face Hub and cached via Browser Cache API `solv3r-moge-dp2-models-v1`).

## 1. Live Web Demo, Hugging Face Model Repository & Endpoints

- **Live Hosted App (GitHub Pages):** `https://1kaiser.github.io/solv3r-webgpu/`
- **Model Repo:** `https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu`
- **Canonical Manifest:** `https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/manifest.json`
- **Downloadable Skill File:** `/skills/solv3r-moge2-webgpu/SKILL.md` (or `/SKILL.md?download=1` on local server)

### Compact All-LiteRT WebGPU Stack (`backend=litert`, 164.22 MB Default)

| Pipeline Component | Runtime | HF Repo Path | Size | Role |
| :--- | :--- | :--- | :---: | :--- |
| Solv3R Encoder | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_encoder_378x504_int8.tflite` | ~89.80 MB | Phased 4-view ViT-B/14 tokens (`378x504`) |
| Solv3R Loop Step | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_step_378x504_int8.tflite` | ~15.54 MB | GPU-resident 16-call solver (`z`, `x0` `[4,977,768]`) |
| Solv3R Decoder | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_decoder_378x504_int8.tflite` | ~18.18 MB | Packed `[depth, conf]` + 9-DoF `pose_enc` |
| MoGe-2 ViT-S | `@litertjs/core@2.6.0` Worker INT8 | `litert/moge2_480x640/moge2_vits_480x640_int8.tflite` | ~40.70 MB | Monocular coords, normals, metric scale |

### ONNX WebGPU FP16 Stack (`backend=onnx`, 308.88 MB)

| Pipeline Component | Runtime | HF Repo Path | Size | Role |
| :--- | :--- | :--- | :---: | :--- |
| Solv3R Encoder | `onnxruntime-web` FP16 | `onnx/solv3r_encoder_fp16.onnx` | ~172.67 MB | 4-view patch tokens (`378x504`) |
| Solv3R Loop Step | `onnxruntime-web` FP16 | `onnx/solv3r_step_fp16.onnx` | ~29.86 MB | 16 iterative pose/geometry calls |
| Solv3R Decoder | `onnxruntime-web` FP16 | `onnx/solv3r_decoder_fp16.onnx` | ~34.31 MB | Pinhole poses + base depth |
| MoGe-2 ViT-S | `onnxruntime-web` FP16 | `onnx/moge2_vits_fp16.onnx` | ~72.04 MB | Monocular coords, normals, metric scale |

## 2. Geometry Preprocessing & Close-Range Adaptive Alignment

- **Exact `4:3` Center-Cropping:** Uploaded images with non-4:3 aspect ratios (e.g., portrait `3:4` mobile captures) are automatically center-cropped to `4:3` (`sw/sh === w/h` within `1e-3`) before scaling to `378x504` / `420x560` / `480x640`, preserving square-pixel pinhole geometry.
- **Close-Range Stage A -> B -> C Alignment:** Unprojection retains near-field surfaces down to `MIN_DEPTH_M = 0.03` m, while Stage B Huber IRLS `Sim(3)` and Stage C `18x24` control-grid warping scale overlap neighborhoods cleanly down to `sceneSpan >= 0.15` m (`ovRad >= 0.035` m), supporting both close-range tabletop scenes and multi-meter architectural captures.
- **UV-Textured Structured-Grid Triangulation & GLB Export (`v2.1.0`):** After Stage A -> B -> C alignment, each view's warped `480x640` metric grid (`stride=2`, `240x320`) is triangulated with 6-edge discontinuity pruning, camera-oriented smooth vertex normals, top-left glTF 2.0 UV coordinates (`TEXCOORD_0`), and embedded `4:3` cropped JPEG textures (`baseColorTexture`, no `COLOR_0`). Toggle between `Textured Mesh` and `Point Cloud` or download binary `.glb` / `.ply`.

## 3. URL Query Automation Parameters

Open `index.html` over `https://` or `http://localhost` with any combination of query parameters:

- `autorun=1`: Automatically starts MoGe-2 + Solv3R reconstruction on page load using the 4 bundled sample keyframes (or uploaded files).
- `backend=litert|onnx`:
  - `litert` (default on hosted origins): Runs Solv3R (`webgpu-phased`) + MoGe-2 (`webgpu-worker`) via `@litertjs/core@2.6.0` Web Workers (`164.22 MB` total, zero ONNX downloads).
  - `onnx` (default on `localhost` unless overridden): Runs Solv3R + MoGe-2 via `onnxruntime-web@1.21.0` FP16 (`308.88 MB`).
- `modelSource=hf|local`: Select Hugging Face Hub `resolve/main/` (default on hosted origins) or local `./models/`.
- `hfRepo=<owner/repo>`: Override Hugging Face repository (default `1kaiser/solv3r-moge-depthpro2-webgpu`).

Examples:

```text
# Live Hosted Compact All-LiteRT WebGPU (164.22 MB total from HF)
https://1kaiser.github.io/solv3r-webgpu/?autorun=1&backend=litert&modelSource=hf

# Local Dev ONNX FP16 Run
http://127.0.0.1:8899/index.html?autorun=1&backend=onnx&modelSource=local
```

## 4. Programmatic Agent API (`window.SOLV3R_AGENT_API`)

Once `index.html` loads, AI browser agents can inspect and drive either backend programmatically via `window.SOLV3R_AGENT_API`:

```javascript
// Static properties
window.SOLV3R_AGENT_API.version   // "2.1.0"
window.SOLV3R_AGENT_API.skillUrl  // "./skills/solv3r-moge2-webgpu/SKILL.md"

// Async & sync methods
await window.SOLV3R_AGENT_API.getCapabilities();
// -> { webgpu, crossOriginIsolated, adapter, activeBackend, modelSource, hfRepo, activeMode: "moge2", viewMode, renderStyle }

window.SOLV3R_AGENT_API.setBackend("litert"); // "litert" | "onnx"
window.SOLV3R_AGENT_API.setModelSource("hf", "1kaiser/solv3r-moge-depthpro2-webgpu");
const report = await window.SOLV3R_AGENT_API.run({ backend: "litert" });
window.SOLV3R_AGENT_API.setViewMode("moge"); // "moge" | "colmapMoge" | "mogeNormals" | "solv"
window.SOLV3R_AGENT_API.setRenderStyle("mesh"); // "mesh" | "cloud"
const current = window.SOLV3R_AGENT_API.getReport();
// current.moge2 -> { ..., textured_mesh_vertices, textured_mesh_triangles, textured_glb_bytes }
const plyBytes = window.SOLV3R_AGENT_API.exportPointCloudPly("moge"); // Uint8Array binary PLY
const glbBytes = window.SOLV3R_AGENT_API.exportTexturedMeshGlb("moge"); // Uint8Array glTF 2.0 UV-textured GLB
await window.SOLV3R_AGENT_API.clearModelCache();
```

### Playwright / DevTools MCP Automation Pattern

```javascript
await page.goto(
  "https://1kaiser.github.io/solv3r-webgpu/?autorun=1&backend=litert&modelSource=hf",
  { waitUntil: "load" }
);
await page.waitForFunction(
  () => window.__prototypeDone === true || Boolean(window.__prototypeError),
  undefined,
  { timeout: 420000 }
);
const err = await page.evaluate(() => window.__prototypeError);
if (err) throw new Error(err);
const report = await page.evaluate(() => window.SOLV3R_AGENT_API.getReport());
```

## 5. Dedicated LiteRT Web Worker (`./workers/solv3r_moge2_litert_worker.js`)

- **Phased Solv3R Residency:** Compiles `solv3r_encoder` (`89.80 MB`) -> encodes 4 frames -> deletes encoder -> compiles `solv3r_step` (`15.54 MB`) and runs 16 GPU-resident steps using explicit cleaned `getInputDetails()` name binding (`"z"` vs `"x0"`) -> deletes step -> compiles `solv3r_decoder` (`18.18 MB`) -> unpacks `[depth, conf]` + `pose_enc`.
- **Disambiguated MoGe-2 Output Mapping:** Identifies scalar `metric_scale`, `mask`, unit-norm `normal` (`mean(|norm|-1) < 0.05`), and 3D `points` regardless of LiteRT signature output order.

## 6. Verification Gates & Report JSON Schema

Validate every run with the following checks on `report` (`window.__webgpuReport`):

- **Execution Provider:** `report.all_webgpu === true` and `report.backend` matches `"litert"` or `"onnx"`.
- **WebGPU vs. CPU Parity:** `pose_enc_max_abs_err < 0.05` and `depth_med_max_rel_err < 0.05`.
- **Multi-View Pose & Alignment:** On the bundled 4-view sample (`isDefaultSample === true`), `solv3r_vs_colmap.ate_pct_span < 3.5` and `stageC_median_cm < stageA_median_cm` (`stageC_median_cm < 12.0`).
- **Canvas & Runtime:** WebGL canvas pixel `stddev > 15` and zero uncaught `pageerror` events.

## 7. Upstream License Notices

- **MoGe-2 (`Ruicheng/moge-2-vits-normal`):** MIT License.
- **Solv3R (`ubc-vision/solv3r`):** Code under Apache License 2.0; pretrained weights built on DVLT/NVIDIA License (non-commercial research and evaluation only). See `LICENSE_NOTICES.md`.
