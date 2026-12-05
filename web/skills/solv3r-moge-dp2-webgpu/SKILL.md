---
name: solv3r-moge-dp2-webgpu
description: >-
  Run client-side multi-view metric 3D reconstruction in a WebGPU browser tab using
  dual interchangeable backends: ONNX WebGPU FP16 (Solv3R, MoGe-2 ViT-S, Apple Depth Pro 2 S)
  OR Compact All-LiteRT INT8 WebGPU (164.22 MB Solv3R + MoGe-2 ViT-S + optional MoGe-3 sharded
  hybrid), loading from Hugging Face Hub with Cache API storage and window.SOLV3R_AGENT_API.
license: >-
  See LICENSE_NOTICES.md (MoGe-2 and MoGe-3 weights are MIT; Solv3R code is Apache-2.0 with
  Non-Commercial Research weights; Apple Depth Pro 2 S is under the Apple Machine Learning
  Research Model License Agreement).
compatibility: >-
  Requires Chromium 113+ with WebGPU over HTTPS (including GitHub Pages) or http://localhost,
  optional COOP same-origin / COEP credentialless headers (single-threaded WASM + WebGPU runs without COOP/COEP),
  and at least 2 GB free RAM/VRAM.
metadata:
  standard: "agentskills.io"
  version: "1.2.1"
  author: "1kaiser"
  hf-repo: "1kaiser/solv3r-moge-depthpro2-webgpu"
  runtimes: "onnxruntime-web, @litertjs/core@2.6.0"
  models: "solv3r-onnx, solv3r-litert-int8, moge2-onnx, moge2-litert-int8, moge3-hybrid-litert, depthpro2s"
---

# Solv3R + MoGe-2 + MoGe-3 + Apple Depth Pro 2 S (Browser WebGPU)

Automates 4-view client-side metric 3D reconstruction in a single WebGPU browser page with
**dual runtime backends** (`backend=onnx` OR `backend=litert`) combining `onnxruntime-web` and
dedicated ES-module `@litertjs/core@2.6.0` Web Workers. All weights (1002.11 MB full dual-backend
repo; only **164.22 MB** downloaded for the Compact All-LiteRT `moge2` pipeline) can be fetched
from local `./models/` or directly from Hugging Face Hub with `Cache API` persistence
(`solv3r-moge-dp2-models-v1`).

## 1. Live Web Demo, Hugging Face Model Repository & Endpoints

- **Live Hosted App (GitHub Pages):** `https://1kaiser.github.io/solv3r-webgpu/`
- **Model Repo:** `https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu`
- **Canonical Manifest:** `https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/manifest.json`
- **Downloadable Skill File:** `/skills/solv3r-moge-dp2-webgpu/SKILL.md` (or `/SKILL.md?download=1` on local server)

### Compact All-LiteRT WebGPU Stack (`backend=litert`, 164.22 MB for Solv3R + MoGe-2)

| Pipeline Component | Runtime | HF Repo Path | Size | Role |
| :--- | :--- | :--- | :---: | :--- |
| Solv3R Encoder | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_encoder_378x504_int8.tflite` | ~89.80 MB | Phased 4-view ViT-B/14 tokens (`378x504`) |
| Solv3R Loop Step | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_step_378x504_int8.tflite` | ~15.54 MB | GPU-resident 16-call solver (`z`, `x0` `[4,977,768]`) |
| Solv3R Decoder | `@litertjs/core@2.6.0` Worker INT8 | `litert/solv3r_378x504/solv3r_decoder_378x504_int8.tflite` | ~18.18 MB | Packed `[depth, conf]` + 9-DoF `pose_enc` |
| MoGe-2 ViT-S | `@litertjs/core@2.6.0` Worker INT8 | `litert/moge2_480x640/moge2_vits_480x640_int8.tflite` | ~40.70 MB | Compact monocular coords, normals, metric scale |

### ONNX FP16 & MoGe-3 Hybrid Stack (`backend=onnx` & `moge3`)

| Pipeline Component | Runtime | HF Repo Path | Size | Role |
| :--- | :--- | :--- | :---: | :--- |
| Solv3R Encoder | `onnxruntime-web` FP16 | `onnx/solv3r_encoder_fp16.onnx` | ~172.67 MB | 4-view patch tokens (`378x504`) |
| Solv3R Loop Step | `onnxruntime-web` FP16 | `onnx/solv3r_step_fp16.onnx` | ~29.86 MB | 16 iterative pose/geometry calls |
| Solv3R Decoder | `onnxruntime-web` FP16 | `onnx/solv3r_decoder_fp16.onnx` | ~34.31 MB | Pinhole poses + base depth |
| MoGe-2 ViT-S | `onnxruntime-web` FP16 | `onnx/moge2_vits_fp16.onnx` | ~72.04 MB | Monocular coords, normals, metric scale |
| Depth Pro 2 S (FOV) | `onnxruntime-web` FP16 | `onnx/depthpro2s_fov_fp16.onnx` | ~47.31 MB | Per-view vertical FOV prediction |
| Depth Pro 2 S (Depth) | `onnxruntime-web` FP16 | `onnx/depthpro2s_depth_fp16.onnx` | ~49.41 MB | 4-view inverse metric depth (`288x384`) |
| MoGe-3 Stage 1 (4 shards) | `@litertjs/core@2.6.0` Worker INT8 | `litert/moge3_480x640/moge3_stage1_480x640_s{0..3}_*.tflite` | ~411.96 MB | DINOv2-L + ConvStack (`420x560 -> 480x640`) |
| MoGe-3 Distilled S2 V2 | `@litertjs/core@2.6.0` Worker FP16 | `litert/moge3_480x640/moge3_stage2_distilled_480x640_fp16.tflite` | ~20.22 MB | Boundary/depth residual (`delta_logz`) |

## 2. URL Query Automation Parameters

Open `index.html` over `http://localhost` or `https://` with any combination of query parameters:

- `autorun=1`: Automatically starts the pipeline on page load using the 4 bundled sample keyframes (or uploaded files).
- `backend=onnx|litert`:
  - `onnx` (default): Runs Solv3R + MoGe-2 via `onnxruntime-web` FP16.
  - `litert`: Runs Solv3R (`webgpu-phased`) + MoGe-2 (`webgpu-worker`) via `@litertjs/core@2.6.0` Web Workers (164.22 MB total for `mode=moge2`, zero ONNX downloads).
- `mode=all|both|moge2|moge3`:
  - `all`: Runs **Solv3R + MoGe-2 + MoGe-3 + Apple Depth Pro 2 S**.
  - `both`: Runs **Solv3R + MoGe-2 + Apple Depth Pro 2 S**.
  - `moge2`: Runs **Solv3R + MoGe-2** only (compact mode).
  - `moge3`: Runs **Solv3R + MoGe-3** only.
- `modelSource=local|hf`: Select local `./models/` or Hugging Face Hub `resolve/main/`.
- `hfRepo=<owner/repo>`: Override Hugging Face repository (default `1kaiser/solv3r-moge-depthpro2-webgpu`).

Examples:

```text
# Compact All-LiteRT WebGPU (164.22 MB total from HF)
http://127.0.0.1:8899/index.html?autorun=1&backend=litert&mode=moge2&modelSource=hf

# Full 4-Model Hybrid Comparison (ONNX FP16 + MoGe-3 LiteRT)
http://127.0.0.1:8899/index.html?autorun=1&backend=onnx&mode=all&modelSource=hf
```

## 3. Programmatic Agent API (`window.SOLV3R_AGENT_API`)

Once `index.html` loads, AI browser agents can inspect and drive either backend programmatically via `window.SOLV3R_AGENT_API`:

```javascript
// Static properties
window.SOLV3R_AGENT_API.version   // "1.2.1"
window.SOLV3R_AGENT_API.skillUrl  // "./skills/solv3r-moge-dp2-webgpu/SKILL.md"

// Async & sync methods
await window.SOLV3R_AGENT_API.getCapabilities();
// -> { webgpu, crossOriginIsolated, adapter, activeBackend, modelSource, hfRepo, activeMode, viewMode }

window.SOLV3R_AGENT_API.setBackend("litert"); // "onnx" | "litert"
window.SOLV3R_AGENT_API.setModelSource("hf", "1kaiser/solv3r-moge-depthpro2-webgpu");
const report = await window.SOLV3R_AGENT_API.run({ backend: "litert", mode: "moge2" });
window.SOLV3R_AGENT_API.setViewMode("moge"); // "moge"|"colmapMoge"|"mogeNormals"|"moge3"|"colmapMoge3"|"moge3Normals"|"dp2"|"solv"
const current = window.SOLV3R_AGENT_API.getReport();
const plyBytes = window.SOLV3R_AGENT_API.exportPointCloudPly("moge"); // Uint8Array binary PLY
await window.SOLV3R_AGENT_API.clearModelCache();
```

### Playwright / DevTools MCP Automation Pattern

```javascript
await page.goto(
  "http://127.0.0.1:8899/index.html?autorun=1&backend=litert&mode=moge2&modelSource=hf",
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

## 4. Dedicated LiteRT Web Workers & Crash-Resilient Execution

1. **Compact All-LiteRT Worker (`./workers/solv3r_moge2_litert_worker.js`):**
   - **Phased Solv3R Residency:** Compiles `solv3r_encoder` (`89.80 MB`) → encodes 4 frames → deletes encoder → compiles `solv3r_step` (`15.54 MB`) and runs 16 GPU-resident steps using explicit cleaned `getInputDetails()` name binding (`"z"` vs `"x0"`) → deletes step → compiles `solv3r_decoder` (`18.18 MB`) → unpacks `[depth, conf]` + `pose_enc` → terminates cleanly.
   - **Disambiguated MoGe-2 Output Mapping:** Identifies scalar `metric_scale`, `mask`, unit-norm `normal` (`mean(|norm|-1) < 0.05`), and 3D `points` regardless of LiteRT signature output order.
2. **MoGe-3 Hybrid Worker (`./workers/moge3_litert_worker.js`):**
   - Attempts 5-shard co-resident compilation (`zeroCpuRoundtrip: true`), automatically terminating and respawning into `streaming` mode if browser WebGPU/WASM heap limits are reached.

## 5. Verification Gates & Report JSON Schema

Validate every run with the following checks on `report` (`window.__webgpuReport`):

- **Execution Provider:** `report.all_webgpu === true` and `report.backend` matches `"onnx"` or `"litert"`.
- **WebGPU vs. CPU Parity:** `pose_enc_max_abs_err < 0.05` and `depth_med_max_rel_err < 0.05`.
- **Multi-View Pose & Alignment:** On the bundled 4-view sample (`isDefaultSample === true`), `solv3r_vs_colmap.ate_pct_span < 3.5` and `stageC_median_cm < stageA_median_cm` (`stageC_median_cm < 12.0`).
- **Canvas & Runtime:** WebGL canvas pixel `stddev > 15` and zero uncaught `pageerror` events.

## 6. Upstream License Notices (Non-Commercial Research)

Before redistributing or deploying derived artifacts, inspect `LICENSE_NOTICES.md`, `LICENSE_APPLE_ML_RESEARCH.txt`, and `LICENSE_APPLE_CODE.txt`:

- **MoGe-2 & MoGe-3:** MIT License.
- **Solv3R:** Code under Apache License 2.0; pretrained weights built on DVLT/NVIDIA License (non-commercial research and evaluation).
- **Apple Depth Pro 2 S:** Licensed under the **Apple Machine Learning Research Model License Agreement** (`Research Purposes` only; commercial exploitation prohibited). Any redistribution must retain the Apple copyright/agreement text and disclose modifications.
