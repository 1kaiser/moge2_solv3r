import * as litert from "../vendor/litertjs/litert_bundle.mjs";
import { MODEL_CACHE_NAME, fetchCachedModelBytes } from "../model_registry.js";
import { disambiguateMoGe2Outputs, splitSolv3rDepthAndConf } from "../moge3_geometry.js";

const { loadLiteRt, loadAndCompile, Tensor } = litert;
const CDN_LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(self.location?.hostname || "");
let cachedWasmDirUrl = null;

async function resolveLiteRtWasmDir() {
  if (cachedWasmDirUrl) return cachedWasmDirUrl;
  if (!IS_LOCAL_HOST) {
    cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
    return cachedWasmDirUrl;
  }
  try {
    const localWasmDir = new URL("../vendor/litertjs/wasm/", import.meta.url).href;
    const probe = await fetch(new URL("litert_wasm_internal.js", localWasmDir).href, { method: "HEAD" });
    if (probe.ok) {
      cachedWasmDirUrl = localWasmDir;
      return cachedWasmDirUrl;
    }
  } catch (_) {}
  cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
  return cachedWasmDirUrl;
}

let runtimeLoaded = false;

function safeDel(t) {
  try {
    if (t && !t.deleted && typeof t.delete === "function") t.delete();
  } catch (_) {}
}

function safeDelModel(m) {
  try {
    if (m && typeof m.delete === "function") m.delete();
  } catch (_) {}
}

function toTensorArray(outs) {
  if (Array.isArray(outs)) return outs;
  if (outs && typeof outs.moveTo === "function") return [outs];
  return Object.values(outs || {});
}

function getShape(t) {
  if (Array.isArray(t?.shape)) return t.shape;
  if (t?.shape && typeof t.shape.length === "number") return Array.from(t.shape);
  const dims = t?.type?.layout?.dimensions;
  return dims ? Array.from(dims) : [];
}

function postProgress(stage, detail, loaded = 0, total = 0, cached = false) {
  self.postMessage({ type: "progress", stage, detail, loaded, total, cached });
}

async function ensureRuntime() {
  if (runtimeLoaded) return;
  postProgress("litert_wasm", "Loading LiteRT.js WASM runtime in Web Worker...");
  await loadLiteRt(await resolveLiteRtWasmDir());
  runtimeLoaded = true;
}

function resolveInputArg(compiledModel, namedInputs, requireExplicitNames = true) {
  const keys = Object.keys(namedInputs);
  if (keys.length === 1) {
    return namedInputs[keys[0]];
  }
  const details = typeof compiledModel.getInputDetails === "function" ? compiledModel.getInputDetails() : null;
  if (!Array.isArray(details) || details.length !== keys.length) {
    throw new Error(
      `Cannot bind ${keys.length} named inputs [${keys.join(",")}]: getInputDetails returned ${details ? details.length : 0}`
    );
  }
  const ordered = [];
  const seen = new Set();
  for (const d of details) {
    const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
    if (!clean || !(clean in namedInputs) || seen.has(clean)) {
      if (requireExplicitNames) {
        throw new Error(
          `Explicit input binding failed for detail '${d?.name || ""}' (cleaned='${clean}') among [${keys.join(",")}]`
        );
      }
      throw new Error(`Ambiguous input detail '${d?.name || ""}' among [${keys.join(",")}]`);
    }
    seen.add(clean);
    ordered.push(namedInputs[clean]);
  }
  return ordered;
}

async function readGpuTensor(t, trackSet) {
  const mt = typeof t.moveTo === "function" ? await t.moveTo("wasm") : t;
  trackSet.add(mt);
  return mt.toTypedArray().slice();
}

function computeRmsDelta(a, b) {
  let sumSq = 0.0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    sumSq += d * d;
  }
  return Number(Math.sqrt(sumSq / Math.max(a.length, 1)).toFixed(4));
}

async function loadCompiledGraph(label, url, cacheName) {
  const bytes = await fetchCachedModelBytes(url, {
    cacheName,
    onProgress: ({ loaded, total, cached }) => postProgress("download", label, loaded, total, cached),
  });
  postProgress("compile", `Compiling ${label} (${(bytes.byteLength / 1e6).toFixed(1)} MB) on WebGPU...`);
  return await loadAndCompile(bytes, { accelerator: "webgpu" });
}

async function runSolv3rPipeline({
  framesNhwc,
  tokensMeta,
  modelUrls,
  numCalls = 16,
  cacheName = MODEL_CACHE_NAME,
}) {
  await ensureRuntime();
  const S = framesNhwc.length;
  const H = tokensMeta.H || 378;
  const W = tokensMeta.W || 504;
  const N_PATCHES = tokensMeta.n_patches || 972;
  const N_TOKENS = tokensMeta.n_tokens || 977;
  const DIM = tokensMeta.embed_dim || 768;

  // Phase 1: Encoder (89.80 MB) -> x0 [S, 977, 768]
  const x0 = new Float32Array(S * N_TOKENS * DIM);
  const tEnc0 = performance.now();
  let encModel = await loadCompiledGraph("Solv3R Encoder INT8", modelUrls.solv3r_encoder_litert, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running Solv3R LiteRT Encoder View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const imgCpu = new Tensor(framesNhwc[s], [1, H, W, 3]);
        td.add(imgCpu);
        const imgGpu = await imgCpu.moveTo("webgpu");
        td.add(imgGpu);
        safeDel(imgCpu);

        const outs = toTensorArray(await encModel.run(resolveInputArg(encModel, { image: imgGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(imgGpu);
        const pf = await readGpuTensor(outs[0], td);

        const baseOff = s * N_TOKENS * DIM;
        const camTok = s === 0 ? tokensMeta.camera_token_ref : tokensMeta.camera_token_other;
        for (let c = 0; c < DIM; c++) x0[baseOff + c] = camTok[c];
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < DIM; c++) x0[baseOff + (1 + r) * DIM + c] = tokensMeta.register_token[r][c];
        }
        x0.set(pf.subarray(0, N_PATCHES * DIM), baseOff + 5 * DIM);
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(encModel);
    encModel = null;
  }
  const msEncode = Number((performance.now() - tEnc0).toFixed(2));

  // Phase 2: Step (15.54 MB) -> 16 calls GPU-resident
  let z16 = null;
  const callDeltas = [];
  const tStep0 = performance.now();
  let stepModel = await loadCompiledGraph("Solv3R Step INT8", modelUrls.solv3r_step_litert, cacheName);
  const tdStep = new Set();
  try {
    const x0Cpu = new Tensor(x0, [S, N_TOKENS, DIM]);
    tdStep.add(x0Cpu);
    const x0Gpu = await x0Cpu.moveTo("webgpu");
    tdStep.add(x0Gpu);
    safeDel(x0Cpu);

    const z0Cpu = new Tensor(new Float32Array(x0), [S, N_TOKENS, DIM]);
    tdStep.add(z0Cpu);
    let zGpu = await z0Cpu.moveTo("webgpu");
    tdStep.add(zGpu);
    safeDel(z0Cpu);

    let zPrevCpu = null;
    for (let call = 1; call <= numCalls; call++) {
      postProgress("infer", `Running Solv3R LiteRT Step ${call}/${numCalls}...`);
      const args = resolveInputArg(stepModel, { z: zGpu, x0: x0Gpu }, true);
      const outs = toTensorArray(await stepModel.run(args));
      const zNextGpu = outs[0];
      tdStep.add(zNextGpu);

      const oldZGpu = zGpu;
      zGpu = zNextGpu;
      tdStep.delete(oldZGpu);
      safeDel(oldZGpu);

      if (call === 1 || call === numCalls - 1 || call === numCalls) {
        const zCurCpu = await readGpuTensor(zGpu, tdStep);
        if (call === 1) {
          callDeltas.push(computeRmsDelta(x0, zCurCpu));
        }
        if (call === numCalls - 1) {
          zPrevCpu = zCurCpu;
        }
        if (call === numCalls) {
          if (zPrevCpu) callDeltas.push(computeRmsDelta(zPrevCpu, zCurCpu));
          else callDeltas.push(computeRmsDelta(x0, zCurCpu));
          z16 = zCurCpu;
        }
      }
    }
  } finally {
    for (const t of tdStep) safeDel(t);
    safeDelModel(stepModel);
    stepModel = null;
  }
  const msCalls = Number((performance.now() - tStep0).toFixed(2));

  // Phase 3: Decoder (18.18 MB) -> per-view depth, conf, poseEnc
  const views = [];
  const tDec0 = performance.now();
  let decModel = await loadCompiledGraph("Solv3R Decoder INT8", modelUrls.solv3r_decoder_litert, cacheName);
  try {
    const nPix2 = H * W * 2;
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running Solv3R LiteRT Decoder View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const zSlice = z16.slice(s * N_TOKENS * DIM, (s + 1) * N_TOKENS * DIM);
        const zCpu = new Tensor(zSlice, [1, N_TOKENS, DIM]);
        td.add(zCpu);
        const zGpu = await zCpu.moveTo("webgpu");
        td.add(zGpu);
        safeDel(zCpu);

        const outs = toTensorArray(await decModel.run(resolveInputArg(decModel, { z_view: zGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(zGpu);

        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        const dcArr = arrs.find((a) => a.length === nPix2);
        const poseArr = arrs.find((a) => a.length === 9);
        if (!dcArr || !poseArr) {
          throw new Error(`Unexpected Solv3R decoder output lengths: ${arrs.map((a) => a.length).join(",")}`);
        }
        const { depth, conf } = splitSolv3rDepthAndConf(dcArr, H, W);
        views.push({ depth, conf, poseEnc: Array.from(poseArr) });
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(decModel);
    decModel = null;
  }
  const msDecode = Number((performance.now() - tDec0).toFixed(2));

  return {
    views,
    callDeltas,
    timingsMs: { encode: msEncode, calls: msCalls, decode: msDecode },
    executionMode: "webgpu-phased",
  };
}

async function runMoGe2Pipeline({ framesNhwc, modelUrls, cacheName = MODEL_CACHE_NAME }) {
  await ensureRuntime();
  const S = framesNhwc.length;
  const outputs = [];
  const perViewMs = [];
  const t0 = performance.now();
  let moge2Model = await loadCompiledGraph("MoGe-2 ViT-S INT8", modelUrls.moge2_vits_litert, cacheName);
  let cachedIdx = null;
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-2 LiteRT View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const tv0 = performance.now();
        const imgCpu = new Tensor(framesNhwc[s], [1, 420, 560, 3]);
        td.add(imgCpu);
        const imgGpu = await imgCpu.moveTo("webgpu");
        td.add(imgGpu);
        safeDel(imgCpu);

        const outs = toTensorArray(await moge2Model.run(resolveInputArg(moge2Model, { image: imgGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(imgGpu);

        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        if (!cachedIdx) {
          cachedIdx = disambiguateMoGe2Outputs(arrs, 480, 640);
        } else {
          // Verify output tensor shapes still align cleanly when reusing indices
          const ptsLen = arrs[cachedIdx.idxPts]?.length || 0;
          if (ptsLen !== 480 * 640 * 3) {
            cachedIdx = disambiguateMoGe2Outputs(arrs, 480, 640);
          }
        }
        perViewMs.push(Number((performance.now() - tv0).toFixed(1)));
        outputs.push({
          points: arrs[cachedIdx.idxPts],
          normal: arrs[cachedIdx.idxNrm],
          mask: arrs[cachedIdx.idxMask],
          metricScale: Number(arrs[cachedIdx.idxScale][0]),
        });
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(moge2Model);
    moge2Model = null;
  }

  return {
    outputs,
    totalMs: Number((performance.now() - t0).toFixed(2)),
    perViewMs,
    executionMode: "webgpu-worker",
  };
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === "run_solv3r") {
      const res = await runSolv3rPipeline(payload || {});
      const transfers = [];
      for (const v of res.views) {
        transfers.push(v.depth.buffer, v.conf.buffer);
      }
      self.postMessage({ id, ok: true, result: res }, transfers);
    } else if (cmd === "run_moge2") {
      const res = await runMoGe2Pipeline(payload || {});
      const transfers = [];
      for (const o of res.outputs) {
        transfers.push(o.points.buffer, o.normal.buffer, o.mask.buffer);
      }
      self.postMessage({ id, ok: true, result: res }, transfers);
    } else {
      throw new Error(`Unknown worker cmd: ${cmd}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.stack || err?.message || String(err) });
  }
};
