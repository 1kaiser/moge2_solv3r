import * as litert from "../vendor/litertjs/litert_bundle.mjs";
import { MODEL_CACHE_NAME, fetchCachedModelBytes } from "../model_registry.js";
import { disambiguateS3Outputs } from "../moge3_geometry.js";

const { loadLiteRt, loadAndCompile, Tensor } = litert;
const CDN_LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(self.location?.hostname || "");
let cachedWasmDirUrl = null;
let runtimeLoaded = false;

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

let state = {
  executionMode: "coresident",
  cacheName: MODEL_CACHE_NAME,
  modelUrls: null,
  compiled: {},
  s3Idx: null,
};

function safeDel(t) {
  try {
    if (t && !t.deleted && typeof t.delete === "function") t.delete();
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

function shapeNumel(sh) {
  if (!Array.isArray(sh) || sh.length === 0) return 0;
  return sh.reduce((acc, v) => acc * Number(v), 1);
}

function buildRunArg(compiledModel, namedInputs) {
  const details = typeof compiledModel.getInputDetails === "function" ? compiledModel.getInputDetails() : null;
  if (Array.isArray(details) && details.length === Object.keys(namedInputs).length) {
    if (details.length === 1) return Object.values(namedInputs)[0];
    const ordered = [];
    for (const d of details) {
      const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
      if (namedInputs[clean]) {
        ordered.push(namedInputs[clean]);
      } else if (d.shape && d.shape.length === 3 && namedInputs.tokens) {
        ordered.push(namedInputs.tokens);
      } else if (d.shape && d.shape.length === 4 && namedInputs.proj_sum) {
        ordered.push(namedInputs.proj_sum);
      }
    }
    if (ordered.length === details.length) return ordered;
  }
  const vals = Object.values(namedInputs);
  return vals.length === 1 ? vals[0] : vals;
}

function mapTokensProjOutputs(outs) {
  let tokens = null;
  let projSum = null;
  for (const t of outs) {
    const sh = getShape(t);
    if (sh.length === 3 || (sh.length === 0 && shapeNumel(sh) !== 30 * 40 * 1024)) {
      if (!tokens) tokens = t;
    } else if (sh.length === 4 || shapeNumel(sh) === 30 * 40 * 1024) {
      projSum = t;
    }
  }
  if (!tokens || !projSum) {
    throw new Error(`Unexpected tokens/proj_sum output shapes: ${JSON.stringify(outs.map(getShape))}`);
  }
  return { tokens, proj_sum: projSum };
}

function mapS2Outputs(outs) {
  let encoderFeature = null;
  let metricScale = null;
  for (const t of outs) {
    const sh = getShape(t);
    const n = shapeNumel(sh);
    if (sh.length === 4 || n === 30 * 40 * 1026) encoderFeature = t;
    else if (sh.length === 1 || n === 1) metricScale = t;
  }
  if (!encoderFeature || !metricScale) {
    throw new Error(`Unexpected s2 output shapes: ${JSON.stringify(outs.map(getShape))}`);
  }
  return { encoder_feature: encoderFeature, metric_scale: metricScale };
}

async function readGpuTensor(t, trackSet) {
  const mt = typeof t.moveTo === "function" ? await t.moveTo("wasm") : t;
  trackSet.add(mt);
  return mt.toTypedArray().slice();
}

function postProgress(stage, detail, loaded = 0, total = 0, cached = false) {
  self.postMessage({ type: "progress", stage, detail, loaded, total, cached });
}

function disposeModels() {
  for (const m of Object.values(state.compiled)) {
    try {
      m?.delete?.();
    } catch (_) {}
  }
  state.compiled = {};
  state.s3Idx = null;
}

async function initWorker({ executionMode = "coresident", modelUrls, cacheName = MODEL_CACHE_NAME }) {
  disposeModels();
  state.executionMode = executionMode === "streaming" ? "streaming" : "coresident";
  state.modelUrls = modelUrls;
  state.cacheName = cacheName;

  if (!runtimeLoaded) {
    postProgress("litert_wasm", "Loading LiteRT.js WASM runtime in Web Worker...");
    await loadLiteRt(await resolveLiteRtWasmDir());
    runtimeLoaded = true;
  }

  if (state.executionMode === "coresident") {
    const shardOrder = [
      ["s0", modelUrls.s0, "MoGe-3 S0 (ViT 0..7)"],
      ["s1", modelUrls.s1, "MoGe-3 S1 (ViT 8..15)"],
      ["s2", modelUrls.s2, "MoGe-3 S2 (ViT 16..23 + Scale)"],
      ["s3", modelUrls.s3, "MoGe-3 S3 (ConvStack + Heads)"],
      ["stage2", modelUrls.stage2, "MoGe-3 Distilled S2 V2 FP16"],
    ];
    for (const [key, url, label] of shardOrder) {
      const bytes = await fetchCachedModelBytes(url, {
        cacheName: state.cacheName,
        onProgress: ({ loaded, total, cached }) => postProgress("download", label, loaded, total, cached),
      });
      postProgress("compile", `Compiling ${label} (${(bytes.byteLength / 1e6).toFixed(1)} MB) on WebGPU...`);
      state.compiled[key] = await loadAndCompile(bytes, { accelerator: "webgpu" });
    }
  }
}

async function inferFrameCoresident({ xNhwc, rgb480Nhwc }) {
  const { s0, s1, s2, s3, stage2 } = state.compiled;
  const td = new Set();
  try {
    const t0 = performance.now();
    const imgCpu = new Tensor(xNhwc, [1, 420, 560, 3]);
    td.add(imgCpu);
    const imgGpu = await imgCpu.moveTo("webgpu");
    td.add(imgGpu);
    safeDel(imgCpu);

    const rgbCpu = new Tensor(rgb480Nhwc, [1, 480, 640, 3]);
    td.add(rgbCpu);
    const rgbGpu = await rgbCpu.moveTo("webgpu");
    td.add(rgbGpu);
    safeDel(rgbCpu);

    const o0 = toTensorArray(await s0.run(buildRunArg(s0, { image: imgGpu })));
    o0.forEach((t) => td.add(t));
    safeDel(imgGpu);
    const m0 = mapTokensProjOutputs(o0);

    const o1 = toTensorArray(await s1.run(buildRunArg(s1, m0)));
    o1.forEach((t) => td.add(t));
    o0.forEach(safeDel);
    const m1 = mapTokensProjOutputs(o1);

    const o2 = toTensorArray(await s2.run(buildRunArg(s2, m1)));
    o2.forEach((t) => td.add(t));
    o1.forEach(safeDel);
    const m2 = mapS2Outputs(o2);

    const o3 = toTensorArray(await s3.run(buildRunArg(s3, { encoder_feature: m2.encoder_feature })));
    o3.forEach((t) => td.add(t));

    let rawCoord = null;
    let normal = null;
    let mask = null;
    if (!state.s3Idx) {
      const o3Arrs = await Promise.all(o3.map((t) => readGpuTensor(t, td)));
      state.s3Idx = disambiguateS3Outputs(o3Arrs, 480, 640);
      rawCoord = o3Arrs[state.s3Idx.idxRc];
      normal = o3Arrs[state.s3Idx.idxNrm];
      mask = o3Arrs[state.s3Idx.idxMask];
    }

    const s2Outs = toTensorArray(
      await stage2.run(
        buildRunArg(stage2, {
          rgb: rgbGpu,
          raw_coord: o3[state.s3Idx.idxRc],
          normal: o3[state.s3Idx.idxNrm],
          encoder_feature: m2.encoder_feature,
        }),
      ),
    );
    s2Outs.forEach((t) => td.add(t));
    safeDel(rgbGpu);
    safeDel(m2.encoder_feature);

    let metricScaleArr;
    let deltaLogz;
    if (rawCoord && normal && mask) {
      [metricScaleArr, deltaLogz] = await Promise.all([
        readGpuTensor(m2.metric_scale, td),
        readGpuTensor(s2Outs[0], td),
      ]);
    } else {
      [rawCoord, normal, mask, metricScaleArr, deltaLogz] = await Promise.all([
        readGpuTensor(o3[state.s3Idx.idxRc], td),
        readGpuTensor(o3[state.s3Idx.idxNrm], td),
        readGpuTensor(o3[state.s3Idx.idxMask], td),
        readGpuTensor(m2.metric_scale, td),
        readGpuTensor(s2Outs[0], td),
      ]);
    }

    const inferMs = Number((performance.now() - t0).toFixed(1));
    return {
      rawCoord,
      deltaLogz,
      normal,
      mask,
      metricScale: Number(metricScaleArr[0]),
      inferMs,
      executionMode: "coresident",
    };
  } finally {
    for (const t of td) safeDel(t);
  }
}

async function runOneShardStreaming(label, url, inputMap) {
  let m = null;
  const td = new Set();
  try {
    const bytes = await fetchCachedModelBytes(url, {
      cacheName: state.cacheName,
      onProgress: ({ loaded, total, cached }) => postProgress("download", label, loaded, total, cached),
    });
    m = await loadAndCompile(bytes, { accelerator: "webgpu" });
    const gpuInputs = {};
    for (const [k, item] of Object.entries(inputMap)) {
      const cpuT = new Tensor(item.data, item.shape);
      td.add(cpuT);
      const gpuT = await cpuT.moveTo("webgpu");
      td.add(gpuT);
      safeDel(cpuT);
      gpuInputs[k] = gpuT;
    }
    const outs = toTensorArray(await m.run(buildRunArg(m, gpuInputs)));
    outs.forEach((t) => td.add(t));
    const res = [];
    for (const ot of outs) {
      res.push({ data: await readGpuTensor(ot, td), shape: getShape(ot) });
    }
    return res;
  } finally {
    for (const t of td) safeDel(t);
    try {
      m?.delete?.();
    } catch (_) {}
  }
}

async function inferFrameStreaming({ xNhwc, rgb480Nhwc }) {
  const urls = state.modelUrls;
  const t0 = performance.now();

  const o0 = await runOneShardStreaming("MoGe-3 S0 (Streaming)", urls.s0, {
    image: { data: xNhwc, shape: [1, 420, 560, 3] },
  });
  const tok0 = o0.find((x) => x.shape.length === 3) || o0.find((x) => x.data.length !== 30 * 40 * 1024);
  const ps0 = o0.find((x) => x.shape.length === 4) || o0.find((x) => x.data.length === 30 * 40 * 1024);

  const o1 = await runOneShardStreaming("MoGe-3 S1 (Streaming)", urls.s1, { tokens: tok0, proj_sum: ps0 });
  const tok1 = o1.find((x) => x.shape.length === 3) || o1.find((x) => x.data.length !== 30 * 40 * 1024);
  const ps1 = o1.find((x) => x.shape.length === 4) || o1.find((x) => x.data.length === 30 * 40 * 1024);

  const o2 = await runOneShardStreaming("MoGe-3 S2 (Streaming)", urls.s2, { tokens: tok1, proj_sum: ps1 });
  const enc2 = o2.find((x) => x.shape.length === 4 || x.data.length === 30 * 40 * 1026);
  const sc2 = o2.find((x) => x.shape.length === 1 || x.data.length === 1);

  const o3 = await runOneShardStreaming("MoGe-3 S3 (Streaming)", urls.s3, { encoder_feature: enc2 });
  const s3Idx = disambiguateS3Outputs(o3.map((x) => x.data), 480, 640);

  const s2Outs = await runOneShardStreaming("MoGe-3 Distilled S2 (Streaming)", urls.stage2, {
    rgb: { data: rgb480Nhwc, shape: [1, 480, 640, 3] },
    raw_coord: o3[s3Idx.idxRc],
    normal: o3[s3Idx.idxNrm],
    encoder_feature: enc2,
  });

  const inferMs = Number((performance.now() - t0).toFixed(1));
  return {
    rawCoord: o3[s3Idx.idxRc].data,
    deltaLogz: s2Outs[0].data,
    normal: o3[s3Idx.idxNrm].data,
    mask: o3[s3Idx.idxMask].data,
    metricScale: Number(sc2.data[0]),
    inferMs,
    executionMode: "streaming",
  };
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === "init") {
      await initWorker(payload || {});
      self.postMessage({ id, ok: true, result: { executionMode: state.executionMode } });
    } else if (cmd === "infer_frame") {
      const res =
        state.executionMode === "coresident"
          ? await inferFrameCoresident(payload)
          : await inferFrameStreaming(payload);
      self.postMessage(
        { id, ok: true, result: res },
        [res.rawCoord.buffer, res.deltaLogz.buffer, res.normal.buffer, res.mask.buffer],
      );
    } else if (cmd === "dispose") {
      disposeModels();
      self.postMessage({ id, ok: true, result: { disposed: true } });
    } else {
      throw new Error(`Unknown worker command: ${cmd}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err ? (err.stack || err.message || String(err)) : "Unknown worker error" });
  }
};
