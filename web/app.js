import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import * as ort from "onnxruntime-web/webgpu";
import {
  DEFAULT_HF_REPO,
  clearModelCache,
  fetchCachedModelBytes,
  normalizeHfRepo,
  resolveModelUrl,
} from "./model_registry.js";
import {
  buildPointCloudPlyBinary,
  rawCoordAndDeltaToAffinePoints,
} from "./moge3_geometry.js";

let SOLV_H = 378;
let SOLV_W = 504;
const MOGE_IN_H = 420;
const MOGE_IN_W = 560;
const MOGE_OUT_H = 480;
const MOGE_OUT_W = 640;
const DP2_H = 288;
const DP2_W = 384;
const SOLV_CALLS = 16;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

const logBox = document.getElementById("logBox");
const adapterBadge = document.getElementById("adapterBadge");
const statusBadge = document.getElementById("statusBadge");
const viewportHud = document.getElementById("viewportHud");
const framesGrid = document.getElementById("framesGrid");
const downloadProgressEl = document.getElementById("downloadProgress");
const modelSourceSelect = document.getElementById("modelSourceSelect");
const backendSelect = document.getElementById("backendSelect");
const pipelineModeSelect = document.getElementById("pipelineModeSelect");
const hfRepoInput = document.getElementById("hfRepoInput");
const clearCacheBtn = document.getElementById("clearCacheBtn");
const runBtn = document.getElementById("runBtn");
const modeMogeBtn = document.getElementById("modeMogeBtn");
const modeColmapMogeBtn = document.getElementById("modeColmapMogeBtn");
const modeMogeNormalsBtn = document.getElementById("modeMogeNormalsBtn");
const modeMoge3Btn = document.getElementById("modeMoge3Btn");
const modeColmapMoge3Btn = document.getElementById("modeColmapMoge3Btn");
const modeMoge3NormalsBtn = document.getElementById("modeMoge3NormalsBtn");
const modeDp2Btn = document.getElementById("modeDp2Btn");
const modeSolvBtn = document.getElementById("modeSolvBtn");
const toggleColmapOverlayBtn = document.getElementById("toggleColmapOverlayBtn");
const exportPlyBtn = document.getElementById("exportPlyBtn");
const fileInput = document.getElementById("fileInput");
const refsBtn = document.getElementById("refsBtn");
const refsModal = document.getElementById("refsModal");
const refsCloseBtn = document.getElementById("refsCloseBtn");

const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location.hostname || "");
if (!IS_LOCAL_HOST) {
  if (modelSourceSelect) modelSourceSelect.value = "hf";
  if (backendSelect) backendSelect.value = "litert";
  if (pipelineModeSelect) pipelineModeSelect.value = "moge2";
}

const initParams = new URLSearchParams(window.location.search);
if (initParams.get("modelSource") === "hf" || initParams.get("modelSource") === "local") {
  modelSourceSelect.value = initParams.get("modelSource");
}
if (initParams.get("hfRepo")) {
  hfRepoInput.value = normalizeHfRepo(initParams.get("hfRepo"));
}
if (initParams.get("backend") === "litert" || initParams.get("backend") === "onnx") {
  if (backendSelect) backendSelect.value = initParams.get("backend");
}
if (["all", "both", "moge2", "moge3"].includes(initParams.get("mode") || "")) {
  pipelineModeSelect.value = initParams.get("mode");
} else if (initParams.get("autorun") === "1") {
  pipelineModeSelect.value = "both";
}

function log(msg) {
  console.log(`[WebGPU-Proto] ${msg}`);
  logBox.textContent += `\n${msg}`;
  logBox.scrollTop = logBox.scrollHeight;
}

function setStatus(text, kind = "") {
  statusBadge.textContent = text;
  statusBadge.className = `badge ${kind}`.trim();
}

// Configure ORT WASM helper paths via jsDelivr CDN so single-threaded WebGPU EP requires no heavy local vendor/ort/
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
ort.env.wasm.numThreads = 1; // Keep single-threaded helper lightweight when driving WebGPU EP

const sceneCanvas = document.getElementById("sceneCanvas");
const renderer = new THREE.WebGLRenderer({
  canvas: sceneCanvas,
  antialias: true,
  preserveDrawingBuffer: true,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf8fafc);

const camera = new THREE.PerspectiveCamera(48, 1.4, 0.02, 200);
camera.position.set(1.8, 1.1, 2.6);
const controls = new OrbitControls(camera, sceneCanvas);
controls.enableDamping = true;

const gridHelper = new THREE.GridHelper(12, 24, 0xcbd5e1, 0xe2e8f0);
scene.add(gridHelper);

const cloudGroupMoge = new THREE.Group();
const cloudGroupColmapMoge = new THREE.Group();
const cloudGroupMogeNormals = new THREE.Group();
const cloudGroupMoge3 = new THREE.Group();
const cloudGroupColmapMoge3 = new THREE.Group();
const cloudGroupMoge3Normals = new THREE.Group();
const cloudGroupDp2 = new THREE.Group();
const cloudGroupSolv = new THREE.Group();
const solvFrustumGroup = new THREE.Group();
const colmapOverlayGroup = new THREE.Group();

cloudGroupColmapMoge.visible = false;
cloudGroupMogeNormals.visible = false;
cloudGroupMoge3.visible = false;
cloudGroupColmapMoge3.visible = false;
cloudGroupMoge3Normals.visible = false;
cloudGroupDp2.visible = false;
cloudGroupSolv.visible = false;
colmapOverlayGroup.visible = true;

scene.add(cloudGroupMoge);
scene.add(cloudGroupColmapMoge);
scene.add(cloudGroupMogeNormals);
scene.add(cloudGroupMoge3);
scene.add(cloudGroupColmapMoge3);
scene.add(cloudGroupMoge3Normals);
scene.add(cloudGroupDp2);
scene.add(cloudGroupSolv);
scene.add(solvFrustumGroup);
scene.add(colmapOverlayGroup);

const viewHudLabels = {
  moge: "",
  colmapMoge: "",
  mogeNormals: "",
  moge3: "",
  colmapMoge3: "",
  moge3Normals: "",
  dp2: "",
  solv: "",
};

let cloudDataByMode = {};
let activeViewMode = "moge";

function resizeThree() {
  const rect = sceneCanvas.parentElement.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(240, Math.floor(rect.height));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resizeThree);
resizeThree();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

async function probeWebGPUAdapter(maxAttempts = 6) {
  if (!navigator.gpu) {
    return { available: false, reason: "navigator.gpu is undefined" };
  }
  let adapter = null;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) break;
    } catch (_) {}
    if (attempt + 1 < maxAttempts) {
      await new Promise((r) => setTimeout(r, 500));
    }
  }
  if (!adapter) {
    return { available: false, reason: `requestAdapter returned null after ${maxAttempts} attempt(s)` };
  }
  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  const hasF16 = adapter.features ? adapter.features.has("shader-f16") : false;
  return {
    available: true,
    vendor: info.vendor || "unknown",
    architecture: info.architecture || "unknown",
    device: info.device || info.description || "unknown",
    description: info.description || "",
    has_f16: hasF16,
    maxBufferSize: adapter.limits ? Number(adapter.limits.maxBufferSize) : 0,
  };
}

function updateDownloadProgress(label, loaded = 0, total = 0, cached = false) {
  if (!downloadProgressEl) return;
  if (!total) {
    downloadProgressEl.textContent = label;
    return;
  }
  const pct = Math.min(100, Math.round((loaded / total) * 100));
  const tag = cached ? "cached" : "dl";
  downloadProgressEl.textContent = `${label} (${tag} ${pct}% | ${(loaded / 1e6).toFixed(1)}/${(total / 1e6).toFixed(1)} MB)`;
}

function currentModelOptions() {
  return {
    source: modelSourceSelect?.value === "hf" ? "hf" : "local",
    hfRepo: normalizeHfRepo(hfRepoInput?.value || DEFAULT_HF_REPO),
    baseUrl: window.location.href,
  };
}

async function fetchJsonCached(key, modelOpts) {
  const url = resolveModelUrl(key, modelOpts);
  const bytes = await fetchCachedModelBytes(url);
  return JSON.parse(new TextDecoder().decode(bytes));
}

async function fetchJsonOptional(url) {
  try {
    const resp = await fetch(url);
    if (!resp.ok) return null;
    return await resp.json();
  } catch (_) {
    return null;
  }
}

async function fetchJsonCachedOptional(key, modelOpts) {
  try {
    return await fetchJsonCached(key, modelOpts);
  } catch (_) {
    return null;
  }
}

async function createWebGpuSession(name, url) {
  const bytes = await fetchCachedModelBytes(url, {
    onProgress: ({ loaded, total, cached }) => updateDownloadProgress(name, loaded, total, cached),
  });
  const t0 = performance.now();
  let epUsed = "webgpu";
  let webgpuErr = null;
  let session = null;
  try {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["webgpu"],
      graphOptimizationLevel: "all",
    });
  } catch (err) {
    webgpuErr = err ? (err.message || String(err)) : "Unknown WebGPU error";
    epUsed = "wasm-fallback";
    log(`[WARN] ${name} failed WebGPU EP (${webgpuErr}); trying WASM fallback...`);
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
  const dt = performance.now() - t0;
  log(`Session ready: ${name} [${epUsed}] (${(bytes.byteLength / 1e6).toFixed(1)} MB in ${dt.toFixed(0)} ms)`);
  return { session, epUsed, webgpuErr, loadMs: dt, bytes: bytes.byteLength };
}

async function loadImageElement(src) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  await new Promise((res, rej) => {
    img.onload = res;
    img.onerror = rej;
    img.src = src;
  });
  return img;
}

function drawResizedPixels(img, w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

function imageToTensors(img) {
  const dS = drawResizedPixels(img, SOLV_W, SOLV_H);
  const nS = SOLV_W * SOLV_H;
  const solvChw = new Float32Array(3 * nS);
  const solvNhwc = new Float32Array(3 * nS);
  const solvRgbU8 = new Uint8Array(3 * nS);
  for (let i = 0; i < nS; i++) {
    const r = dS[4 * i], g = dS[4 * i + 1], b = dS[4 * i + 2];
    solvRgbU8[3 * i] = r;
    solvRgbU8[3 * i + 1] = g;
    solvRgbU8[3 * i + 2] = b;
    const rn = r / 255.0, gn = g / 255.0, bn = b / 255.0;
    solvChw[i] = rn;
    solvChw[nS + i] = gn;
    solvChw[2 * nS + i] = bn;
    solvNhwc[3 * i] = rn;
    solvNhwc[3 * i + 1] = gn;
    solvNhwc[3 * i + 2] = bn;
  }

  const dMIn = drawResizedPixels(img, MOGE_IN_W, MOGE_IN_H);
  const nMIn = MOGE_IN_W * MOGE_IN_H;
  const mogeInChw = new Float32Array(3 * nMIn);
  const mogeInNhwc = new Float32Array(3 * nMIn);
  for (let i = 0; i < nMIn; i++) {
    const r = dMIn[4 * i] / 255.0;
    const g = dMIn[4 * i + 1] / 255.0;
    const b = dMIn[4 * i + 2] / 255.0;
    mogeInChw[i] = r;
    mogeInChw[nMIn + i] = g;
    mogeInChw[2 * nMIn + i] = b;
    mogeInNhwc[3 * i] = r;
    mogeInNhwc[3 * i + 1] = g;
    mogeInNhwc[3 * i + 2] = b;
  }
  const dMOut = drawResizedPixels(img, MOGE_OUT_W, MOGE_OUT_H);
  const nMOut = MOGE_OUT_W * MOGE_OUT_H;
  const mogeRgbU8 = new Uint8Array(3 * nMOut);
  const mogeRgb480Nhwc = new Float32Array(3 * nMOut);
  for (let i = 0; i < nMOut; i++) {
    const r = dMOut[4 * i];
    const g = dMOut[4 * i + 1];
    const b = dMOut[4 * i + 2];
    mogeRgbU8[3 * i] = r;
    mogeRgbU8[3 * i + 1] = g;
    mogeRgbU8[3 * i + 2] = b;
    mogeRgb480Nhwc[3 * i] = r / 255.0;
    mogeRgb480Nhwc[3 * i + 1] = g / 255.0;
    mogeRgb480Nhwc[3 * i + 2] = b / 255.0;
  }

  const dD = drawResizedPixels(img, DP2_W, DP2_H);
  const nD = DP2_W * DP2_H;
  const dpChw = new Float32Array(3 * nD);
  const dpRgbU8 = new Uint8Array(3 * nD);
  for (let i = 0; i < nD; i++) {
    const r = dD[4 * i], g = dD[4 * i + 1], b = dD[4 * i + 2];
    dpRgbU8[3 * i] = r;
    dpRgbU8[3 * i + 1] = g;
    dpRgbU8[3 * i + 2] = b;
    dpChw[i] = (r / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    dpChw[nD + i] = (g / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    dpChw[2 * nD + i] = (b / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return { solvChw, solvNhwc, solvRgbU8, mogeInChw, mogeRgbU8, mogeInNhwc, mogeRgb480Nhwc, dpChw, dpRgbU8 };
}

function turboColor(t) {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(255, Math.round(255 * (0.1357 + x * (4.615 - x * (14.47 - x * (19.65 - x * 9.57)))))));
  const g = Math.max(0, Math.min(255, Math.round(255 * (0.0914 + x * (2.264 + x * (2.11 - x * (11.79 - x * 7.62)))))));
  const b = Math.max(0, Math.min(255, Math.round(255 * (0.1067 + x * (12.75 - x * (46.01 - x * (57.33 - x * 24.47)))))));
  return [r, g, b];
}

function renderNormalTile(canvas, normal, mask, H, W) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(W, H);
  const N = H * W;
  for (let i = 0; i < N; i++) {
    if (mask[i] > 0.5) {
      const nx = normal[3 * i], ny = normal[3 * i + 1], nz = normal[3 * i + 2];
      img.data[4 * i] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
      img.data[4 * i + 1] = Math.max(0, Math.min(255, Math.round((-ny * 0.5 + 0.5) * 255)));
      img.data[4 * i + 2] = Math.max(0, Math.min(255, Math.round((-nz * 0.5 + 0.5) * 255)));
    } else {
      img.data[4 * i] = 15; img.data[4 * i + 1] = 23; img.data[4 * i + 2] = 42;
    }
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function renderMetricDepthTile(canvas, depth, validMask, H, W) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(W, H);
  const N = H * W;
  const invPos = [];
  for (let i = 0; i < N; i += 4) {
    if (validMask[i] && Number.isFinite(depth[i]) && depth[i] > 0.05) {
      invPos.push(1.0 / depth[i]);
    }
  }
  invPos.sort((a, b) => a - b);
  const lo = invPos.length ? invPos[Math.floor(invPos.length * 0.02)] : 0.0;
  const hi = invPos.length ? invPos[Math.floor(invPos.length * 0.98)] : 1.0;
  const span = Math.max(hi - lo, 1e-6);
  for (let i = 0; i < N; i++) {
    if (validMask[i] && Number.isFinite(depth[i]) && depth[i] > 0.05) {
      const [r, g, b] = turboColor((1.0 / depth[i] - lo) / span);
      img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b;
    } else {
      img.data[4 * i] = 15; img.data[4 * i + 1] = 23; img.data[4 * i + 2] = 42;
    }
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function percentileOf(arr, qPct) {
  if (!arr.length) return 0;
  const sorted = Float64Array.from(arr).sort();
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * (qPct / 100.0))));
  return sorted[idx];
}

function medianOf(arr) {
  if (!arr.length) return 0;
  const sorted = Float64Array.from(arr).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function c2wCvToGltf3x3(R_cv, t_cv) {
  const s = [1.0, -1.0, -1.0];
  const R_gl = [
    [s[0] * s[0] * R_cv[0][0], s[0] * s[1] * R_cv[0][1], s[0] * s[2] * R_cv[0][2]],
    [s[1] * s[0] * R_cv[1][0], s[1] * s[1] * R_cv[1][1], s[1] * s[2] * R_cv[1][2]],
    [s[2] * s[0] * R_cv[2][0], s[2] * s[1] * R_cv[2][1], s[2] * s[2] * R_cv[2][2]],
  ];
  const t_gl = [t_cv[0], -t_cv[1], -t_cv[2]];
  return { R_gl, t_gl };
}

// Exact port of solv3r/network/cameras.py pose_enc_to_extri_intri + c2w_gl
function poseEncToExtriIntriJs(poseEnc9, H, W) {
  const tx = poseEnc9[0], ty = poseEnc9[1], tz = poseEnc9[2];
  const qx = poseEnc9[3], qy = poseEnc9[4], qz = poseEnc9[5], qw = poseEnc9[6];
  const qn = Math.hypot(qx, qy, qz, qw) || 1.0;
  const i = qx / qn, j = qy / qn, k = qz / qn, r = qw / qn;
  const twoS = 2.0 / (i * i + j * j + k * k + r * r);
  const R_cv = [
    [1 - twoS * (j * j + k * k), twoS * (i * j - k * r), twoS * (i * k + j * r)],
    [twoS * (i * j + k * r), 1 - twoS * (i * i + k * k), twoS * (j * k - i * r)],
    [twoS * (i * k - j * r), twoS * (j * k + i * r), 1 - twoS * (i * i + j * j)],
  ];
  const t_cv = [tx, ty, tz];
  const { R_gl, t_gl } = c2wCvToGltf3x3(R_cv, t_cv);

  const eps = 1e-3;
  const fovH = Math.max(eps, Math.min(Math.PI - eps, poseEnc9[7]));
  const fovW = Math.max(eps, Math.min(Math.PI - eps, poseEnc9[8]));
  const fy = (0.5 * H) / Math.tan(0.5 * fovH);
  const fx = (0.5 * W) / Math.tan(0.5 * fovW);
  const cx = 0.5 * W;
  const cy = 0.5 * H;
  return { R_cv, t_cv, R_gl, t_gl, fx, fy, cx, cy };
}

// Exact port of solv3r/export.py unproject(depth, c2w, K) -> glTF world points Float32Array(H * W * 3)
function unprojectSolv3rGltfJs(depth, poseEnc9, H, W) {
  const { R_cv, t_cv, fx, fy, cx, cy } = poseEncToExtriIntriJs(poseEnc9, H, W);
  const out = new Float32Array(H * W * 3);
  for (let y = 0; y < H; y++) {
    const ycBase = (y - cy) / fy;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const d = depth[idx];
      const xc = ((x - cx) / fx) * d;
      const yc = ycBase * d;
      const zc = d;
      const wxCv = R_cv[0][0] * xc + R_cv[0][1] * yc + R_cv[0][2] * zc + t_cv[0];
      const wyCv = R_cv[1][0] * xc + R_cv[1][1] * yc + R_cv[1][2] * zc + t_cv[1];
      const wzCv = R_cv[2][0] * xc + R_cv[2][1] * yc + R_cv[2][2] * zc + t_cv[2];
      out[3 * idx] = wxCv;
      out[3 * idx + 1] = -wyCv;
      out[3 * idx + 2] = -wzCv;
    }
  }
  return out;
}

// Port of MoGe solve_optimal_focal_shift (normalized_view_plane_uv + golden-section shift refinement)
function recoverFocalShiftJs(points, mask, H, W) {
  const ar = W / H;
  const denom = Math.sqrt(1 + ar * ar);
  const spanX = ar / denom;
  const spanY = 1.0 / denom;

  const xs = [], ys = [], zs = [], us = [], vs = [];
  let zMin = Infinity, zMax = -Infinity;
  const strideY = Math.max(1, Math.floor(H / 48));
  const strideX = Math.max(1, Math.floor(W / 64));

  for (let y = 0; y < H; y += strideY) {
    const vCoord = ((2 * y) / Math.max(1, H > 1 ? H - 1 : 1) - 1) * spanY * ((H - 1) / H);
    for (let x = 0; x < W; x += strideX) {
      const idx = y * W + x;
      if (mask[idx] <= 0.5) continue;
      const px = points[3 * idx], py = points[3 * idx + 1], pz = points[3 * idx + 2];
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
      const uCoord = ((2 * x) / Math.max(1, W - 1) - 1) * spanX * ((W - 1) / W);
      xs.push(px); ys.push(py); zs.push(pz); us.push(uCoord); vs.push(vCoord);
      if (pz < zMin) zMin = pz;
      if (pz > zMax) zMax = pz;
    }
  }

  if (xs.length < 16 || !Number.isFinite(zMin)) {
    const focal = 1.0;
    return {
      focal,
      shift: 0.0,
      fovXDeg: (2 * Math.atan(spanX / focal) * 180) / Math.PI,
      fovYDeg: (2 * Math.atan(spanY / focal) * 180) / Math.PI,
    };
  }

  function evalShift(shift) {
    let num = 0.0, den = 0.0;
    for (let i = 0; i < xs.length; i++) {
      const dz = zs[i] + shift;
      if (dz <= 1e-4) return { err: 1e18, focal: 1.0 };
      const xp = xs[i] / dz, yp = ys[i] / dz;
      num += xp * us[i] + yp * vs[i];
      den += xp * xp + yp * yp;
    }
    if (den <= 1e-12 || num <= 1e-12) return { err: 1e18, focal: 1.0 };
    const f = num / den;
    let err = 0.0;
    for (let i = 0; i < xs.length; i++) {
      const dz = zs[i] + shift;
      const dx = (f * xs[i]) / dz - us[i];
      const dy = (f * ys[i]) / dz - vs[i];
      err += dx * dx + dy * dy;
    }
    return { err, focal: f };
  }

  const zSpan = Math.max(0.1, zMax - zMin);
  const loBound = -zMin * 0.95 + 1e-3;
  const hiBound = Math.max(8.0, 4.0 * zSpan);
  const grid = [];
  for (let i = 0; i < 80; i++) grid.push(loBound + (hiBound - loBound) * (i / 79));
  grid.push(0.0);
  grid.sort((a, b) => a - b);

  let bestIdx = 0, bestErr = Infinity;
  for (let i = 0; i < grid.length; i++) {
    const { err } = evalShift(grid[i]);
    if (err < bestErr) { bestErr = err; bestIdx = i; }
  }

  let a = grid[Math.max(0, bestIdx - 1)];
  let b = grid[Math.min(grid.length - 1, bestIdx + 1)];
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = b - phi * (b - a), d = a + phi * (b - a);
  let fc = evalShift(c).err, fd = evalShift(d).err;
  for (let it = 0; it < 36; it++) {
    if (fc < fd) {
      b = d; d = c; fd = fc; c = b - phi * (b - a); fc = evalShift(c).err;
    } else {
      a = c; c = d; fc = fd; d = a + phi * (b - a); fd = evalShift(d).err;
    }
  }
  const shift = 0.5 * (a + b);
  const { focal } = evalShift(shift);
  return {
    focal,
    shift,
    fovXDeg: (2 * Math.atan(spanX / Math.max(focal, 1e-4)) * 180) / Math.PI,
    fovYDeg: (2 * Math.atan(spanY / Math.max(focal, 1e-4)) * 180) / Math.PI,
  };
}

function jacobiEigen3x3(mat) {
  const A = [
    [mat[0][0], mat[0][1], mat[0][2]],
    [mat[1][0], mat[1][1], mat[1][2]],
    [mat[2][0], mat[2][1], mat[2][2]],
  ];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let iter = 0; iter < 40; iter++) {
    let p = 0, q = 1;
    let maxVal = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxVal) { maxVal = Math.abs(A[0][2]); p = 0; q = 2; }
    if (Math.abs(A[1][2]) > maxVal) { maxVal = Math.abs(A[1][2]); p = 1; q = 2; }
    if (maxVal < 1e-12) break;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c;
    A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = 0; A[q][p] = 0;
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p], arq = A[r][q];
        A[r][p] = c * arp - s * arq; A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq; A[q][r] = A[r][q];
      }
    }
    for (let r = 0; r < 3; r++) {
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }
  const idx = [0, 1, 2].sort((i, j) => A[j][j] - A[i][i]);
  return { vals: idx.map((k) => Math.max(0, A[k][k])), vecs: idx.map((k) => [V[0][k], V[1][k], V[2][k]]) };
}

function det3(M) {
  return (
    M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
    M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
    M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
  );
}

function mulMat3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      C[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
    }
  }
  return C;
}

function transpose3(M) {
  return [
    [M[0][0], M[1][0], M[2][0]],
    [M[0][1], M[1][1], M[2][1]],
    [M[0][2], M[1][2], M[2][2]],
  ];
}

function solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds = [0.02, 50.0]) {
  const N = weights.length;
  let wSum = 0;
  for (let i = 0; i < N; i++) wSum += weights[i];
  wSum = Math.max(wSum, 1e-12);

  const muS = [0, 0, 0], muD = [0, 0, 0];
  for (let i = 0; i < N; i++) {
    const w = weights[i] / wSum;
    muS[0] += w * src[3 * i]; muS[1] += w * src[3 * i + 1]; muS[2] += w * src[3 * i + 2];
    muD[0] += w * dst[3 * i]; muD[1] += w * dst[3 * i + 1]; muD[2] += w * dst[3 * i + 2];
  }

  const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let varS = 0;
  for (let i = 0; i < N; i++) {
    const w = weights[i] / wSum;
    const sx = src[3 * i] - muS[0], sy = src[3 * i + 1] - muS[1], sz = src[3 * i + 2] - muS[2];
    const dx = dst[3 * i] - muD[0], dy = dst[3 * i + 1] - muD[1], dz = dst[3 * i + 2] - muD[2];
    varS += w * (sx * sx + sy * sy + sz * sz);
    cov[0][0] += w * dx * sx; cov[0][1] += w * dx * sy; cov[0][2] += w * dx * sz;
    cov[1][0] += w * dy * sx; cov[1][1] += w * dy * sy; cov[1][2] += w * dy * sz;
    cov[2][0] += w * dz * sx; cov[2][1] += w * dz * sy; cov[2][2] += w * dz * sz;
  }

  const ctC = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      ctC[r][c] = cov[0][r] * cov[0][c] + cov[1][r] * cov[1][c] + cov[2][r] * cov[2][c];
    }
  }
  const { vals, vecs: Vcols } = jacobiEigen3x3(ctC);
  const sigmas = vals.map((v) => Math.sqrt(Math.max(v, 1e-16)));
  const Ucols = [];
  for (let k = 0; k < 3; k++) {
    if (sigmas[k] > 1e-7) {
      const vk = Vcols[k];
      Ucols.push([
        (cov[0][0] * vk[0] + cov[0][1] * vk[1] + cov[0][2] * vk[2]) / sigmas[k],
        (cov[1][0] * vk[0] + cov[1][1] * vk[1] + cov[1][2] * vk[2]) / sigmas[k],
        (cov[2][0] * vk[0] + cov[2][1] * vk[1] + cov[2][2] * vk[2]) / sigmas[k],
      ]);
    } else {
      Ucols.push(null);
    }
  }
  if (!Ucols[1] && Ucols[0]) {
    const a = Ucols[0];
    const ref = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const b = [a[1] * ref[2] - a[2] * ref[1], a[2] * ref[0] - a[0] * ref[2], a[0] * ref[1] - a[1] * ref[0]];
    const bn = Math.hypot(b[0], b[1], b[2]) || 1;
    Ucols[1] = [b[0] / bn, b[1] / bn, b[2] / bn];
  }
  if (!Ucols[2] && Ucols[0] && Ucols[1]) {
    const a = Ucols[0], b = Ucols[1];
    Ucols[2] = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  if (!Ucols[0]) {
    Ucols[0] = [1, 0, 0]; Ucols[1] = [0, 1, 0]; Ucols[2] = [0, 0, 1];
  }
  const U = [
    [Ucols[0][0], Ucols[1][0], Ucols[2][0]],
    [Ucols[0][1], Ucols[1][1], Ucols[2][1]],
    [Ucols[0][2], Ucols[1][2], Ucols[2][2]],
  ];
  const V = [
    [Vcols[0][0], Vcols[1][0], Vcols[2][0]],
    [Vcols[0][1], Vcols[1][1], Vcols[2][1]],
    [Vcols[0][2], Vcols[1][2], Vcols[2][2]],
  ];
  const signFlip = det3(U) * det3(V) < 0 ? -1.0 : 1.0;
  const Sdiag = [1.0, 1.0, signFlip];

  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      R[r][c] = U[r][0] * Sdiag[0] * V[c][0] + U[r][1] * Sdiag[1] * V[c][1] + U[r][2] * Sdiag[2] * V[c][2];
    }
  }
  const traceSD = sigmas[0] * Sdiag[0] + sigmas[1] * Sdiag[1] + sigmas[2] * Sdiag[2];
  const scale = Math.max(scaleBounds[0], Math.min(scaleBounds[1], traceSD / Math.max(varS, 1e-12)));
  const t = [
    muD[0] - scale * (R[0][0] * muS[0] + R[0][1] * muS[1] + R[0][2] * muS[2]),
    muD[1] - scale * (R[1][0] * muS[0] + R[1][1] * muS[1] + R[1][2] * muS[2]),
    muD[2] - scale * (R[2][0] * muS[0] + R[2][1] * muS[1] + R[2][2] * muS[2]),
  ];
  return { scale, R, t };
}

function solveRobustUmeyamaSim3(src, dst, weights, scaleBounds = [0.02, 50.0]) {
  const N = weights.length;
  if (N < 15) return solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds);
  const sim1 = solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds);
  const res = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const sx = src[3 * i], sy = src[3 * i + 1], sz = src[3 * i + 2];
    const ax = sim1.scale * (sim1.R[0][0] * sx + sim1.R[0][1] * sy + sim1.R[0][2] * sz) + sim1.t[0];
    const ay = sim1.scale * (sim1.R[1][0] * sx + sim1.R[1][1] * sy + sim1.R[1][2] * sz) + sim1.t[1];
    const az = sim1.scale * (sim1.R[2][0] * sx + sim1.R[2][1] * sy + sim1.R[2][2] * sz) + sim1.t[2];
    res[i] = Math.hypot(ax - dst[3 * i], ay - dst[3 * i + 1], az - dst[3 * i + 2]);
  }
  const med = medianOf(res);
  const huberScale = Math.max(1.5 * med, 1e-4);
  const w2 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const ratio = res[i] / huberScale;
    w2[i] = weights[i] / (1.0 + ratio * ratio);
  }
  return solveWeightedUmeyamaSim3(src, dst, w2, scaleBounds);
}

// Fast integer-keyed O(1) 3D spatial hash for nearest-neighbor queries in Stage B/C and SfM evaluation
class SpatialHash3D {
  constructor(ptsFloat32, cellSize) {
    this.pts = ptsFloat32;
    this.n = ptsFloat32.length / 3;
    this.cellSize = Math.max(cellSize, 1e-3);
    this.invCell = 1.0 / this.cellSize;
    this.buckets = new Map();
    for (let i = 0; i < this.n; i++) {
      const ix = Math.floor(ptsFloat32[3 * i] * this.invCell);
      const iy = Math.floor(ptsFloat32[3 * i + 1] * this.invCell);
      const iz = Math.floor(ptsFloat32[3 * i + 2] * this.invCell);
      if (ix < -1000 || ix > 1000 || iy < -1000 || iy > 1000 || iz < -1000 || iz > 1000) continue;
      const key = (ix + 1024) + 2048 * ((iy + 1024) + 2048 * (iz + 1024));
      let arr = this.buckets.get(key);
      if (!arr) {
        arr = [i];
        this.buckets.set(key, arr);
      } else {
        arr.push(i);
      }
    }
  }

  nearest(x, y, z, maxRadius) {
    const ix = Math.floor(x * this.invCell);
    const iy = Math.floor(y * this.invCell);
    const iz = Math.floor(z * this.invCell);
    const steps = Math.min(2, Math.max(1, Math.ceil(maxRadius * this.invCell)));
    let bestD2 = maxRadius * maxRadius;
    let bestIdx = -1;
    const pts = this.pts;
    for (let dz = -steps; dz <= steps; dz++) {
      for (let dy = -steps; dy <= steps; dy++) {
        for (let dx = -steps; dx <= steps; dx++) {
          const key = (ix + dx + 1024) + 2048 * ((iy + dy + 1024) + 2048 * (iz + dz + 1024));
          const bucket = this.buckets.get(key);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const idx = bucket[k];
            const ex = pts[3 * idx] - x, ey = pts[3 * idx + 1] - y, ez = pts[3 * idx + 2] - z;
            const d2 = ex * ex + ey * ey + ez * ez;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestIdx = idx;
            }
          }
        }
      }
    }
    return { idx: bestIdx, dist: bestIdx >= 0 ? Math.sqrt(bestD2) : Infinity };
  }
}

function safeUnprojectMoGe2Gltf(points, normal, mask, metricScale, rgbU8, H, W) {
  const { focal, shift, fovXDeg, fovYDeg } = recoverFocalShiftJs(points, mask, H, W);
  const N = H * W;
  const depthSafe = new Float32Array(N);
  const validCandidates = new Uint8Array(N);
  const finiteDepths = [];

  for (let i = 0; i < N; i++) {
    if (mask[i] <= 0.5) continue;
    const px = points[3 * i], py = points[3 * i + 1], pz = points[3 * i + 2];
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
    const Zc = (pz + shift) * metricScale;
    if (Number.isFinite(Zc) && Zc > 0.05) {
      depthSafe[i] = Zc;
      validCandidates[i] = 1;
      finiteDepths.push(Zc);
    }
  }
  finiteDepths.sort((a, b) => a - b);
  const farCap = finiteDepths.length ? finiteDepths[Math.floor(finiteDepths.length * 0.985)] : 50.0;

  const validMask = new Uint8Array(N);
  const ptsOut = [], normalsOut = [], colsOut = [], uvsOut = [];

  for (let y = 0; y < H; y++) {
    const vNorm = H > 1 ? y / (H - 1) : 0.0;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (!validCandidates[idx]) continue;
      const d = depthSafe[idx];
      if (d <= 0.05 || d > farCap) continue;

      let dMin = d, dMax = d;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.max(0, Math.min(H - 1, y + dy));
          const xx = Math.max(0, Math.min(W - 1, x + dx));
          const dn = depthSafe[yy * W + xx] || farCap;
          if (dn < dMin) dMin = dn;
          if (dn > dMax) dMax = dn;
        }
      }
      const relRange = (dMax - dMin) / Math.max(dMax, 1e-5);
      const span = dMax - dMin;
      const normDist = span > 1e-6 ? Math.abs(d - 0.5 * (dMax + dMin)) / (0.5 * span) : 1.0;
      if (relRange > 0.045 && normDist < 0.5) continue;

      validMask[idx] = 1;
      ptsOut.push(points[3 * idx] * metricScale, -points[3 * idx + 1] * metricScale, -d);
      normalsOut.push(normal[3 * idx], -normal[3 * idx + 1], -normal[3 * idx + 2]);
      colsOut.push(rgbU8[3 * idx] / 255, rgbU8[3 * idx + 1] / 255, rgbU8[3 * idx + 2] / 255);
      uvsOut.push(W > 1 ? x / (W - 1) : 0.0, vNorm);
    }
  }

  return {
    H, W, depthSafe, validMask, farCap, focal, shift, fovXDeg, fovYDeg, metricScale,
    ptsCamGltf: new Float32Array(ptsOut),
    normalsCamGltf: new Float32Array(normalsOut),
    cols: new Float32Array(colsOut),
    uvs: new Float32Array(uvsOut),
  };
}

function safeUnprojectDP2Gltf(invD, fPx, rgbU8) {
  const H = DP2_H, W = DP2_W, N = H * W;
  const depthRaw = new Float32Array(N);
  const finiteDepths = [];
  for (let i = 0; i < N; i++) {
    const iv = invD[i];
    if (Number.isFinite(iv) && iv > 1e-6) {
      const d = fPx / (W * iv);
      if (Number.isFinite(d) && d > 0.05) {
        depthRaw[i] = d;
        finiteDepths.push(d);
      }
    }
  }
  finiteDepths.sort((a, b) => a - b);
  const farCap = finiteDepths.length ? finiteDepths[Math.floor(finiteDepths.length * 0.985)] : 50.0;

  const cx = (W - 1) * 0.5, cy = (H - 1) * 0.5;
  const ptsOut = [], colsOut = [], uvsOut = [];
  const validMask = new Uint8Array(N);

  for (let y = 0; y < H; y++) {
    const vNorm = H > 1 ? y / (H - 1) : 0.0;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const d = depthRaw[idx];
      if (d <= 0.05 || d > farCap) continue;
      let dMin = d, dMax = d;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.max(0, Math.min(H - 1, y + dy));
          const xx = Math.max(0, Math.min(W - 1, x + dx));
          const dn = depthRaw[yy * W + xx] || farCap;
          if (dn < dMin) dMin = dn;
          if (dn > dMax) dMax = dn;
        }
      }
      const relRange = (dMax - dMin) / Math.max(dMax, 1e-5);
      const span = dMax - dMin;
      const normDist = span > 1e-6 ? Math.abs(d - 0.5 * (dMax + dMin)) / (0.5 * span) : 1.0;
      if (relRange > 0.045 && normDist < 0.5) continue;

      validMask[idx] = 1;
      ptsOut.push(((x - cx) / fPx) * d, -(((y - cy) / fPx) * d), -d);
      colsOut.push(rgbU8[3 * idx] / 255, rgbU8[3 * idx + 1] / 255, rgbU8[3 * idx + 2] / 255);
      uvsOut.push(W > 1 ? x / (W - 1) : 0.0, vNorm);
    }
  }
  return {
    H, W, depthSafe: depthRaw, validMask, farCap,
    ptsCamGltf: new Float32Array(ptsOut),
    normalsCamGltf: null,
    cols: new Float32Array(colsOut),
    uvs: new Float32Array(uvsOut),
  };
}

function smoothWarpGrid(gridD, gridW, gh, gw, sigma = 1.35, radius = 2) {
  const kern = [];
  for (let r = -radius; r <= radius; r++) {
    kern.push(Math.exp(-(r * r) / (2 * sigma * sigma)));
  }
  const tmpW = new Float32Array(gh * gw);
  const outW = new Float32Array(gh * gw);
  const tmpD = new Float32Array(gh * gw * 3);
  const outD = new Float32Array(gh * gw * 3);

  // Horizontal pass
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let sw = 0, sdx = 0, sdy = 0, sdz = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.max(0, Math.min(gw - 1, x + k));
        const kw = kern[k + radius];
        const wi = gridW[y * gw + xx];
        if (wi > 0) {
          sw += kw * wi;
          sdx += kw * gridD[3 * (y * gw + xx)];
          sdy += kw * gridD[3 * (y * gw + xx) + 1];
          sdz += kw * gridD[3 * (y * gw + xx) + 2];
        }
      }
      tmpW[y * gw + x] = sw;
      tmpD[3 * (y * gw + x)] = sdx;
      tmpD[3 * (y * gw + x) + 1] = sdy;
      tmpD[3 * (y * gw + x) + 2] = sdz;
    }
  }

  // Vertical pass
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let sw = 0, sdx = 0, sdy = 0, sdz = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.max(0, Math.min(gh - 1, y + k));
        const kw = kern[k + radius];
        const wi = tmpW[yy * gw + x];
        sw += kw * wi;
        sdx += kw * tmpD[3 * (yy * gw + x)];
        sdy += kw * tmpD[3 * (yy * gw + x) + 1];
        sdz += kw * tmpD[3 * (yy * gw + x) + 2];
      }
      outW[y * gw + x] = sw;
      if (sw > 1e-5) {
        outD[3 * (y * gw + x)] = sdx / sw;
        outD[3 * (y * gw + x) + 1] = sdy / sw;
        outD[3 * (y * gw + x) + 2] = sdz / sw;
      }
    }
  }
  return outD;
}

function sampleGridWarp(smoothD, gh, gw, u, v) {
  const gx = Math.max(0, Math.min(gw - 1.0001, u * (gw - 1)));
  const gy = Math.max(0, Math.min(gh - 1.0001, v * (gh - 1)));
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
  const fx = gx - x0, fy = gy - y0;
  const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
  const i00 = 3 * (y0 * gw + x0), i01 = 3 * (y0 * gw + x1);
  const i10 = 3 * (y1 * gw + x0), i11 = 3 * (y1 * gw + x1);
  return [
    w00 * smoothD[i00] + w01 * smoothD[i01] + w10 * smoothD[i10] + w11 * smoothD[i11],
    w00 * smoothD[i00 + 1] + w01 * smoothD[i01 + 1] + w10 * smoothD[i10 + 1] + w11 * smoothD[i11 + 1],
    w00 * smoothD[i00 + 2] + w01 * smoothD[i01 + 2] + w10 * smoothD[i10 + 2] + w11 * smoothD[i11 + 2],
  ];
}

// Unified Confidence-Filtered Stage A (Global Scale Lock) -> Stage B (6-Iter Cross-View IRLS Sim3) -> Stage C (18x24 Grid Warp)
function runMultiViewFusionJs(unprojViews, solvViews, { sampleStep = 5, cloudStride = 3 } = {}) {
  const S = unprojViews.length;
  const solvConfStats = solvViews.map((sv) => ({
    p10: percentileOf(sv.conf, 10),
    p30: percentileOf(sv.conf, 30),
    p90: percentileOf(sv.conf, 90),
  }));

  // Stage A1: Estimate per-view Robust Sim(3) from camera-space metric points to Solv3R pinhole worldPtsGl (conf >= p30)
  const simAs = [];
  const initScales = [];
  for (let s = 0; s < S; s++) {
    const uv = unprojViews[s];
    const sv = solvViews[s];
    const st = solvConfStats[s];
    const confSpan = Math.max(st.p90 - st.p10, 1e-4);

    const srcCorresp = [], dstCorresp = [], wCorresp = [];
    let pIdx = 0;
    for (let y = 0; y < uv.H; y++) {
      for (let x = 0; x < uv.W; x++) {
        const idxSrc = y * uv.W + x;
        if (!uv.validMask[idxSrc]) continue;
        if ((y % sampleStep === 0) && (x % sampleStep === 0)) {
          const sy = Math.min(SOLV_H - 1, Math.round((y / (uv.H - 1)) * (SOLV_H - 1)));
          const sx = Math.min(SOLV_W - 1, Math.round((x / (uv.W - 1)) * (SOLV_W - 1)));
          const idxS = sy * SOLV_W + sx;
          const conf = sv.conf[idxS];
          if (conf >= st.p30) {
            const wx = sv.worldPtsGl[3 * idxS], wy = sv.worldPtsGl[3 * idxS + 1], wz = sv.worldPtsGl[3 * idxS + 2];
            if (Number.isFinite(wx) && Number.isFinite(wy) && Number.isFinite(wz)) {
              const wNorm = Math.max(0.15, Math.min(1.0, (conf - st.p10) / confSpan));
              srcCorresp.push(uv.ptsCamGltf[3 * pIdx], uv.ptsCamGltf[3 * pIdx + 1], uv.ptsCamGltf[3 * pIdx + 2]);
              dstCorresp.push(wx, wy, wz);
              wCorresp.push(wNorm);
            }
          }
        }
        pIdx++;
      }
    }
    const simA = solveRobustUmeyamaSim3(srcCorresp, dstCorresp, wCorresp, [0.05, 50.0]);
    simAs.push(simA);
    initScales.push(simA.scale);
  }

  // Global scale lock: meters per Solv3R unit
  const globalMetricScale = 1.0 / Math.max(medianOf(initScales), 1e-4);

  // Stage B -> C cross-view anchor alignment in unified metric space
  let anchorPts = [];
  let hash = null;
  let sceneSpan = 4.0;
  let ovRad = 0.6;
  const GH = 18, GW = 24;

  const allPositions = [], allColors = [], allNormalColors = [];
  const dAList = [], dBList = [], dCList = [];

  for (let s = 0; s < S; s++) {
    const uv = unprojViews[s];
    const simA = simAs[s];
    const sM = simA.scale * globalMetricScale;
    const tM = [simA.t[0] * globalMetricScale, simA.t[1] * globalMetricScale, simA.t[2] * globalMetricScale];
    let Rcur = simA.R;

    const nTotal = uv.ptsCamGltf.length / 3;
    const subPos = [];
    const subUvs = [];
    const subNrm = uv.normalsCamGltf ? [] : null;
    for (let i = 0; i < nTotal; i += cloudStride) {
      const px = uv.ptsCamGltf[3 * i], py = uv.ptsCamGltf[3 * i + 1], pz = uv.ptsCamGltf[3 * i + 2];
      subPos.push(
        sM * (Rcur[0][0] * px + Rcur[0][1] * py + Rcur[0][2] * pz) + tM[0],
        sM * (Rcur[1][0] * px + Rcur[1][1] * py + Rcur[1][2] * pz) + tM[1],
        sM * (Rcur[2][0] * px + Rcur[2][1] * py + Rcur[2][2] * pz) + tM[2]
      );
      subUvs.push(uv.uvs[2 * i], uv.uvs[2 * i + 1]);
      allColors.push(uv.cols[3 * i], uv.cols[3 * i + 1], uv.cols[3 * i + 2]);
      if (subNrm) {
        const nx = uv.normalsCamGltf[3 * i], ny = uv.normalsCamGltf[3 * i + 1], nz = uv.normalsCamGltf[3 * i + 2];
        subNrm.push(
          Rcur[0][0] * nx + Rcur[0][1] * ny + Rcur[0][2] * nz,
          Rcur[1][0] * nx + Rcur[1][1] * ny + Rcur[1][2] * nz,
          Rcur[2][0] * nx + Rcur[2][1] * ny + Rcur[2][2] * nz
        );
      }
    }

    const posCur = new Float32Array(subPos);
    const nSub = posCur.length / 3;
    const evalStride = Math.max(1, Math.floor(nSub / 2200));

    if (s === 0) {
      const aStride = Math.max(1, Math.floor(nSub / 4500));
      for (let i = 0; i < nSub; i += aStride) {
        anchorPts.push(posCur[3 * i], posCur[3 * i + 1], posCur[3 * i + 2]);
      }
      // Estimate 90th-percentile scene radius around median
      const xs = [], ys = [], zs = [];
      for (let i = 0; i < anchorPts.length / 3; i++) {
        xs.push(anchorPts[3 * i]); ys.push(anchorPts[3 * i + 1]); zs.push(anchorPts[3 * i + 2]);
      }
      const mx = medianOf(xs), my = medianOf(ys), mz = medianOf(zs);
      const rads = [];
      for (let i = 0; i < anchorPts.length / 3; i++) {
        rads.push(Math.hypot(anchorPts[3 * i] - mx, anchorPts[3 * i + 1] - my, anchorPts[3 * i + 2] - mz));
      }
      sceneSpan = Math.max(1.5, percentileOf(rads, 90));
      ovRad = Math.max(0.14 * sceneSpan, 0.35);
      hash = new SpatialHash3D(new Float32Array(anchorPts), ovRad);
    } else {
      const measureErr = (arr, maxR) => {
        const inlD = [];
        const allD = [];
        for (let i = 0; i < nSub; i += evalStride) {
          const nn = hash.nearest(arr[3 * i], arr[3 * i + 1], arr[3 * i + 2], maxR * 1.8);
          if (nn.idx >= 0) {
            allD.push(nn.dist);
            if (nn.dist < maxR) inlD.push(nn.dist);
          }
        }
        const chosen = inlD.length >= 20 ? inlD : allD;
        return chosen.length ? medianOf(chosen) * 100.0 : ovRad * 100.0;
      };

      const dACm = measureErr(posCur, ovRad);
      dAList.push(dACm);

      // Stage B: 6-iteration Huber IRLS Sim(3) against accumulated anchor tree
      for (const mult of [1.8, 1.4, 1.15, 0.95, 0.80, 0.65]) {
        const radCur = ovRad * mult;
        const srcB = [], dstB = [], wB = [];
        for (let i = 0; i < nSub; i += evalStride) {
          const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
          const nn = hash.nearest(px, py, pz, radCur);
          if (nn.idx >= 0 && nn.dist < radCur) {
            srcB.push(px, py, pz);
            dstB.push(hash.pts[3 * nn.idx], hash.pts[3 * nn.idx + 1], hash.pts[3 * nn.idx + 2]);
            wB.push(1.0 / Math.sqrt(1.0 + Math.pow(nn.dist / (0.35 * radCur), 2)));
          }
        }
        if (wB.length >= 60) {
          const su = solveWeightedUmeyamaSim3(srcB, dstB, wB, [0.70, 1.45]);
          for (let i = 0; i < nSub; i++) {
            const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
            posCur[3 * i] = su.scale * (su.R[0][0] * px + su.R[0][1] * py + su.R[0][2] * pz) + su.t[0];
            posCur[3 * i + 1] = su.scale * (su.R[1][0] * px + su.R[1][1] * py + su.R[1][2] * pz) + su.t[1];
            posCur[3 * i + 2] = su.scale * (su.R[2][0] * px + su.R[2][1] * py + su.R[2][2] * pz) + su.t[2];
          }
          if (subNrm) {
            for (let i = 0; i < nSub; i++) {
              const nx = subNrm[3 * i], ny = subNrm[3 * i + 1], nz = subNrm[3 * i + 2];
              subNrm[3 * i] = su.R[0][0] * nx + su.R[0][1] * ny + su.R[0][2] * nz;
              subNrm[3 * i + 1] = su.R[1][0] * nx + su.R[1][1] * ny + su.R[1][2] * nz;
              subNrm[3 * i + 2] = su.R[2][0] * nx + su.R[2][1] * ny + su.R[2][2] * nz;
            }
          }
        }
      }
      const dBCm = measureErr(posCur, ovRad);
      dBList.push(dBCm);

      // Stage C: 18x24 Smooth Control-Grid Warp toward anchor nearest neighbors
      const gridD = new Float32Array(GH * GW * 3);
      const gridW = new Float32Array(GH * GW);
      const warpStride = Math.max(1, Math.floor(nSub / 8000));
      const radC = ovRad * 1.15;
      for (let i = 0; i < nSub; i += warpStride) {
        const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
        const nn = hash.nearest(px, py, pz, radC);
        if (nn.idx >= 0 && nn.dist < radC) {
          const w = 1.0 / Math.sqrt(1.0 + Math.pow(nn.dist / (0.35 * ovRad), 2));
          const gx = Math.min(GW - 1, Math.max(0, Math.round(subUvs[2 * i] * (GW - 1))));
          const gy = Math.min(GH - 1, Math.max(0, Math.round(subUvs[2 * i + 1] * (GH - 1))));
          const cell = gy * GW + gx;
          gridD[3 * cell] += (hash.pts[3 * nn.idx] - px) * w;
          gridD[3 * cell + 1] += (hash.pts[3 * nn.idx + 1] - py) * w;
          gridD[3 * cell + 2] += (hash.pts[3 * nn.idx + 2] - pz) * w;
          gridW[cell] += w;
        }
      }
      const smoothD = smoothWarpGrid(gridD, gridW, GH, GW, 1.35, 2);
      for (let i = 0; i < nSub; i++) {
        const [wx, wy, wz] = sampleGridWarp(smoothD, GH, GW, subUvs[2 * i], subUvs[2 * i + 1]);
        posCur[3 * i] += wx;
        posCur[3 * i + 1] += wy;
        posCur[3 * i + 2] += wz;
      }

      const dCCm = measureErr(posCur, ovRad);
      dCList.push(dCCm);

      // Expand anchor cloud with this registered view
      if (s < S - 1) {
        const addStride = Math.max(1, Math.floor(nSub / 1800));
        for (let i = 0; i < nSub; i += addStride) {
          anchorPts.push(posCur[3 * i], posCur[3 * i + 1], posCur[3 * i + 2]);
        }
        hash = new SpatialHash3D(new Float32Array(anchorPts), ovRad);
      }
    }

    for (let i = 0; i < nSub; i++) {
      allPositions.push(posCur[3 * i], posCur[3 * i + 1], posCur[3 * i + 2]);
      if (subNrm) {
        const nx = subNrm[3 * i], ny = subNrm[3 * i + 1], nz = subNrm[3 * i + 2];
        const nnrm = Math.hypot(nx, ny, nz) || 1.0;
        allNormalColors.push((nx / nnrm) * 0.5 + 0.5, (ny / nnrm) * 0.5 + 0.5, (nz / nnrm) * 0.5 + 0.5);
      }
    }
  }

  return {
    positions: new Float32Array(allPositions),
    colors: new Float32Array(allColors),
    normalColors: allNormalColors.length ? new Float32Array(allNormalColors) : null,
    globalMetricScale,
    initSim3Scales: initScales.map((v) => Number(v.toFixed(4))),
    stageAMedianCm: dAList.length ? medianOf(dAList) : 0,
    stageBMedianCm: dBList.length ? medianOf(dBList) : 0,
    stageCMedianCm: dCList.length ? medianOf(dCList) : 0,
  };
}

function buildPointCloudObject(positions, colors, size = 0.032) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.computeBoundingSphere();
  const mat = new THREE.PointsMaterial({ size, vertexColors: true, sizeAttenuation: true });
  return new THREE.Points(geom, mat);
}

function addCameraFrustumToGroup(group, R_gl, t_gl, colorHex, scaleFrac = 0.22) {
  const m = new THREE.Matrix4().set(
    R_gl[0][0], R_gl[0][1], R_gl[0][2], 0,
    R_gl[1][0], R_gl[1][1], R_gl[1][2], 0,
    R_gl[2][0], R_gl[2][1], R_gl[2][2], 0,
    0, 0, 0, 1
  );
  const w = 0.72 * scaleFrac, h = 0.54 * scaleFrac, f = 1.2 * scaleFrac;
  const corners = [
    new THREE.Vector3(-w, h, -f),
    new THREE.Vector3(w, h, -f),
    new THREE.Vector3(w, -h, -f),
    new THREE.Vector3(-w, -h, -f),
  ];
  const o = new THREE.Vector3(t_gl[0], t_gl[1], t_gl[2]);
  const worldC = corners.map((c) => c.clone().applyMatrix4(m).add(o));
  const pts = [];
  for (let i = 0; i < 4; i++) {
    pts.push(o, worldC[i], worldC[i], worldC[(i + 1) % 4]);
  }
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  group.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: colorHex })));
}

function fitCameraToCloud(positions) {
  const n = positions.length / 3;
  if (!n) return;
  let sx = 0, sy = 0, sz = 0, cnt = 0;
  for (let i = 0; i < positions.length; i += 30) {
    sx += positions[i]; sy += positions[i + 1]; sz += positions[i + 2];
    cnt++;
  }
  const cx = sx / cnt, cy = sy / cnt, cz = sz / cnt;
  let rSum = 0;
  for (let i = 0; i < positions.length; i += 30) {
    rSum += Math.hypot(positions[i] - cx, positions[i + 1] - cy, positions[i + 2] - cz);
  }
  const span = Math.max(1.5, (rSum / cnt) * 2.2);
  controls.target.set(cx, cy, cz);
  camera.position.set(cx + span * 0.55, cy + span * 0.35, cz + span * 0.95);
  controls.update();
}

function setActiveCloudMode(mode) {
  activeViewMode = mode;
  cloudGroupMoge.visible = mode === "moge";
  cloudGroupColmapMoge.visible = mode === "colmapMoge";
  cloudGroupMogeNormals.visible = mode === "mogeNormals";
  cloudGroupMoge3.visible = mode === "moge3";
  cloudGroupColmapMoge3.visible = mode === "colmapMoge3";
  cloudGroupMoge3Normals.visible = mode === "moge3Normals";
  cloudGroupDp2.visible = mode === "dp2";
  cloudGroupSolv.visible = mode === "solv";

  modeMogeBtn.classList.toggle("active", mode === "moge");
  modeColmapMogeBtn.classList.toggle("active", mode === "colmapMoge");
  modeMogeNormalsBtn.classList.toggle("active", mode === "mogeNormals");
  modeMoge3Btn.classList.toggle("active", mode === "moge3");
  modeColmapMoge3Btn.classList.toggle("active", mode === "colmapMoge3");
  modeMoge3NormalsBtn.classList.toggle("active", mode === "moge3Normals");
  modeDp2Btn.classList.toggle("active", mode === "dp2");
  modeSolvBtn.classList.toggle("active", mode === "solv");
  if (exportPlyBtn) exportPlyBtn.disabled = !cloudDataByMode[mode];

  if (viewHudLabels[mode]) viewportHud.textContent = viewHudLabels[mode];
}

function evaluateSolv3rVsColmap(solvViews, colmapGt) {
  const S = solvViews.length;
  const solvCamFlat = [], gtCamFlat = [], wCams = [];
  const RsolvCvList = [], RgtCvList = [], gtPosGl = [];
  for (let s = 0; s < S; s++) {
    const ext = solvViews[s].extri;
    solvCamFlat.push(ext.t_gl[0], ext.t_gl[1], ext.t_gl[2]);
    RsolvCvList.push(ext.R_cv);

    const c2wCv = colmapGt.views[s].c2w_opencv;
    const RgtCv = [
      [c2wCv[0][0], c2wCv[0][1], c2wCv[0][2]],
      [c2wCv[1][0], c2wCv[1][1], c2wCv[1][2]],
      [c2wCv[2][0], c2wCv[2][1], c2wCv[2][2]],
    ];
    const tgtCv = [c2wCv[0][3], c2wCv[1][3], c2wCv[2][3]];
    const { t_gl: tgtGl } = c2wCvToGltf3x3(RgtCv, tgtCv);
    RgtCvList.push(RgtCv);
    gtPosGl.push(tgtGl);
    gtCamFlat.push(tgtGl[0], tgtGl[1], tgtGl[2]);
    wCams.push(1.0);
  }
  const simCol = solveWeightedUmeyamaSim3(solvCamFlat, gtCamFlat, wCams, [0.05, 50.0]);
  let sqSum = 0;
  for (let s = 0; s < S; s++) {
    const sx = solvCamFlat[3 * s], sy = solvCamFlat[3 * s + 1], sz = solvCamFlat[3 * s + 2];
    const px = simCol.scale * (simCol.R[0][0] * sx + simCol.R[0][1] * sy + simCol.R[0][2] * sz) + simCol.t[0];
    const py = simCol.scale * (simCol.R[1][0] * sx + simCol.R[1][1] * sy + simCol.R[1][2] * sz) + simCol.t[1];
    const pz = simCol.scale * (simCol.R[2][0] * sx + simCol.R[2][1] * sy + simCol.R[2][2] * sz) + simCol.t[2];
    const dx = px - gtCamFlat[3 * s], dy = py - gtCamFlat[3 * s + 1], dz = pz - gtCamFlat[3 * s + 2];
    sqSum += dx * dx + dy * dy + dz * dz;
  }
  const ateRmse = Math.sqrt(sqSum / S);
  const atePct = (ateRmse / colmapGt.colmap_span_units) * 100.0;

  const rotErrs = [];
  for (let i = 0; i < S; i++) {
    for (let j = i + 1; j < S; j++) {
      const dR1 = mulMat3(transpose3(RsolvCvList[i]), RsolvCvList[j]);
      const dR2 = mulMat3(transpose3(RgtCvList[i]), RgtCvList[j]);
      const diff = mulMat3(transpose3(dR1), dR2);
      const tr = diff[0][0] + diff[1][1] + diff[2][2];
      const cosA = Math.max(-1.0, Math.min(1.0, 0.5 * (tr - 1.0)));
      rotErrs.push((Math.acos(cosA) * 180.0) / Math.PI);
    }
  }

  // Inverse Sim(3): maps COLMAP GT coords -> Viewer metric Solv3R coords
  const invScale = 1.0 / Math.max(simCol.scale, 1e-6);
  const invR = transpose3(simCol.R);
  const invT = [
    -invScale * (invR[0][0] * simCol.t[0] + invR[0][1] * simCol.t[1] + invR[0][2] * simCol.t[2]),
    -invScale * (invR[1][0] * simCol.t[0] + invR[1][1] * simCol.t[1] + invR[1][2] * simCol.t[2]),
    -invScale * (invR[2][0] * simCol.t[0] + invR[2][1] * simCol.t[1] + invR[2][2] * simCol.t[2]),
  ];

  return {
    simCol,
    invSim: { scale: invScale, R: invR, t: invT },
    ateRmseU: ateRmse,
    atePctSpan: atePct,
    rotMedDeg: medianOf(rotErrs),
    rotMaxDeg: Math.max(...rotErrs),
  };
}

function buildColmapMogeAndSfm(mogeUnprojViews, colmapGt, evalCol, cloudStride = 3, addFrustums = true) {
  const S = mogeUnprojViews.length;
  const sfm = colmapGt.sparse_sfm_points;
  const nSfm = sfm.count;
  const invSim = evalCol.invSim;

  // Map COLMAP Sparse SfM cloud into Viewer metric space
  const sfmPosV = new Float32Array(nSfm * 3);
  const sfmCol = new Float32Array(nSfm * 3);
  const ratios = [];

  for (let i = 0; i < nSfm; i++) {
    const gx = sfm.xyz[3 * i], gy = sfm.xyz[3 * i + 1], gz = sfm.xyz[3 * i + 2];
    sfmPosV[3 * i] = invSim.scale * (invSim.R[0][0] * gx + invSim.R[0][1] * gy + invSim.R[0][2] * gz) + invSim.t[0];
    sfmPosV[3 * i + 1] = invSim.scale * (invSim.R[1][0] * gx + invSim.R[1][1] * gy + invSim.R[1][2] * gz) + invSim.t[1];
    sfmPosV[3 * i + 2] = invSim.scale * (invSim.R[2][0] * gx + invSim.R[2][1] * gy + invSim.R[2][2] * gz) + invSim.t[2];
    // Accentuated dark emerald tint so COLMAP sparse tracks pop visually if toggled on
    sfmCol[3 * i] = 0.05; sfmCol[3 * i + 1] = 0.72; sfmCol[3 * i + 2] = 0.45;
  }

  // Calibrate single global COLMAP-units-per-MoGe-meter scale via exact SfM Z-reprojection across all 4 views
  for (let s = 0; s < S; s++) {
    const v = colmapGt.views[s];
    const uv = mogeUnprojViews[s];
    const c2wCv = v.c2w_opencv;
    const RcvT = [
      [c2wCv[0][0], c2wCv[1][0], c2wCv[2][0]],
      [c2wCv[0][1], c2wCv[1][1], c2wCv[2][1]],
      [c2wCv[0][2], c2wCv[1][2], c2wCv[2][2]],
    ];
    const tcv = [c2wCv[0][3], c2wCv[1][3], c2wCv[2][3]];
    for (let i = 0; i < nSfm; i++) {
      // glTF -> OpenCV world
      const dx = sfm.xyz[3 * i] - tcv[0];
      const dy = -sfm.xyz[3 * i + 1] - tcv[1];
      const dz = -sfm.xyz[3 * i + 2] - tcv[2];
      const xc = RcvT[0][0] * dx + RcvT[0][1] * dy + RcvT[0][2] * dz;
      const yc = RcvT[1][0] * dx + RcvT[1][1] * dy + RcvT[1][2] * dz;
      const zc = RcvT[2][0] * dx + RcvT[2][1] * dy + RcvT[2][2] * dz;
      if (zc <= 0.2) continue;
      const px = Math.round(v.fx_640 * (xc / zc) + v.cx_640);
      const py = Math.round(v.fy_640 * (yc / zc) + v.cy_640);
      if (px >= 0 && px < MOGE_OUT_W && py >= 0 && py < MOGE_OUT_H) {
        const idx = py * MOGE_OUT_W + px;
        if (uv.validMask[idx] && uv.depthSafe[idx] > 0.1) {
          ratios.push(zc / uv.depthSafe[idx]);
        }
      }
    }
  }
  const colmapPerMogeM = ratios.length >= 20 ? medianOf(ratios) : evalCol.simCol.scale;

  // Place MoGe-2 camera-space clouds at exact COLMAP GT poses and transform into Viewer frame via invSim
  const colMogePosAll = [], colMogeColAll = [];
  for (let s = 0; s < S; s++) {
    const v = colmapGt.views[s];
    const c2wCv = v.c2w_opencv;
    const R_cv = [
      [c2wCv[0][0], c2wCv[0][1], c2wCv[0][2]],
      [c2wCv[1][0], c2wCv[1][1], c2wCv[1][2]],
      [c2wCv[2][0], c2wCv[2][1], c2wCv[2][2]],
    ];
    const t_cv = [c2wCv[0][3], c2wCv[1][3], c2wCv[2][3]];
    const { R_gl: R_col_gl, t_gl: t_col_gl } = c2wCvToGltf3x3(R_cv, t_cv);

    // Transform COLMAP camera pose into Viewer metric space
    const R_v = mulMat3(invSim.R, R_col_gl);
    const t_v = [
      invSim.scale * (invSim.R[0][0] * t_col_gl[0] + invSim.R[0][1] * t_col_gl[1] + invSim.R[0][2] * t_col_gl[2]) + invSim.t[0],
      invSim.scale * (invSim.R[1][0] * t_col_gl[0] + invSim.R[1][1] * t_col_gl[1] + invSim.R[1][2] * t_col_gl[2]) + invSim.t[1],
      invSim.scale * (invSim.R[2][0] * t_col_gl[0] + invSim.R[2][1] * t_col_gl[1] + invSim.R[2][2] * t_col_gl[2]) + invSim.t[2],
    ];
    if (addFrustums) {
      addCameraFrustumToGroup(colmapOverlayGroup, R_v, t_v, 0x10b981, 0.25);
    }

    const scViewer = colmapPerMogeM * invSim.scale;
    const uv = mogeUnprojViews[s];
    const nPts = uv.ptsCamGltf.length / 3;
    for (let i = 0; i < nPts; i += cloudStride) {
      const px = uv.ptsCamGltf[3 * i], py = uv.ptsCamGltf[3 * i + 1], pz = uv.ptsCamGltf[3 * i + 2];
      colMogePosAll.push(
        scViewer * (R_v[0][0] * px + R_v[0][1] * py + R_v[0][2] * pz) + t_v[0],
        scViewer * (R_v[1][0] * px + R_v[1][1] * py + R_v[1][2] * pz) + t_v[1],
        scViewer * (R_v[2][0] * px + R_v[2][1] * py + R_v[2][2] * pz) + t_v[2]
      );
      colMogeColAll.push(uv.cols[3 * i], uv.cols[3 * i + 1], uv.cols[3 * i + 2]);
    }
  }

  return {
    sfmPosV,
    sfmCol,
    colMogePos: new Float32Array(colMogePosAll),
    colMogeCol: new Float32Array(colMogeColAll),
    colmapPerMogeM,
  };
}

function measureCloudToSfmMedianCm(cloudPos, sfmPosV) {
  const nC = cloudPos.length / 3;
  const step = Math.max(1, Math.floor(nC / 20000));
  const sub = [];
  for (let i = 0; i < nC; i += step) {
    sub.push(cloudPos[3 * i], cloudPos[3 * i + 1], cloudPos[3 * i + 2]);
  }
  const hash = new SpatialHash3D(new Float32Array(sub), 0.75);
  const inlD = [];
  const allD = [];
  const nS = sfmPosV.length / 3;
  for (let i = 0; i < nS; i += 2) {
    const nn = hash.nearest(sfmPosV[3 * i], sfmPosV[3 * i + 1], sfmPosV[3 * i + 2], 1.5);
    if (nn.idx >= 0) {
      allD.push(nn.dist);
      if (nn.dist < 0.75) inlD.push(nn.dist);
    }
  }
  const chosen = inlD.length >= 100 ? inlD : allD;
  return chosen.length ? medianOf(chosen) * 100.0 : 999.0;
}

function createWorkerClient(workerRelPath, fallbackStatus) {
  const worker = new Worker(new URL(workerRelPath, import.meta.url), { type: "module" });
  let nextId = 1;
  const pending = new Map();

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "progress") {
      if (msg.stage === "download") {
        updateDownloadProgress(msg.detail, msg.loaded, msg.total, msg.cached);
      } else {
        setStatus(msg.detail || fallbackStatus, "");
      }
      return;
    }
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.ok) p.resolve(msg.result);
    else p.reject(new Error(msg.error || `${fallbackStatus} failed`));
  };

  worker.onerror = (err) => {
    const msg = err?.message || `Uncaught error in ${workerRelPath}`;
    for (const p of pending.values()) p.reject(new Error(msg));
    pending.clear();
  };

  const call = (cmd, payload, transfer = []) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, cmd, payload }, transfer);
    });

  return { worker, call, terminate: () => worker.terminate() };
}

async function runSolv3rInLiteRtWorker(frameInputs, tokensMeta, modelOpts) {
  const modelUrls = {
    solv3r_encoder_litert: resolveModelUrl("solv3r_encoder_litert", modelOpts),
    solv3r_step_litert: resolveModelUrl("solv3r_step_litert", modelOpts),
    solv3r_decoder_litert: resolveModelUrl("solv3r_decoder_litert", modelOpts),
  };
  const framesNhwc = frameInputs.map((f) => new Float32Array(f.solvNhwc));
  const transfers = framesNhwc.map((a) => a.buffer);
  const rpc = createWorkerClient("./workers/solv3r_moge2_litert_worker.js", "Running Solv3R LiteRT Worker...");
  try {
    setStatus("Running Solv3R LiteRT Worker...", "");
    const res = await rpc.call("run_solv3r", {
      framesNhwc,
      tokensMeta,
      modelUrls,
      numCalls: SOLV_CALLS,
    }, transfers);
    const solvViews = res.views.map((v) => ({
      depth: v.depth,
      conf: v.conf,
      poseEnc: v.poseEnc,
      extri: poseEncToExtriIntriJs(v.poseEnc, SOLV_H, SOLV_W),
      worldPtsGl: unprojectSolv3rGltfJs(v.depth, v.poseEnc, SOLV_H, SOLV_W),
    }));
    return {
      solvViews,
      callDeltas: res.callDeltas,
      msSolvEnc: res.timingsMs.encode,
      msSolvStep: res.timingsMs.calls,
      msSolvDec: res.timingsMs.decode,
      executionMode: res.executionMode,
    };
  } finally {
    rpc.terminate();
  }
}

async function runMoGe2InLiteRtWorker(frameInputs, modelOpts) {
  const modelUrls = {
    moge2_vits_litert: resolveModelUrl("moge2_vits_litert", modelOpts),
  };
  const framesNhwc = frameInputs.map((f) => new Float32Array(f.mogeInNhwc));
  const transfers = framesNhwc.map((a) => a.buffer);
  const rpc = createWorkerClient("./workers/solv3r_moge2_litert_worker.js", "Running MoGe-2 LiteRT Worker...");
  try {
    setStatus("Running MoGe-2 LiteRT Worker...", "");
    return await rpc.call("run_moge2", { framesNhwc, modelUrls }, transfers);
  } finally {
    rpc.terminate();
  }
}

async function runMoGe3InWorker(frameInputs, modelOpts) {
  const modelUrls = {
    s0: resolveModelUrl("moge3_s0", modelOpts),
    s1: resolveModelUrl("moge3_s1", modelOpts),
    s2: resolveModelUrl("moge3_s2", modelOpts),
    s3: resolveModelUrl("moge3_s3", modelOpts),
    stage2: resolveModelUrl("moge3_stage2", modelOpts),
  };

  async function executeWithMode(executionMode) {
    const rpc = createWorkerClient("./workers/moge3_litert_worker.js", "Running MoGe-3 Worker...");
    try {
      setStatus(`Initializing MoGe-3 Worker (${executionMode})...`, "");
      await rpc.call("init", { executionMode, modelUrls });
      const outputs = [];
      const perViewMs = [];
      const t0 = performance.now();
      for (let s = 0; s < frameInputs.length; s++) {
        setStatus(`Running MoGe-3 Hybrid View ${s + 1}/${frameInputs.length} (${executionMode})...`, "");
        const xNhwc = new Float32Array(frameInputs[s].mogeInNhwc);
        const rgb480Nhwc = new Float32Array(frameInputs[s].mogeRgb480Nhwc);
        const res = await rpc.call(
          "infer_frame",
          { xNhwc, rgb480Nhwc },
          [xNhwc.buffer, rgb480Nhwc.buffer]
        );
        perViewMs.push(res.inferMs);
        const affinePts = rawCoordAndDeltaToAffinePoints(res.rawCoord, res.deltaLogz, MOGE_OUT_H, MOGE_OUT_W);
        outputs.push({
          points: affinePts,
          normal: res.normal,
          mask: res.mask,
          metricScale: res.metricScale,
          inferMs: res.inferMs,
        });
      }
      const totalMs = Number((performance.now() - t0).toFixed(1));
      try {
        await rpc.call("dispose", {});
      } catch (_) {}
      return { outputs, totalMs, perViewMs, executionMode };
    } finally {
      rpc.terminate();
    }
  }

  try {
    return await executeWithMode("coresident");
  } catch (err) {
    const msg = err ? (err.message || String(err)) : "coresident_failed";
    log(`[WARN] MoGe-3 coresident worker aborted (${msg}); respawning fresh worker in streaming mode...`);
    return await executeWithMode("streaming");
  }
}

async function runPipeline(imageUrls, isDefaultSample = true, overrideOpts = {}) {
  runBtn.disabled = true;
  window.__prototypeDone = false;
  window.__prototypeError = null;
  const tStart = performance.now();
  const urlParams = new URLSearchParams(window.location.search);
  const urlMode =
    overrideOpts.mode ||
    urlParams.get("mode") ||
    pipelineModeSelect?.value ||
    "both";
  const activeBackendRaw =
    overrideOpts.backend ||
    urlParams.get("backend") ||
    backendSelect?.value ||
    "onnx";
  const activeBackend = activeBackendRaw === "litert" ? "litert" : "onnx";
  if (backendSelect) {
    backendSelect.value = activeBackend;
  }
  if (pipelineModeSelect && ["all", "both", "moge2", "moge3"].includes(urlMode)) {
    pipelineModeSelect.value = urlMode;
  }
  if (overrideOpts.modelSource && modelSourceSelect) {
    modelSourceSelect.value = overrideOpts.modelSource;
  }
  if (overrideOpts.hfRepo && hfRepoInput) {
    hfRepoInput.value = normalizeHfRepo(overrideOpts.hfRepo);
  }

  const modelOpts = currentModelOptions();
  const runMoge2 = urlMode !== "moge3";
  const runMoge3 = urlMode === "moge3" || urlMode === "all";
  const runDp2 = urlMode === "both" || urlMode === "all";

  try {
    setStatus("Probing WebGPU...", "");
    const adapter = await probeWebGPUAdapter();
    if (!adapter.available) throw new Error(`No WebGPU adapter available: ${adapter.reason}`);
    adapterBadge.textContent = `WebGPU: ${adapter.vendor} | ${adapter.device} (${adapter.has_f16 ? "f16" : "no-f16"})`;
    adapterBadge.className = "badge ok";
    log(`Adapter OK: vendor=${adapter.vendor}, arch=${adapter.architecture}, device=${adapter.device} | backend=${activeBackend} | source=${modelOpts.source}`);

    setStatus("Loading models & tokens...", "");
    const [tokensMeta, refChecksums, colmapGt] = await Promise.all([
      fetchJsonCached("solv3r_tokens", modelOpts),
      fetchJsonCachedOptional("solv3r_ref_checksums", modelOpts),
      isDefaultSample ? fetchJsonOptional("./sample_frames/colmap_gt_4views.json") : Promise.resolve(null),
    ]);
    SOLV_H = tokensMeta.H || 378;
    SOLV_W = tokensMeta.W || 504;

    framesGrid.innerHTML = "";
    framesGrid.style.gridTemplateColumns = runMoge2 && runMoge3 ? "repeat(4, 1fr)" : "repeat(3, 1fr)";
    const frameInputs = [];
    const mogeNormCanvases = [], mogeDepthCanvases = [], moge3DepthCanvases = [];
    for (let k = 0; k < imageUrls.length; k++) {
      const img = await loadImageElement(imageUrls[k]);
      frameInputs.push(imageToTensors(img));

      const tileRgb = document.createElement("div");
      tileRgb.className = "frame-tile";
      tileRgb.innerHTML = `<img src="${imageUrls[k]}" /><span class="frame-cap">V0${k} RGB</span>`;
      framesGrid.appendChild(tileRgb);

      const tileNorm = document.createElement("div");
      tileNorm.className = "frame-tile";
      const cvN = document.createElement("canvas");
      tileNorm.appendChild(cvN);
      const capN = document.createElement("span");
      capN.className = "frame-cap"; capN.textContent = `V0${k} Norm`;
      tileNorm.appendChild(capN);
      framesGrid.appendChild(tileNorm);
      mogeNormCanvases.push(cvN);

      if (runMoge2) {
        const tileDep = document.createElement("div");
        tileDep.className = "frame-tile";
        const cvD = document.createElement("canvas");
        tileDep.appendChild(cvD);
        const capD = document.createElement("span");
        capD.className = "frame-cap"; capD.textContent = `V0${k} MoGe-2`;
        tileDep.appendChild(capD);
        framesGrid.appendChild(tileDep);
        mogeDepthCanvases.push(cvD);
      }
      if (runMoge3) {
        const tileDep3 = document.createElement("div");
        tileDep3.className = "frame-tile";
        const cvD3 = document.createElement("canvas");
        tileDep3.appendChild(cvD3);
        const capD3 = document.createElement("span");
        capD3.className = "frame-cap"; capD3.textContent = `V0${k} MoGe-3`;
        tileDep3.appendChild(capD3);
        framesGrid.appendChild(tileDep3);
        moge3DepthCanvases.push(cvD3);
      }
    }

    const S = frameInputs.length;
    const N_TOKENS = tokensMeta.n_tokens, N_PATCHES = tokensMeta.n_patches, DIM = tokensMeta.embed_dim;
    const sessionsSummary = {};
    const sessionErrors = {};

    let sFov = null, sDp2 = null, sMoge = null;
    let msSolvEnc = 0, msSolvStep = 0, msSolvDec = 0, msSolvTotal = 0;
    let callDeltas = [];
    let solvViews = [];

    if (activeBackend === "litert") {
      const sLitRes = await runSolv3rInLiteRtWorker(frameInputs, tokensMeta, modelOpts);
      solvViews = sLitRes.solvViews;
      callDeltas = sLitRes.callDeltas;
      msSolvEnc = sLitRes.msSolvEnc;
      msSolvStep = sLitRes.msSolvStep;
      msSolvDec = sLitRes.msSolvDec;
      msSolvTotal = msSolvEnc + msSolvStep + msSolvDec;
      sessionsSummary.solv3r_litert = sLitRes.executionMode;
      sessionErrors.solv3r_litert = null;
      log(`Solv3R LiteRT (${SOLV_CALLS} calls): enc=${msSolvEnc.toFixed(0)}ms, loop=${msSolvStep.toFixed(0)}ms, dec=${msSolvDec.toFixed(0)}ms (Δz: ${callDeltas[0]}->${callDeltas[callDeltas.length - 1]})`);
    } else {
      const sEnc = await createWebGpuSession("solv3r_encoder", resolveModelUrl("solv3r_encoder", modelOpts));
      const sStep = await createWebGpuSession("solv3r_step", resolveModelUrl("solv3r_step", modelOpts));
      const sDec = await createWebGpuSession("solv3r_decoder", resolveModelUrl("solv3r_decoder", modelOpts));
      sessionsSummary.solv3r_encoder = sEnc.epUsed;
      sessionsSummary.solv3r_step = sStep.epUsed;
      sessionsSummary.solv3r_decoder = sDec.epUsed;
      sessionErrors.solv3r_encoder = sEnc.webgpuErr;
      sessionErrors.solv3r_step = sStep.webgpuErr;
      sessionErrors.solv3r_decoder = sDec.webgpuErr;

      if (runMoge2) {
        sMoge = await createWebGpuSession("moge2_vits", resolveModelUrl("moge2_vits", modelOpts));
        sessionsSummary.moge2_vits = sMoge.epUsed;
        sessionErrors.moge2_vits = sMoge.webgpuErr;
      }

      // Stage 1A: Solv3R Encode
      setStatus("Running Solv3R Encode...", "");
      const x0 = new Float32Array(S * N_TOKENS * DIM);
      const tEnc0 = performance.now();
      for (let s = 0; s < S; s++) {
        const inp = new ort.Tensor("float32", frameInputs[s].solvChw, [1, 3, SOLV_H, SOLV_W]);
        const out = await sEnc.session.run({ image: inp });
        const pf = out.patch_feats.data;
        const baseOff = s * N_TOKENS * DIM;
        const camTok = s === 0 ? tokensMeta.camera_token_ref : tokensMeta.camera_token_other;
        for (let c = 0; c < DIM; c++) x0[baseOff + c] = camTok[c];
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < DIM; c++) x0[baseOff + (1 + r) * DIM + c] = tokensMeta.register_token[r][c];
        }
        x0.set(pf.subarray(0, N_PATCHES * DIM), baseOff + 5 * DIM);
      }
      msSolvEnc = performance.now() - tEnc0;

      // Stage 1B: Solv3R 16 Looped Solver Steps
      setStatus(`Running Solv3R ${SOLV_CALLS} Calls...`, "");
      let zData = new Float32Array(x0);
      const x0Tensor = new ort.Tensor("float32", x0, [S, N_TOKENS, DIM]);
      const tStep0 = performance.now();
      for (let call = 1; call <= SOLV_CALLS; call++) {
        const zTensor = new ort.Tensor("float32", zData, [S, N_TOKENS, DIM]);
        const out = await sStep.session.run({ z: zTensor, x0: x0Tensor });
        const zNext = out.z_next.data;
        let sumSq = 0;
        for (let i = 0; i < zData.length; i++) {
          const d = zNext[i] - zData[i];
          sumSq += d * d;
        }
        callDeltas.push(Number(Math.sqrt(sumSq / zData.length).toFixed(4)));
        zData = Float32Array.from(zNext);
      }
      msSolvStep = performance.now() - tStep0;

      // Stage 1C: Solv3R Decode + Exact Pure-JS Pinhole Unprojection
      setStatus("Decoding Solv3R Pinhole Views...", "");
      const tDec0 = performance.now();
      for (let s = 0; s < S; s++) {
        const zSlice = Float32Array.from(zData.subarray(s * N_TOKENS * DIM, (s + 1) * N_TOKENS * DIM));
        const out = await sDec.session.run({ z_view: new ort.Tensor("float32", zSlice, [1, N_TOKENS, DIM]) });
        const depth = Float32Array.from(out.depth.data);
        const conf = Float32Array.from(out.depth_conf.data);
        const poseEnc = Array.from(out.pose_enc.data);
        const extri = poseEncToExtriIntriJs(poseEnc, SOLV_H, SOLV_W);
        const worldPtsGl = unprojectSolv3rGltfJs(depth, poseEnc, SOLV_H, SOLV_W);
        solvViews.push({ depth, conf, poseEnc, extri, worldPtsGl });
      }
      msSolvDec = performance.now() - tDec0;
      msSolvTotal = msSolvEnc + msSolvStep + msSolvDec;
      log(`Solv3R ONNX (${SOLV_CALLS} calls): enc=${msSolvEnc.toFixed(0)}ms, loop=${msSolvStep.toFixed(0)}ms, dec=${msSolvDec.toFixed(0)}ms (Δz: ${callDeltas[0]}->${callDeltas[callDeltas.length - 1]})`);
    }

    if (runDp2) {
      sFov = await createWebGpuSession("depthpro2s_fov", resolveModelUrl("depthpro2s_fov", modelOpts));
      sDp2 = await createWebGpuSession("depthpro2s_depth", resolveModelUrl("depthpro2s_depth", modelOpts));
      sessionsSummary.depthpro2s_fov = sFov.epUsed;
      sessionsSummary.depthpro2s_depth = sDp2.epUsed;
      sessionErrors.depthpro2s_fov = sFov.webgpuErr;
      sessionErrors.depthpro2s_depth = sDp2.webgpuErr;
    }

    // Check WebGPU vs CPU ONNX reference checksums!
    let parityReport = null;
    if (isDefaultSample && refChecksums && refChecksums.views && refChecksums.views.length === S) {
      let maxPoseErr = 0, maxDepthRelErr = 0, maxCenterErr = 0;
      for (let s = 0; s < S; s++) {
        const refV = refChecksums.views[s];
        const wV = solvViews[s];
        for (let k = 0; k < 9; k++) maxPoseErr = Math.max(maxPoseErr, Math.abs(wV.poseEnc[k] - refV.pose_enc[k]));
        const dMed = medianOf(wV.depth);
        maxDepthRelErr = Math.max(maxDepthRelErr, Math.abs(dMed - refV.depth_median) / Math.max(refV.depth_median, 1e-6));
        const xs = [], ys = [], zs = [];
        for (let i = 0; i < wV.worldPtsGl.length / 3; i += 4) {
          xs.push(wV.worldPtsGl[3 * i]); ys.push(wV.worldPtsGl[3 * i + 1]); zs.push(wV.worldPtsGl[3 * i + 2]);
        }
        const cErr = Math.hypot(
          medianOf(xs) - refV.unproj_center_gl[0],
          medianOf(ys) - refV.unproj_center_gl[1],
          medianOf(zs) - refV.unproj_center_gl[2]
        );
        maxCenterErr = Math.max(maxCenterErr, cErr);
      }
      parityReport = {
        pose_enc_max_abs_err: Number(maxPoseErr.toFixed(5)),
        depth_med_max_rel_err: Number(maxDepthRelErr.toFixed(5)),
        unproj_center_max_err: Number(maxCenterErr.toFixed(5)),
      };
      document.getElementById("mParity").textContent = `pose=${maxPoseErr.toFixed(4)} | dep=${(maxDepthRelErr * 100).toFixed(2)}%`;
      log(`WebGPU vs CPU Parity: pose_err=${maxPoseErr.toFixed(5)}, depth_rel=${(maxDepthRelErr * 100).toFixed(3)}%, center_err=${maxCenterErr.toFixed(5)}`);
    } else {
      document.getElementById("mParity").textContent = "Custom Images";
    }

    // Stage 2A: MoGe-2 ViT-S Normal (4x 560x420 -> 640x480)
    let msMoge = 0;
    const mogeOutputs = [];
    if (runMoge2) {
      if (activeBackend === "litert") {
        const m2Res = await runMoGe2InLiteRtWorker(frameInputs, modelOpts);
        msMoge = m2Res.totalMs;
        mogeOutputs.push(...m2Res.outputs);
        sessionsSummary.moge2_litert = m2Res.executionMode;
        sessionErrors.moge2_litert = null;
        log(`MoGe-2 ViT-S LiteRT Worker (4x ${MOGE_IN_W}x${MOGE_IN_H}): ${msMoge.toFixed(1)} ms`);
      } else {
        setStatus("Running MoGe-2 ViT-S (4 views)...", "");
        const tMoge0 = performance.now();
        for (let s = 0; s < S; s++) {
          const out = await sMoge.session.run({
            image: new ort.Tensor("float32", frameInputs[s].mogeInChw, [1, 3, MOGE_IN_H, MOGE_IN_W]),
          });
          mogeOutputs.push({
            points: Float32Array.from(out.points.data),
            normal: Float32Array.from(out.normal.data),
            mask: Float32Array.from(out.mask.data),
            metricScale: Number(out.metric_scale.data[0]),
          });
        }
        msMoge = performance.now() - tMoge0;
        log(`MoGe-2 ViT-S ONNX (4x ${MOGE_IN_W}x${MOGE_IN_H}): ${msMoge.toFixed(1)} ms`);
      }
    }

    // Stage 2A-bis: MoGe-3 Hybrid Sharded INT8 + Distilled S2 FP16 in Dedicated Web Worker
    let msMoge3 = 0;
    let moge3WorkerMeta = null;
    const moge3Outputs = [];
    if (runMoge3) {
      const m3Res = await runMoGe3InWorker(frameInputs, modelOpts);
      msMoge3 = m3Res.totalMs;
      moge3Outputs.push(...m3Res.outputs);
      moge3WorkerMeta = { executionMode: m3Res.executionMode, perViewMs: m3Res.perViewMs };
      sessionsSummary.moge3_litert = `webgpu-${m3Res.executionMode}`;
      sessionErrors.moge3_litert = null;
      log(`MoGe-3 Worker [${m3Res.executionMode}] (4x ${MOGE_IN_W}x${MOGE_IN_H}): ${msMoge3.toFixed(1)} ms`);
    }

    const nTotalSess = Object.keys(sessionsSummary).length;
    const nWebGpuSess = Object.values(sessionsSummary).filter((ep) => String(ep).startsWith("webgpu")).length;
    const allWebGpu = nWebGpuSess === nTotalSess;
    const backendLabel = activeBackend === "litert" ? "LiteRT-WebGPU" : "ONNX-WebGPU";
    document.getElementById("mEp").textContent = allWebGpu
      ? `${nWebGpuSess}/${nTotalSess} ${backendLabel}`
      : `${nWebGpuSess}/${nTotalSess} Mixed`;

    // Stage 2B: DepthPro2-S FOV (median across all 4 views) + Joint 4-View Depth
    let msDp2 = 0, vfovDegDp2 = 0, fPxDp2 = 0, invAllDp2 = null;
    if (runDp2) {
      setStatus("Running Depth Pro 2 S...", "");
      const tDp0 = performance.now();
      const vfovs = [];
      for (let s = 0; s < S; s++) {
        const fovOut = await sFov.session.run({
          image: new ort.Tensor("float32", frameInputs[s].dpChw, [1, 3, DP2_H, DP2_W]),
        });
        vfovs.push(Number(fovOut.fov_deg.data[1]));
      }
      vfovDegDp2 = medianOf(vfovs);
      fPxDp2 = (0.5 * DP2_H) / Math.tan((vfovDegDp2 * Math.PI) / 180 / 2.0);

      const nPixD = 3 * DP2_H * DP2_W;
      const clipData = new Float32Array(S * nPixD);
      for (let s = 0; s < S; s++) clipData.set(frameInputs[s].dpChw, s * nPixD);
      const dpOut = await sDp2.session.run({
        clip: new ort.Tensor("float32", clipData, [S, 3, DP2_H, DP2_W]),
      });
      invAllDp2 = Float32Array.from(dpOut.inverse_depth.data);
      msDp2 = performance.now() - tDp0;
      log(`DepthPro2-S FOV(med4)=${vfovDegDp2.toFixed(2)}° (f=${fPxDp2.toFixed(1)}px) + Depth: ${msDp2.toFixed(1)} ms`);
    }

    // Stage 3: Unprojection + Cross-View Stage A -> Stage B -> Stage C Alignment
    setStatus("Running Stage A->B->C Cross-View Alignment...", "");
    const tAlign0 = performance.now();
    cloudGroupMoge.clear();
    cloudGroupColmapMoge.clear();
    cloudGroupMogeNormals.clear();
    cloudGroupMoge3.clear();
    cloudGroupColmapMoge3.clear();
    cloudGroupMoge3Normals.clear();
    cloudGroupDp2.clear();
    cloudGroupSolv.clear();
    solvFrustumGroup.clear();
    colmapOverlayGroup.clear();
    cloudDataByMode = {};

    const mogeUnprojViews = [];
    const mogeFovX = [], mogeFovY = [], mogeShifts = [], mogeMetricScales = [];
    let mogeFusion = null;
    if (runMoge2) {
      for (let s = 0; s < S; s++) {
        const mo = mogeOutputs[s];
        renderNormalTile(mogeNormCanvases[s], mo.normal, mo.mask, MOGE_OUT_H, MOGE_OUT_W);
        const u = safeUnprojectMoGe2Gltf(mo.points, mo.normal, mo.mask, mo.metricScale, frameInputs[s].mogeRgbU8, MOGE_OUT_H, MOGE_OUT_W);
        renderMetricDepthTile(mogeDepthCanvases[s], u.depthSafe, u.validMask, MOGE_OUT_H, MOGE_OUT_W);
        mogeUnprojViews.push(u);
        mogeFovX.push(Number(u.fovXDeg.toFixed(2)));
        mogeFovY.push(Number(u.fovYDeg.toFixed(2)));
        mogeShifts.push(Number(u.shift.toFixed(4)));
        mogeMetricScales.push(Number(mo.metricScale.toFixed(4)));
      }
      mogeFusion = runMultiViewFusionJs(mogeUnprojViews, solvViews, { sampleStep: 5, cloudStride: 3 });
      cloudGroupMoge.add(buildPointCloudObject(mogeFusion.positions, mogeFusion.colors, 0.032));
      cloudGroupMogeNormals.add(buildPointCloudObject(mogeFusion.positions, mogeFusion.normalColors, 0.032));
      cloudDataByMode.moge = { positions: mogeFusion.positions, colors: mogeFusion.colors };
      cloudDataByMode.mogeNormals = { positions: mogeFusion.positions, colors: mogeFusion.normalColors };
    }

    const moge3UnprojViews = [];
    const moge3FovX = [], moge3FovY = [], moge3Shifts = [], moge3MetricScales = [];
    let moge3Fusion = null;
    if (runMoge3) {
      for (let s = 0; s < S; s++) {
        const m3 = moge3Outputs[s];
        if (!runMoge2) {
          renderNormalTile(mogeNormCanvases[s], m3.normal, m3.mask, MOGE_OUT_H, MOGE_OUT_W);
        }
        const u3 = safeUnprojectMoGe2Gltf(m3.points, m3.normal, m3.mask, m3.metricScale, frameInputs[s].mogeRgbU8, MOGE_OUT_H, MOGE_OUT_W);
        renderMetricDepthTile(moge3DepthCanvases[s], u3.depthSafe, u3.validMask, MOGE_OUT_H, MOGE_OUT_W);
        moge3UnprojViews.push(u3);
        moge3FovX.push(Number(u3.fovXDeg.toFixed(2)));
        moge3FovY.push(Number(u3.fovYDeg.toFixed(2)));
        moge3Shifts.push(Number(u3.shift.toFixed(4)));
        moge3MetricScales.push(Number(m3.metricScale.toFixed(4)));
      }
      moge3Fusion = runMultiViewFusionJs(moge3UnprojViews, solvViews, { sampleStep: 5, cloudStride: 3 });
      cloudGroupMoge3.add(buildPointCloudObject(moge3Fusion.positions, moge3Fusion.colors, 0.032));
      cloudGroupMoge3Normals.add(buildPointCloudObject(moge3Fusion.positions, moge3Fusion.normalColors, 0.032));
      cloudDataByMode.moge3 = { positions: moge3Fusion.positions, colors: moge3Fusion.colors };
      cloudDataByMode.moge3Normals = { positions: moge3Fusion.positions, colors: moge3Fusion.normalColors };
    }

    let dp2Fusion = null;
    if (runDp2) {
      const dp2UnprojViews = [];
      for (let s = 0; s < S; s++) {
        const invSlice = invAllDp2.subarray(s * DP2_H * DP2_W, (s + 1) * DP2_H * DP2_W);
        dp2UnprojViews.push(safeUnprojectDP2Gltf(invSlice, fPxDp2, frameInputs[s].dpRgbU8));
      }
      dp2Fusion = runMultiViewFusionJs(dp2UnprojViews, solvViews, { sampleStep: 4, cloudStride: 2 });
      cloudGroupDp2.add(buildPointCloudObject(dp2Fusion.positions, dp2Fusion.colors, 0.036));
      cloudDataByMode.dp2 = { positions: dp2Fusion.positions, colors: dp2Fusion.colors };
    }

    // Solv3R raw points + blue frustums scaled into unified metric frame
    const gScale = mogeFusion ? mogeFusion.globalMetricScale : moge3Fusion.globalMetricScale;
    const solvPosAll = [], solvColAll = [];
    for (let s = 0; s < S; s++) {
      const sv = solvViews[s];
      const p30 = percentileOf(sv.conf, 30);
      for (let i = 0; i < SOLV_H * SOLV_W; i += 4) {
        if (sv.conf[i] < p30) continue;
        const wx = sv.worldPtsGl[3 * i] * gScale;
        const wy = sv.worldPtsGl[3 * i + 1] * gScale;
        const wz = sv.worldPtsGl[3 * i + 2] * gScale;
        if (Number.isFinite(wx) && Number.isFinite(wy) && Number.isFinite(wz)) {
          solvPosAll.push(wx, wy, wz);
          solvColAll.push(
            frameInputs[s].solvRgbU8[3 * i] / 255,
            frameInputs[s].solvRgbU8[3 * i + 1] / 255,
            frameInputs[s].solvRgbU8[3 * i + 2] / 255
          );
        }
      }
      addCameraFrustumToGroup(
        solvFrustumGroup,
        sv.extri.R_gl,
        [sv.extri.t_gl[0] * gScale, sv.extri.t_gl[1] * gScale, sv.extri.t_gl[2] * gScale],
        0x0284c7,
        0.24
      );
    }
    const solvPosArr = new Float32Array(solvPosAll);
    const solvColArr = new Float32Array(solvColAll);
    cloudGroupSolv.add(buildPointCloudObject(solvPosArr, solvColArr, 0.044));
    cloudDataByMode.solv = { positions: solvPosArr, colors: solvColArr };

    // COLMAP Ground-Truth comparison & overlay
    let colmapEvalReport = null;
    if (colmapGt && colmapGt.views && colmapGt.views.length === S) {
      const solvMetricViews = solvViews.map((sv) => ({
        extri: {
          R_cv: sv.extri.R_cv,
          t_gl: [sv.extri.t_gl[0] * gScale, sv.extri.t_gl[1] * gScale, sv.extri.t_gl[2] * gScale],
        },
      }));
      const evalCol = evaluateSolv3rVsColmap(solvMetricViews, colmapGt);
      let sfmPosV = null;
      let colDataM2 = null;
      let colDataM3 = null;
      if (runMoge2) {
        colDataM2 = buildColmapMogeAndSfm(mogeUnprojViews, colmapGt, evalCol, 3, true);
        sfmPosV = colDataM2.sfmPosV;
        cloudGroupColmapMoge.add(buildPointCloudObject(colDataM2.colMogePos, colDataM2.colMogeCol, 0.032));
        cloudDataByMode.colmapMoge = { positions: colDataM2.colMogePos, colors: colDataM2.colMogeCol };
        colmapOverlayGroup.add(buildPointCloudObject(colDataM2.sfmPosV, colDataM2.sfmCol, 0.024));
      }
      if (runMoge3) {
        colDataM3 = buildColmapMogeAndSfm(moge3UnprojViews, colmapGt, evalCol, 3, !runMoge2);
        if (!sfmPosV) {
          sfmPosV = colDataM3.sfmPosV;
          colmapOverlayGroup.add(buildPointCloudObject(colDataM3.sfmPosV, colDataM3.sfmCol, 0.024));
        }
        cloudGroupColmapMoge3.add(buildPointCloudObject(colDataM3.colMogePos, colDataM3.colMogeCol, 0.032));
        cloudDataByMode.colmapMoge3 = { positions: colDataM3.colMogePos, colors: colDataM3.colMogeCol };
      }

      const mogeSfmMedCm = runMoge2 ? measureCloudToSfmMedianCm(mogeFusion.positions, sfmPosV) : null;
      const colMogeSfmMedCm = runMoge2 ? measureCloudToSfmMedianCm(colDataM2.colMogePos, sfmPosV) : null;
      const moge3SfmMedCm = runMoge3 ? measureCloudToSfmMedianCm(moge3Fusion.positions, sfmPosV) : null;
      const colMoge3SfmMedCm = runMoge3 ? measureCloudToSfmMedianCm(colDataM3.colMogePos, sfmPosV) : null;
      const dp2SfmMedCm = dp2Fusion ? measureCloudToSfmMedianCm(dp2Fusion.positions, sfmPosV) : null;

      colmapEvalReport = {
        selected_ranks: colmapGt.selected_ranks,
        colmap_span_units: colmapGt.colmap_span_units,
        ate_rmse_u: Number(evalCol.ateRmseU.toFixed(4)),
        ate_pct_span: Number(evalCol.atePctSpan.toFixed(2)),
        rot_err_median_deg: Number(evalCol.rotMedDeg.toFixed(2)),
        rot_err_max_deg: Number(evalCol.rotMaxDeg.toFixed(2)),
        solv3r_to_colmap_scale: Number(evalCol.simCol.scale.toFixed(4)),
        colmap_per_moge_meter: Number((colDataM2 || colDataM3).colmapPerMogeM.toFixed(4)),
        moge2_solv3r_vs_sfm_med_cm: mogeSfmMedCm !== null ? Number(mogeSfmMedCm.toFixed(2)) : null,
        moge2_colmap_gt_vs_sfm_med_cm: colMogeSfmMedCm !== null ? Number(colMogeSfmMedCm.toFixed(2)) : null,
        moge3_solv3r_vs_sfm_med_cm: moge3SfmMedCm !== null ? Number(moge3SfmMedCm.toFixed(2)) : null,
        moge3_colmap_gt_vs_sfm_med_cm: colMoge3SfmMedCm !== null ? Number(colMoge3SfmMedCm.toFixed(2)) : null,
        dp2_solv3r_vs_sfm_med_cm: dp2SfmMedCm !== null ? Number(dp2SfmMedCm.toFixed(2)) : null,
        colmap_moge_point_count: (colDataM2 || colDataM3).colMogePos.length / 3,
      };
      document.getElementById("mColmapPose").textContent = `ATE=${colmapEvalReport.ate_pct_span}% | rot=${colmapEvalReport.rot_err_median_deg}°`;
      const sfmParts = [
        mogeSfmMedCm !== null ? `M2:${mogeSfmMedCm.toFixed(1)}` : null,
        moge3SfmMedCm !== null ? `M3:${moge3SfmMedCm.toFixed(1)}` : null,
        dp2SfmMedCm !== null ? `DP2:${dp2SfmMedCm.toFixed(1)}` : null,
      ].filter(Boolean);
      document.getElementById("mColmapSfm").textContent = `${sfmParts.join(" / ")} cm`;
      modeColmapMogeBtn.disabled = !runMoge2;
      modeColmapMoge3Btn.disabled = !runMoge3;
      toggleColmapOverlayBtn.disabled = false;
    } else {
      document.getElementById("mColmapPose").textContent = "Custom (no GT)";
      document.getElementById("mColmapSfm").textContent = "—";
      modeColmapMogeBtn.disabled = true;
      modeColmapMoge3Btn.disabled = true;
      toggleColmapOverlayBtn.disabled = true;
    }

    fitCameraToCloud((mogeFusion || moge3Fusion).positions);

    const msAlign = performance.now() - tAlign0;
    const msTotal = performance.now() - tStart;
    const nMoge = mogeFusion ? mogeFusion.positions.length / 3 : 0;
    const nMoge3 = moge3Fusion ? moge3Fusion.positions.length / 3 : 0;
    const nDp2 = dp2Fusion ? dp2Fusion.positions.length / 3 : 0;
    const nSolv = solvPosArr.length / 3;

    document.getElementById("mMogeRes").textContent = mogeFusion
      ? `${mogeFusion.stageAMedianCm.toFixed(1)}->${mogeFusion.stageBMedianCm.toFixed(1)}->${mogeFusion.stageCMedianCm.toFixed(2)} cm`
      : "—";
    document.getElementById("mMoge3Res").textContent = moge3Fusion
      ? `${moge3Fusion.stageAMedianCm.toFixed(1)}->${moge3Fusion.stageBMedianCm.toFixed(1)}->${moge3Fusion.stageCMedianCm.toFixed(2)} cm`
      : "—";
    document.getElementById("mDp2Res").textContent = dp2Fusion
      ? `${dp2Fusion.stageAMedianCm.toFixed(1)}->${dp2Fusion.stageBMedianCm.toFixed(1)}->${dp2Fusion.stageCMedianCm.toFixed(2)} cm`
      : "—";
    document.getElementById("mTiming").textContent = `${(msSolvTotal / 1000).toFixed(2)} / ${(msMoge / 1000).toFixed(2)} / ${(msMoge3 / 1000).toFixed(2)} / ${(msDp2 / 1000).toFixed(2)}s`;
    document.getElementById("mPts").textContent = `${nMoge.toLocaleString()} / ${nMoge3.toLocaleString()} / ${nDp2.toLocaleString()}`;

    const epTag = allWebGpu ? backendLabel : "Fallback";
    const gtTagM2 = colmapEvalReport && colmapEvalReport.moge2_solv3r_vs_sfm_med_cm !== null
      ? ` | SfM:${colmapEvalReport.moge2_solv3r_vs_sfm_med_cm}cm | ATE:${colmapEvalReport.ate_pct_span}%`
      : "";
    const gtTagM3 = colmapEvalReport && colmapEvalReport.moge3_solv3r_vs_sfm_med_cm !== null
      ? ` | SfM:${colmapEvalReport.moge3_solv3r_vs_sfm_med_cm}cm | ATE:${colmapEvalReport.ate_pct_span}%`
      : "";
    viewHudLabels.moge = mogeFusion
      ? `MoGe-2 + Solv3R Stage-C (${nMoge.toLocaleString()} pts) | ${epTag} | X-View:${mogeFusion.stageCMedianCm.toFixed(2)}cm${gtTagM2}`
      : "MoGe-2 skipped";
    viewHudLabels.colmapMoge = colmapEvalReport && colmapEvalReport.moge2_colmap_gt_vs_sfm_med_cm !== null
      ? `MoGe-2 + COLMAP GT | Ref SfM:${colmapEvalReport.moge2_colmap_gt_vs_sfm_med_cm}cm`
      : "No COLMAP GT";
    viewHudLabels.mogeNormals = mogeFusion
      ? `MoGe-2 World Normals (${nMoge.toLocaleString()} pts) | ${epTag} | X-View:${mogeFusion.stageCMedianCm.toFixed(2)}cm`
      : "MoGe-2 skipped";
    viewHudLabels.moge3 = moge3Fusion
      ? `MoGe-3 Hybrid + Solv3R (${nMoge3.toLocaleString()} pts) | ${backendLabel}/${moge3WorkerMeta.executionMode} | X-View:${moge3Fusion.stageCMedianCm.toFixed(2)}cm${gtTagM3}`
      : "MoGe-3 skipped";
    viewHudLabels.colmapMoge3 = colmapEvalReport && colmapEvalReport.moge3_colmap_gt_vs_sfm_med_cm !== null
      ? `MoGe-3 + COLMAP GT | Ref SfM:${colmapEvalReport.moge3_colmap_gt_vs_sfm_med_cm}cm`
      : "No COLMAP GT";
    viewHudLabels.moge3Normals = moge3Fusion
      ? `MoGe-3 World Normals (${nMoge3.toLocaleString()} pts) | ${moge3WorkerMeta.executionMode} | X-View:${moge3Fusion.stageCMedianCm.toFixed(2)}cm`
      : "MoGe-3 skipped";
    viewHudLabels.dp2 = dp2Fusion
      ? `DP2-S + Solv3R Stage-C (${nDp2.toLocaleString()} pts) | ${epTag} | X-View:${dp2Fusion.stageCMedianCm.toFixed(2)}cm | f=${fPxDp2.toFixed(0)}px`
      : "DP2-S skipped";
    viewHudLabels.solv = `Solv3R Pinhole Unproj (${nSolv.toLocaleString()} pts) | ${epTag} | Scale:${gScale.toFixed(2)} m/u`;

    setActiveCloudMode(runMoge2 ? "moge" : "moge3");
    modeMogeBtn.disabled = !runMoge2;
    modeMogeNormalsBtn.disabled = !runMoge2;
    modeMoge3Btn.disabled = !runMoge3;
    modeMoge3NormalsBtn.disabled = !runMoge3;
    modeDp2Btn.disabled = !runDp2;
    modeSolvBtn.disabled = false;
    setStatus("Done", "ok");
    updateDownloadProgress("All models ready.");

    renderer.render(scene, camera);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const canvasDataUrl = sceneCanvas.toDataURL("image/png");

    window.__webgpuReport = {
      adapter,
      backend: activeBackend,
      mode: urlMode,
      model_source: modelOpts.source,
      hf_repo: modelOpts.hfRepo,
      sessions: sessionsSummary,
      sessionErrors,
      all_webgpu: allWebGpu,
      webgpu_vs_cpu_parity: parityReport,
      solv3r_vs_colmap: colmapEvalReport,
      global_metric_scale_m_per_solv_u: Number(gScale.toFixed(4)),
      timings_ms: {
        solv3r_encode: Number(msSolvEnc.toFixed(2)),
        solv3r_calls: Number(msSolvStep.toFixed(2)),
        solv3r_decode: Number(msSolvDec.toFixed(2)),
        moge2_vits_4views: Number(msMoge.toFixed(2)),
        moge3_hybrid_4views: Number(msMoge3.toFixed(2)),
        depthpro2s_fov_and_depth: Number(msDp2.toFixed(2)),
        js_stageABC_align: Number(msAlign.toFixed(2)),
        total_end_to_end: Number(msTotal.toFixed(2)),
      },
      solver_call_deltas: callDeltas,
      moge2: mogeFusion
        ? {
            fov_x_deg: mogeFovX,
            fov_y_deg: mogeFovY,
            shifts: mogeShifts,
            metric_scales: mogeMetricScales,
            init_sim3_scales: mogeFusion.initSim3Scales,
            stageA_median_cm: Number(mogeFusion.stageAMedianCm.toFixed(2)),
            stageB_median_cm: Number(mogeFusion.stageBMedianCm.toFixed(2)),
            stageC_median_cm: Number(mogeFusion.stageCMedianCm.toFixed(2)),
            fused_point_count: nMoge,
          }
        : null,
      moge3: moge3Fusion
        ? {
            executionMode: moge3WorkerMeta.executionMode,
            zero_cpu_roundtrip: moge3WorkerMeta.executionMode === "coresident",
            per_view_infer_ms: moge3WorkerMeta.perViewMs,
            fov_x_deg: moge3FovX,
            fov_y_deg: moge3FovY,
            shifts: moge3Shifts,
            metric_scales: moge3MetricScales,
            init_sim3_scales: moge3Fusion.initSim3Scales,
            stageA_median_cm: Number(moge3Fusion.stageAMedianCm.toFixed(2)),
            stageB_median_cm: Number(moge3Fusion.stageBMedianCm.toFixed(2)),
            stageC_median_cm: Number(moge3Fusion.stageCMedianCm.toFixed(2)),
            fused_point_count: nMoge3,
          }
        : null,
      depthpro2s: dp2Fusion
        ? {
            vfov_deg: Number(vfovDegDp2.toFixed(3)),
            f_px_dp2: Number(fPxDp2.toFixed(2)),
            init_sim3_scales: dp2Fusion.initSim3Scales,
            stageA_median_cm: Number(dp2Fusion.stageAMedianCm.toFixed(2)),
            stageB_median_cm: Number(dp2Fusion.stageBMedianCm.toFixed(2)),
            stageC_median_cm: Number(dp2Fusion.stageCMedianCm.toFixed(2)),
            fused_point_count: nDp2,
          }
        : null,
      solv3r_point_count: nSolv,
      canvasDataUrl,
    };
    window.__prototypeDone = true;
    const activeFusion = mogeFusion || moge3Fusion;
    log(
      `COMPLETE in ${(msTotal / 1000).toFixed(2)}s | initScales=[${activeFusion.initSim3Scales.join(",")}] | ` +
      `Stage A->B->C=${activeFusion.stageAMedianCm.toFixed(1)}->${activeFusion.stageBMedianCm.toFixed(1)}->${activeFusion.stageCMedianCm.toFixed(2)}cm`
    );
    return window.__webgpuReport;
  } catch (err) {
    window.__prototypeError = err ? (err.stack || String(err)) : "Unknown error";
    setStatus("Failed", "warn");
    log(`ERROR: ${window.__prototypeError}`);
    console.error(err);
    throw err;
  } finally {
    runBtn.disabled = false;
  }
}

modeMogeBtn.addEventListener("click", () => setActiveCloudMode("moge"));
modeColmapMogeBtn.addEventListener("click", () => setActiveCloudMode("colmapMoge"));
modeMogeNormalsBtn.addEventListener("click", () => setActiveCloudMode("mogeNormals"));
modeMoge3Btn.addEventListener("click", () => setActiveCloudMode("moge3"));
modeColmapMoge3Btn.addEventListener("click", () => setActiveCloudMode("colmapMoge3"));
modeMoge3NormalsBtn.addEventListener("click", () => setActiveCloudMode("moge3Normals"));
modeDp2Btn.addEventListener("click", () => setActiveCloudMode("dp2"));
modeSolvBtn.addEventListener("click", () => setActiveCloudMode("solv"));
toggleColmapOverlayBtn.addEventListener("click", () => {
  colmapOverlayGroup.visible = !colmapOverlayGroup.visible;
  toggleColmapOverlayBtn.classList.toggle("overlay-on", colmapOverlayGroup.visible);
});
clearCacheBtn?.addEventListener("click", async () => {
  const deleted = await clearModelCache();
  updateDownloadProgress(deleted ? "Cache cleared." : "Cache empty.");
  log(deleted ? "Cleared browser Cache API model weights." : "Browser Cache API already empty.");
});
exportPlyBtn?.addEventListener("click", () => {
  const c = cloudDataByMode[activeViewMode];
  if (!c) return;
  const plyBytes = buildPointCloudPlyBinary(c.positions, c.colors);
  const blob = new Blob([plyBytes], { type: "application/octet-stream" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `solv3r_${activeViewMode}_cloud.ply`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

let customUrls = [
  "./sample_frames/frame_00.jpg",
  "./sample_frames/frame_01.jpg",
  "./sample_frames/frame_02.jpg",
  "./sample_frames/frame_03.jpg",
];

fileInput.addEventListener("change", (ev) => {
  const files = Array.from(ev.target.files || []).slice(0, 4);
  if (files.length === 4) {
    customUrls = files.map((f) => URL.createObjectURL(f));
    runPipeline(customUrls, false).catch(() => {});
  } else if (files.length > 0) {
    log("Please select exactly 4 images for this 4-view Solv3R + MoGe-2 / MoGe-3 / DP2-S WebGPU graph.");
  }
});

runBtn.addEventListener("click", () =>
  runPipeline(customUrls, customUrls[0].startsWith("./sample_frames/")).catch(() => {})
);

window.SOLV3R_AGENT_API = {
  version: "1.2.1",
  skillUrl: "./skills/solv3r-moge-dp2-webgpu/SKILL.md",
  getCapabilities: async () => ({
    webgpu: Boolean(navigator.gpu),
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
    adapter: await probeWebGPUAdapter(1),
    activeBackend: backendSelect?.value || "litert",
    modelSource: modelSourceSelect?.value || "hf",
    hfRepo: normalizeHfRepo(hfRepoInput?.value || DEFAULT_HF_REPO),
    activeMode: pipelineModeSelect?.value || "moge2",
    viewMode: activeViewMode,
  }),
  setBackend: (backend) => {
    if (backendSelect) backendSelect.value = backend === "litert" ? "litert" : "onnx";
    return backendSelect?.value || "onnx";
  },
  setModelSource: (source, hfRepo = DEFAULT_HF_REPO) => {
    if (modelSourceSelect) modelSourceSelect.value = source === "hf" ? "hf" : "local";
    if (hfRepoInput && hfRepo) hfRepoInput.value = normalizeHfRepo(hfRepo);
    return currentModelOptions();
  },
  run: async (opts = {}) => {
    const urls = Array.isArray(opts.imageUrls) && opts.imageUrls.length === 4 ? opts.imageUrls : customUrls;
    const isDef = opts.isDefaultSample !== undefined ? Boolean(opts.isDefaultSample) : urls[0].startsWith("./sample_frames/");
    return await runPipeline(urls, isDef, opts);
  },
  setViewMode: (view) => {
    setActiveCloudMode(view);
    return activeViewMode;
  },
  getReport: () => window.__webgpuReport || null,
  exportPointCloudPly: (view = activeViewMode) => {
    const c = cloudDataByMode[view];
    if (!c) throw new Error(`No point cloud populated for view '${view}'`);
    return buildPointCloudPlyBinary(c.positions, c.colors);
  },
  clearModelCache: async () => await clearModelCache(),
};

function renderPreviewFrames(urls) {
  if (!framesGrid) return;
  framesGrid.innerHTML = "";
  framesGrid.style.gridTemplateColumns = "repeat(2, 1fr)";
  urls.forEach((url, k) => {
    const tile = document.createElement("div");
    tile.className = "frame-tile";
    const im = document.createElement("img");
    im.src = url;
    im.alt = `Sample Frame V0${k}`;
    const cap = document.createElement("span");
    cap.className = "frame-cap";
    cap.textContent = `V0${k} RGB (Sample)`;
    tile.appendChild(im);
    tile.appendChild(cap);
    framesGrid.appendChild(tile);
  });
}

function openRefsModal() {
  if (!refsModal) return;
  refsModal.classList.add("open");
  refsModal.setAttribute("aria-hidden", "false");
}

function closeRefsModal() {
  if (!refsModal) return;
  refsModal.classList.remove("open");
  refsModal.setAttribute("aria-hidden", "true");
}

refsBtn?.addEventListener("click", openRefsModal);
refsCloseBtn?.addEventListener("click", closeRefsModal);
refsModal?.addEventListener("click", (ev) => {
  if (ev.target === refsModal) closeRefsModal();
});
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && refsModal?.classList.contains("open")) {
    closeRefsModal();
  }
});

renderPreviewFrames(customUrls);

if (!IS_LOCAL_HOST && downloadProgressEl) {
  downloadProgressEl.textContent = "Ready (Hugging Face + Cache API · Compact LiteRT ~164 MB).";
}

if (initParams.get("autorun") === "1") {
  runPipeline(customUrls, true).catch(() => {});
} else {
  probeWebGPUAdapter(1).then((adapter) => {
    if (adapter.available) {
      adapterBadge.textContent = `WebGPU: ${adapter.vendor} | ${adapter.device}`;
      adapterBadge.className = "badge ok";
      viewportHud.textContent = "Ready. Click Run WebGPU to reconstruct 4 sample frames (or load 4 images).";
    } else {
      adapterBadge.textContent = "WebGPU Unavailable";
      adapterBadge.className = "badge warn";
      viewportHud.textContent = "WebGPU requires Chrome/Edge 113+ with hardware GPU. Sample frames & SKILL.md remain browsable.";
      log(`WebGPU adapter unavailable on initial probe (${adapter.reason}). Inference requires a WebGPU-enabled GPU browser.`);
    }
  }).catch(() => {});
}
