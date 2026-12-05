export const DEFAULT_HF_REPO = "1kaiser/solv3r-moge-depthpro2-webgpu";
export const MODEL_CACHE_NAME = "solv3r-moge-dp2-models-v1";

export const MODEL_FILES = {
  solv3r_tokens: {
    localPath: "models/solv3r_tokens.json",
    hfPath: "onnx/solv3r_tokens.json",
    approxMb: 0.1,
    runtime: "json",
  },
  solv3r_ref_checksums: {
    localPath: "models/solv3r_ref_checksums.json",
    hfPath: "onnx/solv3r_ref_checksums.json",
    approxMb: 0.01,
    runtime: "json",
  },
  solv3r_encoder: {
    localPath: "models/solv3r_encoder_fp16.onnx",
    hfPath: "onnx/solv3r_encoder_fp16.onnx",
    approxMb: 172.67,
    runtime: "ort-webgpu",
  },
  solv3r_step: {
    localPath: "models/solv3r_step_fp16.onnx",
    hfPath: "onnx/solv3r_step_fp16.onnx",
    approxMb: 29.86,
    runtime: "ort-webgpu",
  },
  solv3r_decoder: {
    localPath: "models/solv3r_decoder_fp16.onnx",
    hfPath: "onnx/solv3r_decoder_fp16.onnx",
    approxMb: 34.31,
    runtime: "ort-webgpu",
  },
  moge2_vits: {
    localPath: "models/moge2_vits_fp16.onnx",
    hfPath: "onnx/moge2_vits_fp16.onnx",
    approxMb: 72.04,
    runtime: "ort-webgpu",
  },
  depthpro2s_fov: {
    localPath: "models/depthpro2s_fov_fp16.onnx",
    hfPath: "onnx/depthpro2s_fov_fp16.onnx",
    approxMb: 47.31,
    runtime: "ort-webgpu",
  },
  depthpro2s_depth: {
    localPath: "models/depthpro2s_depth_fp16.onnx",
    hfPath: "onnx/depthpro2s_depth_fp16.onnx",
    approxMb: 49.41,
    runtime: "ort-webgpu",
  },
  moge3_s0: {
    localPath: "models/moge3/moge3_stage1_480x640_s0_vit_a_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s0_vit_a_int8.tflite",
    approxMb: 108.51,
    runtime: "litert-webgpu",
  },
  moge3_s1: {
    localPath: "models/moge3/moge3_stage1_480x640_s1_vit_b_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s1_vit_b_int8.tflite",
    approxMb: 102.96,
    runtime: "litert-webgpu",
  },
  moge3_s2: {
    localPath: "models/moge3/moge3_stage1_480x640_s2_vit_c_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s2_vit_c_int8.tflite",
    approxMb: 106.17,
    runtime: "litert-webgpu",
  },
  moge3_s3: {
    localPath: "models/moge3/moge3_stage1_480x640_s3_heads_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s3_heads_int8.tflite",
    approxMb: 94.32,
    runtime: "litert-webgpu",
  },
  moge3_stage2: {
    localPath: "models/moge3/moge3_stage2_distilled_480x640_fp16.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage2_distilled_480x640_fp16.tflite",
    approxMb: 20.22,
    runtime: "litert-webgpu",
  },
  solv3r_encoder_litert: {
    localPath: "models/litert/solv3r_encoder_378x504_int8.tflite",
    hfPath: "litert/solv3r_378x504/solv3r_encoder_378x504_int8.tflite",
    approxMb: 89.8,
    runtime: "litert-webgpu",
  },
  solv3r_step_litert: {
    localPath: "models/litert/solv3r_step_378x504_int8.tflite",
    hfPath: "litert/solv3r_378x504/solv3r_step_378x504_int8.tflite",
    approxMb: 15.54,
    runtime: "litert-webgpu",
  },
  solv3r_decoder_litert: {
    localPath: "models/litert/solv3r_decoder_378x504_int8.tflite",
    hfPath: "litert/solv3r_378x504/solv3r_decoder_378x504_int8.tflite",
    approxMb: 18.18,
    runtime: "litert-webgpu",
  },
  moge2_vits_litert: {
    localPath: "models/litert/moge2_vits_480x640_int8.tflite",
    hfPath: "litert/moge2_480x640/moge2_vits_480x640_int8.tflite",
    approxMb: 40.7,
    runtime: "litert-webgpu",
  },
};

export function normalizeHfRepo(hfRepo) {
  const clean = String(hfRepo || DEFAULT_HF_REPO).trim().replace(/^https?:\/\/huggingface\.co\//, "").replace(/^\/+|\/+$/g, "");
  return clean || DEFAULT_HF_REPO;
}

export function resolveModelUrl(key, opts = {}) {
  const entry = MODEL_FILES[key];
  if (!entry) throw new Error(`Unknown model registry key: ${key}`);
  const source = opts.source === "hf" ? "hf" : "local";
  if (source === "hf") {
    const repo = normalizeHfRepo(opts.hfRepo);
    const rev = String(opts.revision || "main").trim() || "main";
    return `https://huggingface.co/${repo}/resolve/${rev}/${entry.hfPath}`;
  }
  if (opts.baseUrl) {
    return new URL(entry.localPath, opts.baseUrl).href;
  }
  if (typeof globalThis.location !== "undefined" && globalThis.location?.href) {
    return new URL(`./${entry.localPath}`, globalThis.location.href).href;
  }
  return `./${entry.localPath}`;
}

export async function fetchCachedModelBytes(url, { cacheName = MODEL_CACHE_NAME, onProgress = null } = {}) {
  let cache = null;
  if (typeof globalThis.caches !== "undefined") {
    try {
      cache = await globalThis.caches.open(cacheName);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: true });
        return bytes;
      }
    } catch (_) {
      cache = null;
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }

  const contentLen = Number(resp.headers.get("content-length") || 0);
  let bytes;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.({ url, loaded, total: contentLen || loaded, cached: false });
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: false });
  }

  if (cache) {
    try {
      const storeResp = new Response(bytes, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      });
      await cache.put(url, storeResp);
    } catch (_) {
      // Cache quota exceeded or private-browsing restriction; continue without caching.
    }
  }

  return bytes;
}

export async function clearModelCache(cacheName = MODEL_CACHE_NAME) {
  if (typeof globalThis.caches === "undefined") return false;
  return await globalThis.caches.delete(cacheName);
}
