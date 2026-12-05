#!/usr/bin/env node
/**
 * Automated local server, COOP/COEP/CORP, agentskills.io SKILL.md, pure-JS unit tests,
 * and live Hugging Face CORS + HTTP Range verification (no Chrome GPU benchmark on L1).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { startWebGpuServer } from "../web/server.js";
import { DEFAULT_HF_REPO, MODEL_FILES, resolveModelUrl } from "../web/model_registry.js";
import {
  buildPointCloudPlyBinary,
  disambiguateMoGe2Outputs,
  splitSolv3rDepthAndConf,
} from "../web/geometry_utils.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_DIR = path.resolve(__dirname, "..");
const WEB_DIR = path.join(PROJECT_DIR, "web");
const TEST_ORIGIN = "http://127.0.0.1:8899";

function extractFrontmatterBlock(mdText) {
  const m = mdText.match(/^---\s*\n([\s\S]*?)\n---\s*\n/);
  assert(m, "SKILL.md missing YAML frontmatter block");
  return m[1];
}

function parseSimpleYamlFrontmatter(yamlBlock) {
  const lines = yamlBlock.split(/\r?\n/);
  const result = {};
  let idx = 0;
  while (idx < lines.length) {
    const line = lines[idx];
    if (!line.trim() || line.trim().startsWith("#")) {
      idx++;
      continue;
    }
    const kv = line.match(/^([a-zA-Z0-9_-]+):\s*(.*)$/);
    assert(kv, `Unexpected YAML line in SKILL.md: ${line}`);
    const key = kv[1];
    let val = kv[2];
    if (val === ">-" || val === "|" || val === ">") {
      idx++;
      const folded = [];
      while (idx < lines.length && (/^\s+/.test(lines[idx]) || !lines[idx].trim())) {
        folded.push(lines[idx].trim());
        idx++;
      }
      result[key] = folded.filter(Boolean).join(" ");
      continue;
    }
    if (val === "") {
      idx++;
      const nested = {};
      while (idx < lines.length && /^\s+/.test(lines[idx])) {
        const sub = lines[idx].trim().match(/^([a-zA-Z0-9_-]+):\s*(.+)$/);
        assert(sub, `Expected key: value in metadata: ${lines[idx]}`);
        nested[sub[1]] = sub[2].replace(/^"(.*)"$/, "$1").replace(/^'(.*)'$/, "$1");
        idx++;
      }
      result[key] = nested;
      continue;
    }
    result[key] = val.replace(/^"(.*)"$/, "$1").replace(/^'(.*)'$/, "$1");
    idx++;
  }
  return result;
}

function validateSkillMarkdown(mdText) {
  assert(!mdText.includes("/home/kaiser"), "SKILL.md must not contain local home paths");
  const fm = parseSimpleYamlFrontmatter(extractFrontmatterBlock(mdText));
  assert.equal(fm.name, "solv3r-moge2-webgpu");
  assert(fm.name.length <= 64 && /^[a-z0-9]+(-[a-z0-9]+)*$/.test(fm.name), "Invalid agentskills.io name");
  assert(typeof fm.description === "string" && fm.description.length > 0 && fm.description.length <= 1024, "Invalid description length");
  assert(typeof fm.compatibility === "string" && fm.compatibility.length <= 500, "Invalid compatibility length");
  assert(fm.metadata && typeof fm.metadata === "object" && !Array.isArray(fm.metadata), "Invalid metadata map");
  for (const [k, v] of Object.entries(fm.metadata)) {
    assert.equal(typeof k, "string");
    assert.equal(typeof v, "string");
  }
  assert.equal(fm.metadata.standard, "agentskills.io");
  assert(!/MoGe-3|DP2-S|Depth Pro/i.test(mdText), "SKILL.md must remain strictly MoGe-2 + Solv3R only");
  return fm;
}

function runPureJsUnitTests() {
  // 1. model_registry URL resolution (strictly 10 MoGe-2 + Solv3R keys)
  assert.equal(Object.keys(MODEL_FILES).length, 10, "Expected 10 MODEL_FILES entries for MoGe-2 + Solv3R only");
  assert.equal(
    resolveModelUrl("moge2_vits", { source: "hf", hfRepo: "https://huggingface.co/alice/demo/" }),
    "https://huggingface.co/alice/demo/resolve/main/onnx/moge2_vits_fp16.onnx"
  );
  assert.equal(
    resolveModelUrl("solv3r_encoder", { source: "local", baseUrl: "http://127.0.0.1:8899/index.html" }),
    "http://127.0.0.1:8899/models/solv3r_encoder_fp16.onnx"
  );
  assert.equal(
    resolveModelUrl("solv3r_step_litert", { source: "hf" }),
    `https://huggingface.co/${DEFAULT_HF_REPO}/resolve/main/litert/solv3r_378x504/solv3r_step_378x504_int8.tflite`
  );
  assert.equal(
    resolveModelUrl("moge2_vits_litert", { source: "local", baseUrl: "http://127.0.0.1:8899/index.html" }),
    "http://127.0.0.1:8899/models/litert/moge2_vits_480x640_int8.tflite"
  );

  // 2. disambiguateMoGe2Outputs + splitSolv3rDepthAndConf
  const H = 2, W = 2;
  const nrm = new Float32Array([0, 0, -1, 1, 0, 0, 0, 1, 0, 0.6, 0.8, 0]);
  const pts = new Float32Array([0.1, 0.2, 2.5, -0.3, 0.1, 1.8, 0.4, -0.2, 3.1, -0.1, -0.1, 2.2]);
  const msk = new Float32Array([1, 1, 1, 0]);
  const sc = new Float32Array([1.42]);
  const m2A = disambiguateMoGe2Outputs([sc, pts, msk, nrm], H, W);
  assert.equal(m2A.idxScale, 0);
  assert.equal(m2A.idxPts, 1);
  assert.equal(m2A.idxMask, 2);
  assert.equal(m2A.idxNrm, 3);
  const dcPacked = new Float32Array([1.5, 2.0, 3.25, 4.5, 0.9, 1.1, 2.0, 3.0]);
  const dcSplit = splitSolv3rDepthAndConf(dcPacked, 2, 2);
  assert(Math.abs(dcSplit.depth[1] - 3.25) < 1e-6);
  assert(Math.abs(dcSplit.conf[1] - 4.5) < 1e-6);

  // 3. buildPointCloudPlyBinary format
  const ply = buildPointCloudPlyBinary(
    new Float32Array([1.25, -2.5, 3.75, 0.5, 0.5, -1.0]),
    new Float32Array([1.0, 0.0, 0.5, 0.0, 1.0, 0.0])
  );
  const endMarker = new TextEncoder().encode("end_header\n");
  let headerEnd = -1;
  for (let i = 0; i <= ply.length - endMarker.length; i++) {
    let match = true;
    for (let j = 0; j < endMarker.length; j++) {
      if (ply[i + j] !== endMarker[j]) { match = false; break; }
    }
    if (match) { headerEnd = i + endMarker.length; break; }
  }
  assert(headerEnd > 0, "Missing PLY end_header");
  const hdrTxt = new TextDecoder().decode(ply.subarray(0, headerEnd));
  assert(hdrTxt.includes("element vertex 2"), "Bad vertex count in PLY header");
  assert.equal(ply.byteLength - headerEnd, 2 * 15, "Unexpected PLY binary payload length");
  const dv = new DataView(ply.buffer, ply.byteOffset + headerEnd);
  assert(Math.abs(dv.getFloat32(0, true) - 1.25) < 1e-6);
  assert.equal(ply[headerEnd + 12], 255);
  assert.equal(ply[headerEnd + 13], 0);
  assert.equal(ply[headerEnd + 14], 128);
  console.log("[UnitTest] model_registry (10 entries) + geometry_utils tests PASSED.");
}

async function main() {
  runPureJsUnitTests();

  const srv = await startWebGpuServer({ webDir: WEB_DIR, port: 0 });
  const baseUrl = srv.url;
  console.log(`[ServerTest] Started at ${baseUrl}`);

  try {
    // 1. Check index.html + headers
    const idxResp = await fetch(`${baseUrl}/index.html`);
    assert.equal(idxResp.status, 200);
    assert.equal(idxResp.headers.get("cross-origin-opener-policy"), "same-origin");
    assert.equal(idxResp.headers.get("cross-origin-embedder-policy"), "credentialless");
    assert.equal(idxResp.headers.get("cross-origin-resource-policy"), "cross-origin");
    const idxHtml = await idxResp.text();
    for (const marker of [
      "MoGe-2 + Solv3R",
      "backendSelect",
      "LiteRT WebGPU",
      "downloadSkillBtn",
      "hfRepoInput",
      '<link rel="alternate" type="text/markdown" href="./skills/solv3r-moge2-webgpu/SKILL.md"',
    ]) {
      assert(idxHtml.includes(marker), `index.html missing required marker: ${marker}`);
    }
    assert(!idxHtml.includes("MoGe-3"), "index.html must not contain MoGe-3");
    assert(!idxHtml.includes("DP2-S"), "index.html must not contain DP2-S");
    assert(!idxHtml.includes("Depth Pro"), "index.html must not contain Depth Pro");

    // 2. Check SKILL.md direct & download=1 routes
    const skillResp = await fetch(`${baseUrl}/skills/solv3r-moge2-webgpu/SKILL.md`);
    assert.equal(skillResp.status, 200);
    assert((skillResp.headers.get("content-type") || "").includes("text/markdown"));
    const skillText = await skillResp.text();
    validateSkillMarkdown(skillText);

    const skillDlResp = await fetch(`${baseUrl}/SKILL.md?download=1`);
    assert.equal(skillDlResp.status, 200);
    assert((skillDlResp.headers.get("content-disposition") || "").includes("attachment"));
    assert.equal(await skillDlResp.text(), skillText);

    // 3. Check all JS/Worker/LiteRT WASM assets return 200
    const wasmDir = path.join(WEB_DIR, "vendor/litertjs/wasm");
    const wasmFiles = fs.existsSync(wasmDir)
      ? fs.readdirSync(wasmDir).map((f) => `/vendor/litertjs/wasm/${f}`)
      : [];
    for (const relPath of [
      "/vendor/litertjs/litert_bundle.mjs",
      "/workers/solv3r_moge2_litert_worker.js",
      "/model_registry.js",
      "/geometry_utils.js",
      ...wasmFiles,
    ]) {
      const r = await fetch(`${baseUrl}${relPath}`, { method: "HEAD" });
      assert.equal(r.status, 200, `Expected 200 for ${relPath}, got ${r.status}`);
    }

    // 4. Check HTTP Range (206) on ONNX & Compact Solv3R/MoGe-2 .tflite (when present locally)
    for (const modelRel of [
      "/models/moge2_vits_fp16.onnx",
      "/models/litert/solv3r_step_378x504_int8.tflite",
      "/models/litert/moge2_vits_480x640_int8.tflite",
    ]) {
      const fullLocal = path.join(WEB_DIR, modelRel.replace(/^\/+/, ""));
      if (!fs.existsSync(fullLocal)) continue;
      const rr = await fetch(`${baseUrl}${modelRel}`, { headers: { Range: "bytes=0-1023" } });
      assert.equal(rr.status, 206, `Expected 206 Range response for ${modelRel}, got ${rr.status}`);
      const buf = new Uint8Array(await rr.arrayBuffer());
      assert.equal(buf.byteLength, 1024, `Expected 1024 bytes for ${modelRel}, got ${buf.byteLength}`);
    }
    console.log("[ServerTest] Local HTTP + COOP/COEP + SKILL.md + Worker + Range 206 tests PASSED.");

    // 5. Shutdown local server & verify no dangling listener
    const shutResp = await fetch(`${baseUrl}/api/shutdown`, { method: "POST" });
    assert.equal(shutResp.status, 200);
    await new Promise((r) => setTimeout(r, 150));
    let connRefused = false;
    try {
      await fetch(`${baseUrl}/index.html`);
    } catch (_) {
      connRefused = true;
    }
    assert(connRefused, "Server should no longer accept connections after POST /api/shutdown");
    console.log("[ServerTest] Shutdown verified (0 dangling listener).");
  } finally {
    await srv.close();
  }

  // 6. Live Hugging Face HTTPS CORS + Range verification (MoGe-2 + Solv3R models)
  const hfBase = `https://huggingface.co/${DEFAULT_HF_REPO}/resolve/main`;
  const mfResp = await fetch(`${hfBase}/manifest.json`, { headers: { Origin: TEST_ORIGIN } });
  assert.equal(mfResp.status, 200, `HF manifest.json HTTP ${mfResp.status}`);
  assert(mfResp.headers.get("access-control-allow-origin"), "HF manifest.json missing CORS ACAO header");
  const mfJson = await mfResp.json();
  assert.equal(mfJson.repo_id, DEFAULT_HF_REPO);
  assert(mfJson.models?.solv3r_encoder?.sha256 && mfJson.models?.solv3r_step_litert?.url && mfJson.models?.moge2_vits_litert?.url, "Incomplete HF manifest.json");

  for (const hfRel of [
    "onnx/moge2_vits_fp16.onnx",
    "litert/solv3r_378x504/solv3r_step_378x504_int8.tflite",
    "litert/moge2_480x640/moge2_vits_480x640_int8.tflite",
  ]) {
    const r = await fetch(`${hfBase}/${hfRel}`, {
      headers: { Origin: TEST_ORIGIN, Range: "bytes=0-1023" },
    });
    assert.equal(r.status, 206, `Expected 206 Range for HF ${hfRel}, got ${r.status}`);
    assert(r.headers.get("access-control-allow-origin"), `HF ${hfRel} missing CORS ACAO header`);
    const ab = new Uint8Array(await r.arrayBuffer());
    assert.equal(ab.byteLength, 1024, `Expected 1024 bytes for HF ${hfRel}, got ${ab.byteLength}`);
  }
  console.log("[HF-Live] Live Hugging Face CORS + Range (206) + manifest checks PASSED!");
}

main().catch((err) => {
  console.error("[Test FATAL]", err.stack || err.message || err);
  process.exit(1);
});
