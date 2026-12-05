#!/usr/bin/env node
/**
 * Headless Chrome WebGPU Verification Script for Solv3R (Fixed Decoder) + MoGe-2 + Depth Pro 2 S vs COLMAP GT.
 * Works on Linux workstations (L1/C1/E3) and Google Colab GPU VMs with real Vulkan ICD.
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { startWebGpuServer } from "../web/server.js";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_DIR = path.resolve(__dirname, "..");
const OUTPUT_DIR = path.join(PROJECT_DIR, "outputs");
fs.mkdirSync(OUTPUT_DIR, { recursive: true });

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_PATH,
    "playwright-core",
    path.join(PROJECT_DIR, "node_modules/playwright-core"),
    "/content/pw_env/node_modules/playwright-core",
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      return require(c);
    } catch (_) {}
  }
  throw new Error("playwright-core not found.");
}

function findChromeBinary() {
  const cands = [
    process.env.CHROME_BIN,
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  for (const c of cands) {
    if (fs.existsSync(c)) return c;
  }
  const home = process.env.HOME || "/root";
  for (const root of [path.join(home, ".cache/ms-playwright"), "/root/.cache/ms-playwright"]) {
    if (!fs.existsSync(root)) continue;
    for (const sub of fs.readdirSync(root).sort().reverse()) {
      for (const rel of ["chrome-linux64/chrome", "chrome-linux/chrome"]) {
        const bin = path.join(root, sub, rel);
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  throw new Error("No Chrome or Chromium binary found.");
}

async function measureCanvasDataUrl(page, dataUrl) {
  return await page.evaluate(async (url) => {
    const im = new Image();
    await new Promise((res, rej) => {
      im.onload = res;
      im.onerror = rej;
      im.src = url;
    });
    const c = document.createElement("canvas");
    c.width = im.width;
    c.height = im.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(im, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let sum = 0, sumSq = 0;
    const n = (d.length / 4) * 3;
    for (let i = 0; i < d.length; i += 4) {
      sum += d[i] + d[i + 1] + d[i + 2];
      sumSq += d[i] * d[i] + d[i + 1] * d[i + 1] + d[i + 2] * d[i + 2];
    }
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
    return { width: im.width, height: im.height, mean: Number(mean.toFixed(2)), stddev: Number(std.toFixed(2)) };
  }, dataUrl);
}

async function captureModeCanvas(page, btnSelector, outPath) {
  await page.click(btnSelector);
  const dataUrl = await page.evaluate(
    () =>
      new Promise((resolve) =>
        requestAnimationFrame(() =>
          requestAnimationFrame(() => resolve(document.getElementById("sceneCanvas").toDataURL("image/png")))
        )
      )
  );
  fs.writeFileSync(outPath, Buffer.from(dataUrl.replace(/^data:image\/png;base64,/, ""), "base64"));
  return await measureCanvasDataUrl(page, dataUrl);
}

function parseCliArg(prefix, fallback = null) {
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : fallback;
}

async function runOneVerifyPass({ browser, chromeBin, serverUrl, backendArg, modeArg, sourceArg, hfRepoArg, multiBackend }) {
  const page = await browser.newPage({ viewport: { width: 1400, height: 860 } });
  const pageErrors = [];
  page.on("console", (msg) => console.log(`[browser:${backendArg}:${msg.type()}] ${msg.text()}`));
  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
    console.error(`[browser:${backendArg}:pageerror] ${err.message}`);
  });

  try {
    const qp = new URLSearchParams({ autorun: "1", backend: backendArg, mode: modeArg, modelSource: sourceArg });
    if (hfRepoArg) qp.set("hfRepo", hfRepoArg);
    await page.goto(`${serverUrl}/index.html?${qp.toString()}`, {
      waitUntil: "load",
      timeout: 60000,
    });

    await page.waitForFunction(
      () => window.__prototypeDone === true || Boolean(window.__prototypeError),
      undefined,
      { timeout: 420000 }
    );

    const errState = await page.evaluate(() => window.__prototypeError);
    if (errState) {
      throw new Error(`Browser pipeline (${backendArg}) failed:\n${errState}`);
    }

    const report = await page.evaluate(() => window.__webgpuReport);
    const canvasDataUrlMoge = report.canvasDataUrl;
    delete report.canvasDataUrl;

    const suffix = multiBackend ? `_${backendArg}` : "";
    const fullUiPath = path.join(OUTPUT_DIR, `webgpu_moge2_solv3r${suffix}_fixed_full_ui.png`);
    const mogeCanvasPath = path.join(OUTPUT_DIR, `webgpu_moge2_solv3r${suffix}_fixed_3d_canvas.png`);
    const colmapCanvasPath = path.join(OUTPUT_DIR, `webgpu_moge2_colmap_gt${suffix}_3d_canvas.png`);
    const normCanvasPath = path.join(OUTPUT_DIR, `webgpu_moge2_normals${suffix}_fixed_3d_canvas.png`);
    const mogeReportPath = path.join(OUTPUT_DIR, `webgpu_moge2_solv3r${suffix}_report.json`);
    const compatReportPath = path.join(OUTPUT_DIR, `webgpu_benchmark${suffix}_report.json`);

    await page.screenshot({ path: fullUiPath });
    fs.writeFileSync(mogeCanvasPath, Buffer.from(canvasDataUrlMoge.replace(/^data:image\/png;base64,/, ""), "base64"));

    const isMoge3Only = modeArg === "moge3";
    const statsMoge = await measureCanvasDataUrl(page, canvasDataUrlMoge);
    const statsColmap = await captureModeCanvas(
      page,
      isMoge3Only ? "#modeColmapMoge3Btn" : "#modeColmapMogeBtn",
      colmapCanvasPath
    );
    const statsNorm = await captureModeCanvas(
      page,
      isMoge3Only ? "#modeMoge3NormalsBtn" : "#modeMogeNormalsBtn",
      normCanvasPath
    );
    let statsMoge3 = null;
    if (modeArg === "all" && report.moge3) {
      statsMoge3 = await captureModeCanvas(
        page,
        "#modeMoge3Btn",
        path.join(OUTPUT_DIR, `webgpu_moge3_solv3r${suffix}_3d_canvas.png`)
      );
    }
    await page.click(isMoge3Only ? "#modeMoge3Btn" : "#modeMogeBtn");
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

    report.canvas_audit = isMoge3Only
      ? { moge3_solv3r: statsMoge, moge3_colmap_gt: statsColmap, moge3_normals: statsNorm }
      : {
          moge2_solv3r: statsMoge,
          moge2_colmap_gt: statsColmap,
          moge2_normals: statsNorm,
          ...(statsMoge3 ? { moge3_solv3r: statsMoge3 } : {}),
        };
    report.page_errors = pageErrors;
    fs.writeFileSync(mogeReportPath, JSON.stringify(report, null, 2));
    fs.writeFileSync(compatReportPath, JSON.stringify(report, null, 2));

    console.log(`[Verify-WebGPU:${backendArg}] Benchmark Report:`, JSON.stringify(report, null, 2));

    for (const [label, st] of Object.entries(report.canvas_audit)) {
      if (st.stddev <= 15) {
        throw new Error(`[${backendArg}] Canvas '${label}' failed non-blank pixel check: stddev=${st.stddev}`);
      }
    }
    if (!report.all_webgpu) {
      throw new Error(`[${backendArg}] Not all sessions ran on WebGPU EP: ${JSON.stringify(report.sessions)}`);
    }
    if (report.backend !== backendArg) {
      throw new Error(`Expected report.backend=${backendArg}, got ${report.backend}`);
    }
    if (!report.webgpu_vs_cpu_parity) {
      throw new Error(`[${backendArg}] Missing webgpu_vs_cpu_parity report.`);
    }
    if (report.webgpu_vs_cpu_parity.pose_enc_max_abs_err >= 0.05) {
      throw new Error(`[${backendArg}] WebGPU vs CPU pose error too high: ${report.webgpu_vs_cpu_parity.pose_enc_max_abs_err}`);
    }
    if (report.webgpu_vs_cpu_parity.depth_med_max_rel_err >= 0.05) {
      throw new Error(`[${backendArg}] WebGPU vs CPU depth rel error too high: ${report.webgpu_vs_cpu_parity.depth_med_max_rel_err}`);
    }
    if (!report.solv3r_vs_colmap || report.solv3r_vs_colmap.ate_pct_span >= 3.5) {
      throw new Error(`[${backendArg}] Solv3R vs COLMAP ATE % too high: ${report.solv3r_vs_colmap?.ate_pct_span}`);
    }
    if (report.moge2) {
      if (report.solv3r_vs_colmap.moge2_solv3r_vs_sfm_med_cm >= 35.0) {
        throw new Error(`[${backendArg}] MoGe-2 + Solv3R vs COLMAP SfM median error too high: ${report.solv3r_vs_colmap.moge2_solv3r_vs_sfm_med_cm} cm`);
      }
      const scales = report.moge2.init_sim3_scales;
      const scaleRatio = Math.max(...scales) / Math.max(Math.min(...scales), 1e-6);
      if (scaleRatio >= 1.5) {
        throw new Error(`[${backendArg}] Inconsistent init_sim3_scales (${scales}): ratio=${scaleRatio.toFixed(2)}`);
      }
      if (!(report.moge2.stageC_median_cm < report.moge2.stageA_median_cm && report.moge2.stageC_median_cm < 12.0)) {
        throw new Error(
          `[${backendArg}] Stage-C alignment did not converge cleanly: A=${report.moge2.stageA_median_cm}cm -> C=${report.moge2.stageC_median_cm}cm`
        );
      }
    }
    if (report.moge3) {
      const m3Scales = report.moge3.init_sim3_scales;
      const m3Ratio = Math.max(...m3Scales) / Math.max(Math.min(...m3Scales), 1e-6);
      if (m3Ratio >= 1.5) {
        throw new Error(`[${backendArg}] Inconsistent MoGe-3 init_sim3_scales (${m3Scales}): ratio=${m3Ratio.toFixed(2)}`);
      }
      if (!(report.moge3.stageC_median_cm < report.moge3.stageA_median_cm && report.moge3.stageC_median_cm < 12.0)) {
        throw new Error(
          `[${backendArg}] MoGe-3 Stage-C alignment did not converge cleanly: A=${report.moge3.stageA_median_cm}cm -> C=${report.moge3.stageC_median_cm}cm`
        );
      }
    }
    if (pageErrors.length > 0) {
      throw new Error(`[${backendArg}] Uncaught browser page errors: ${pageErrors.join(" | ")}`);
    }
    const primaryRes = report.moge2 || report.moge3;
    const scales = primaryRes.init_sim3_scales;
    const scaleRatio = Math.max(...scales) / Math.max(Math.min(...scales), 1e-6);
    console.log(
      `[Verify-WebGPU:${backendArg}] ALL FIXED CHECKS PASSED | ATE=${report.solv3r_vs_colmap.ate_pct_span}% | ` +
      `Stage A->C=${primaryRes.stageA_median_cm}->${primaryRes.stageC_median_cm}cm | scaleRatio=${scaleRatio.toFixed(2)}x`
    );
  } finally {
    try { await page.close(); } catch (_) {}
  }
}

async function main() {
  const { chromium } = loadPlaywright();
  const chromeBin = findChromeBinary();
  const backendArg = parseCliArg("--backend=", "onnx");
  const modeArg = parseCliArg("--mode=", "both");
  const sourceArg = parseCliArg("--source=", "local");
  const hfRepoArg = parseCliArg("--hf-repo=", null);
  const backends = backendArg === "both" ? ["onnx", "litert"] : [backendArg];
  console.log(`[Verify-WebGPU] Using Chrome binary: ${chromeBin} | backends=${backends.join(",")} | mode=${modeArg} | source=${sourceArg}`);

  let serverHandle = null;
  let browser = null;

  try {
    serverHandle = await startWebGpuServer({
      webDir: path.join(PROJECT_DIR, "web"),
      port: 0,
    });
    console.log(`[Verify-WebGPU] Server listening at ${serverHandle.url}`);

    const launchEnv = { ...process.env };
    if (!launchEnv.VK_ICD_FILENAMES && fs.existsSync("/usr/share/vulkan/icd.d/nvidia_icd.json")) {
      launchEnv.VK_ICD_FILENAMES = "/usr/share/vulkan/icd.d/nvidia_icd.json";
    }

    browser = await chromium.launch({
      executablePath: chromeBin,
      headless: true,
      env: launchEnv,
      args: [
        "--no-sandbox",
        "--headless=new",
        "--use-angle=vulkan",
        "--enable-features=Vulkan",
        "--disable-vulkan-surface",
        "--enable-unsafe-webgpu",
        "--enable-webgpu-developer-features",
        "--ignore-gpu-blocklist",
      ],
    });

    for (const b of backends) {
      await runOneVerifyPass({
        browser,
        chromeBin,
        serverUrl: serverHandle.url,
        backendArg: b,
        modeArg,
        sourceArg,
        hfRepoArg,
        multiBackend: backends.length > 1,
      });
    }
  } finally {
    if (browser) {
      try { await browser.close(); } catch (_) {}
    }
    if (serverHandle) {
      try { await serverHandle.close(); } catch (_) {}
    }
    console.log("[Verify-WebGPU] Teardown complete: Chrome + HTTP server closed.");
  }
}

main().catch((err) => {
  console.error("[Verify-WebGPU] FATAL:", err.stack || err.message);
  process.exit(1);
});
