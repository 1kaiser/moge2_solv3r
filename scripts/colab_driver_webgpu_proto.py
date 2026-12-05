#!/usr/bin/env python3
"""Runs inside Google Colab GPU VM: exports Solv3R + MoGe-2 ViT-S + Depth Pro 2 S ONNX graphs, verifies Vulkan WebGPU ICD, and runs headless Chrome WebGPU E2E verification."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WS = Path("/content/solv3r-depthpro2-webgpu")
STATUS_FILE = Path("/content/webgpu_proto.status")
SRC_TAR = Path("/content/webgpu_proto_src.tar.gz")
RES_TAR = Path("/content/webgpu_prototype_results.tar.gz")


def write_status(stage: str, detail: str = ""):
    payload = {"stage": stage, "detail": detail, "ts": round(time.time(), 1)}
    STATUS_FILE.write_text(json.dumps(payload))
    print(f"[Colab-Proto:{stage}] {detail}", flush=True)


def run_cmd(cmd, cwd=None, env=None, check=True):
    print(f"[CMD] {' '.join(map(str, cmd))}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, env=env, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(map(str, cmd))}")
    return res.returncode


def ensure_nvidia_vulkan_icd():
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[GPU] {smi}", flush=True)
    m = re.search(r",\s*(\d+)\.", smi)
    drv_major = m.group(1) if m else "580"

    icd_dir = Path("/usr/share/vulkan/icd.d")
    icd_files = sorted(icd_dir.glob("*.json")) if icd_dir.exists() else []
    print(f"[Vulkan] Existing ICDs: {[p.name for p in icd_files]}", flush=True)

    if not shutil.which("vulkaninfo"):
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "vulkan-tools"], check=False)

    nvidia_icd = icd_dir / "nvidia_icd.json"
    if not nvidia_icd.exists():
        ld_out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.STDOUT)
        has_glx = "libGLX_nvidia.so.0" in ld_out or "libnvidia-glcore" in ld_out
        if not has_glx:
            run_cmd(["apt-get", "update", "-qq"], check=False)
            for pkg in [
                f"libnvidia-gl-{drv_major}",
                f"libnvidia-gl-{drv_major}-server",
                "libnvidia-gl-580",
                "libnvidia-gl-575",
                "libnvidia-gl-570",
                "libnvidia-gl-550",
            ]:
                rc = run_cmd(["apt-get", "install", "-y", "-qq", pkg], check=False)
                if rc == 0 and nvidia_icd.exists():
                    break
        if not nvidia_icd.exists():
            icd_dir.mkdir(parents=True, exist_ok=True)
            nvidia_icd.write_text(
                json.dumps({
                    "file_format_version": "1.0.0",
                    "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"},
                }, indent=2)
            )

    summary = subprocess.run(
        ["vulkaninfo", "--summary"],
        env={**os.environ, "VK_ICD_FILENAMES": str(nvidia_icd)},
        capture_output=True,
        text=True,
    )
    print(f"[Vulkan Summary rc={summary.returncode}]\n{summary.stdout}\n{summary.stderr}", flush=True)
    if "NVIDIA" not in summary.stdout and "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" not in summary.stdout:
        raise RuntimeError(f"Real NVIDIA Vulkan GPU ICD unavailable! Output:\n{summary.stdout}\n{summary.stderr}")
    return str(nvidia_icd)


def main():
    t0 = time.time()
    try:
        write_status("unpack", "Extracting source bundle")
        WS.mkdir(parents=True, exist_ok=True)
        run_cmd(["tar", "-xzf", str(SRC_TAR), "-C", str(WS)])

        write_status("deps_py", "Installing ONNX, MoGe-2 & DepthPro2 export deps (preserving Colab CUDA PyTorch)")
        run_cmd([
            sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed",
            "onnx", "onnxscript", "timm>=1.0.27,<1.1", "huggingface-hub", "safetensors",
            "onnxruntime", "pillow>=11.3", "pillow-heif", "av>=14.1", "einops>=0.8.0",
            "opencv-python-headless", "scipy",
            "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37",
        ])

        node_chk = subprocess.run(["node", "-v"], capture_output=True, text=True)
        print(f"[Node] Current node={node_chk.stdout.strip()}", flush=True)
        if node_chk.returncode != 0 or int((node_chk.stdout.strip().lstrip("v").split(".")[0] or "0")) < 20:
            run_cmd(["bash", "-lc", "curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y -qq nodejs"])

        solv3r_dir = Path("/content/solv3r")
        if not solv3r_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/ubc-vision/solv3r.git", str(solv3r_dir)])
        moge_dir = Path("/content/MoGe")
        if not moge_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/microsoft/MoGe.git", str(moge_dir)])
        dp2_dir = Path("/content/ml-depth-pro-2")
        if not dp2_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/apple-aiml-research/ml-depth-pro-2.git", str(dp2_dir)])

        exp_env = {
            **os.environ,
            "PROJECT_DIR": str(WS),
            "SOLV3R_REPO": str(solv3r_dir),
            "SOLV3R_CKPT": "/content/checkpoints/solv3r/solv3r.safetensors",
            "MOGE_REPO": str(moge_dir),
            "DP2_REPO": str(dp2_dir),
            "DP2_CKPT_DIR": "/content/checkpoints/depth-pro-2",
        }

        write_status("export_solv3r", "Exporting & verifying Solv3R FP16-weight ONNX graphs")
        run_cmd([sys.executable, str(WS / "export" / "export_solv3r_onnx.py")], env=exp_env)

        write_status("export_moge2", "Exporting & verifying MoGe-2 ViT-S Normal FP16-weight ONNX graph")
        run_cmd([sys.executable, str(WS / "export" / "export_moge2_onnx.py")], env=exp_env)

        write_status("export_dp2", "Exporting & verifying Depth Pro 2 S FP16-weight ONNX graphs")
        run_cmd([sys.executable, str(WS / "export" / "export_depthpro2s_onnx.py")], env=exp_env)

        write_status("vulkan_chrome", "Verifying NVIDIA Vulkan ICD & Playwright Chrome WebGPU")
        nvidia_icd = ensure_nvidia_vulkan_icd()

        pw_dir = Path("/content/pw_env")
        pw_dir.mkdir(parents=True, exist_ok=True)
        if not (pw_dir / "node_modules" / "playwright-core").exists():
            run_cmd(["npm", "install", "--prefix", str(pw_dir), "--silent", "playwright-core"])
        if not list(Path("/root/.cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome")):
            run_cmd([str(pw_dir / "node_modules" / ".bin" / "playwright-core"), "install", "chromium"])
            run_cmd([str(pw_dir / "node_modules" / ".bin" / "playwright-core"), "install-deps", "chromium"], check=False)

        ver_env = {
            **os.environ,
            "VK_ICD_FILENAMES": nvidia_icd,
            "PLAYWRIGHT_PATH": str(pw_dir / "node_modules" / "playwright-core"),
        }

        bisect_dir = WS / "web" / "models" / "_bisect_tmp"
        try:
            write_status("bisect_solv3r", "Running bit-exact per-module Solv3R WebGPU vs CPU bisection")
            run_cmd(["node", str(WS / "scripts" / "bisect_solv3r_webgpu.mjs")], cwd=str(WS), env=ver_env)
        finally:
            shutil.rmtree(bisect_dir, ignore_errors=True)

        write_status("verify_webgpu", "Running headless Chrome WebGPU end-to-end inference & 3D render")
        run_cmd(["node", str(WS / "scripts" / "verify_webgpu_browser.mjs")], cwd=str(WS), env=ver_env)

        write_status("package", "Packaging exported ONNX models + WebGPU outputs")
        if RES_TAR.exists():
            RES_TAR.unlink()
        run_cmd([
            "tar", "-czf", str(RES_TAR), "-C", str(WS), "web/models", "outputs",
        ])
        write_status("DONE", f"Completed cleanly in {time.time() - t0:.1f}s ({RES_TAR.stat().st_size / 1e6:.2f} MB)")
    except Exception as exc:
        write_status("ERROR", str(exc))
        raise


if __name__ == "__main__":
    main()
