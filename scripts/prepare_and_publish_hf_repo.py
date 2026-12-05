#!/usr/bin/env python3
"""
Stage Hybrid Core models (~830 MB), license notices, agentskills.io SKILL.md,
and manifest.json into hf_repo_staging/, validate all metadata/frontmatter/paths,
and publish to public Hugging Face repo `1kaiser/solv3r-moge-depthpro2-webgpu`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import yaml
from huggingface_hub import HfApi

REPO_ID = "1kaiser/solv3r-moge-depthpro2-webgpu"
PROJECT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_DIR / "web"
MODELS_DIR = WEB_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
MOGE3_MODELS_DIR = Path(os.environ.get("MOGE3_MODELS_DIR", str(PROJECT_DIR.parent / "moge3-litert-converter" / "models")))
MOGE3_OUTPUTS_DIR = Path(os.environ.get("MOGE3_OUTPUTS_DIR", str(PROJECT_DIR.parent / "moge3-litert-converter" / "outputs")))
APPLE_THIRD_PARTY_DIR = PROJECT_DIR / "third_party/ml-depth-pro-2"
STAGING_DIR = PROJECT_DIR / "hf_repo_staging"

CORE_SPECS = [
    {
        "key": "solv3r_encoder",
        "src": MODELS_DIR / "solv3r_encoder_fp16.onnx",
        "dst": "onnx/solv3r_encoder_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"image": [1, 3, 378, 504]},
        "outputs": {"patch_feats": [1, 972, 768]},
    },
    {
        "key": "solv3r_step",
        "src": MODELS_DIR / "solv3r_step_fp16.onnx",
        "dst": "onnx/solv3r_step_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"z": ["S", 977, 768], "x0": ["S", 977, 768]},
        "outputs": {"z_next": ["S", 977, 768]},
    },
    {
        "key": "solv3r_decoder",
        "src": MODELS_DIR / "solv3r_decoder_fp16.onnx",
        "dst": "onnx/solv3r_decoder_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"z_view": [1, 977, 768]},
        "outputs": {"depth": [1, 1, 378, 504], "depth_conf": [1, 1, 378, 504], "pose_enc": [1, 9]},
    },
    {
        "key": "solv3r_tokens",
        "src": MODELS_DIR / "solv3r_tokens.json",
        "dst": "onnx/solv3r_tokens.json",
        "runtime": "json",
        "dtype": "json",
        "inputs": {},
        "outputs": {},
    },
    {
        "key": "solv3r_ref_checksums",
        "src": MODELS_DIR / "solv3r_ref_checksums.json",
        "dst": "onnx/solv3r_ref_checksums.json",
        "runtime": "json",
        "dtype": "json",
        "inputs": {},
        "outputs": {},
    },
    {
        "key": "model_manifest",
        "src": MODELS_DIR / "model_manifest.json",
        "dst": "onnx/model_manifest.json",
        "runtime": "json",
        "dtype": "json",
        "inputs": {},
        "outputs": {},
    },
    {
        "key": "moge2_vits",
        "src": MODELS_DIR / "moge2_vits_fp16.onnx",
        "dst": "onnx/moge2_vits_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"image": [1, 3, 420, 560]},
        "outputs": {"points": [1, 480, 640, 3], "normal": [1, 480, 640, 3], "mask": [1, 480, 640], "metric_scale": [1]},
    },
    {
        "key": "depthpro2s_fov",
        "src": MODELS_DIR / "depthpro2s_fov_fp16.onnx",
        "dst": "onnx/depthpro2s_fov_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"image": [1, 3, 288, 384]},
        "outputs": {"fov_deg": [1, 2]},
    },
    {
        "key": "depthpro2s_depth",
        "src": MODELS_DIR / "depthpro2s_depth_fp16.onnx",
        "dst": "onnx/depthpro2s_depth_fp16.onnx",
        "runtime": "onnxruntime-web",
        "dtype": "fp16",
        "inputs": {"clip": ["S", 3, 288, 384]},
        "outputs": {"inverse_depth": ["S", 1, 288, 384]},
    },
    {
        "key": "moge3_s0",
        "src": MOGE3_MODELS_DIR / "moge3_stage1_480x640_s0_vit_a_int8.tflite",
        "dst": "litert/moge3_480x640/moge3_stage1_480x640_s0_vit_a_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"image": [1, 420, 560, 3]},
        "outputs": {"tokens": [1, 1201, 1024], "proj_sum": [1, 30, 40, 1024]},
    },
    {
        "key": "moge3_s1",
        "src": MOGE3_MODELS_DIR / "moge3_stage1_480x640_s1_vit_b_int8.tflite",
        "dst": "litert/moge3_480x640/moge3_stage1_480x640_s1_vit_b_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"tokens": [1, 1201, 1024], "proj_sum": [1, 30, 40, 1024]},
        "outputs": {"tokens": [1, 1201, 1024], "proj_sum": [1, 30, 40, 1024]},
    },
    {
        "key": "moge3_s2",
        "src": MOGE3_MODELS_DIR / "moge3_stage1_480x640_s2_vit_c_int8.tflite",
        "dst": "litert/moge3_480x640/moge3_stage1_480x640_s2_vit_c_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"tokens": [1, 1201, 1024], "proj_sum": [1, 30, 40, 1024]},
        "outputs": {"encoder_feature": [1, 30, 40, 1026], "metric_scale": [1]},
    },
    {
        "key": "moge3_s3",
        "src": MOGE3_MODELS_DIR / "moge3_stage1_480x640_s3_heads_int8.tflite",
        "dst": "litert/moge3_480x640/moge3_stage1_480x640_s3_heads_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"encoder_feature": [1, 30, 40, 1026]},
        "outputs": {"raw_coord": [1, 480, 640, 3], "normal": [1, 480, 640, 3], "mask": [1, 480, 640]},
    },
    {
        "key": "moge3_stage2",
        "src": MOGE3_MODELS_DIR / "moge3_stage2_distilled_480x640_fp16.tflite",
        "dst": "litert/moge3_480x640/moge3_stage2_distilled_480x640_fp16.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "fp16",
        "inputs": {
            "rgb": [1, 480, 640, 3],
            "raw_coord": [1, 480, 640, 3],
            "normal": [1, 480, 640, 3],
            "encoder_feature": [1, 30, 40, 1026],
        },
        "outputs": {"delta_logz": [1, 480, 640, 1]},
    },
    {
        "key": "solv3r_encoder_litert",
        "src": MODELS_DIR / "litert/solv3r_encoder_378x504_int8.tflite",
        "dst": "litert/solv3r_378x504/solv3r_encoder_378x504_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"image": [1, 378, 504, 3]},
        "outputs": {"patch_feats": [1, 972, 768]},
    },
    {
        "key": "solv3r_step_litert",
        "src": MODELS_DIR / "litert/solv3r_step_378x504_int8.tflite",
        "dst": "litert/solv3r_378x504/solv3r_step_378x504_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"z": [4, 977, 768], "x0": [4, 977, 768]},
        "outputs": {"z_next": [4, 977, 768]},
    },
    {
        "key": "solv3r_decoder_litert",
        "src": MODELS_DIR / "litert/solv3r_decoder_378x504_int8.tflite",
        "dst": "litert/solv3r_378x504/solv3r_decoder_378x504_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"z_view": [1, 977, 768]},
        "outputs": {"depth_and_conf": [1, 378, 504, 2], "pose_enc": [1, 9]},
    },
    {
        "key": "moge2_vits_litert",
        "src": MODELS_DIR / "litert/moge2_vits_480x640_int8.tflite",
        "dst": "litert/moge2_480x640/moge2_vits_480x640_int8.tflite",
        "runtime": "@litertjs/core@2.6.0",
        "dtype": "weight_only_int8",
        "inputs": {"image": [1, 420, 560, 3]},
        "outputs": {"points": [1, 480, 640, 3], "normal": [1, 480, 640, 3], "mask": [1, 480, 640], "metric_scale": [1]},
    },
]

AUX_COPIES = [
    (MOGE3_OUTPUTS_DIR / "stage1_sharded_export_report.json", "litert/moge3_480x640/stage1_sharded_export_report.json"),
    (MOGE3_OUTPUTS_DIR / "litertjs_webgpu_report.json", "litert/moge3_480x640/litertjs_webgpu_report.json"),
    (OUTPUTS_DIR / "solv3r_litert_export_report.json", "litert/solv3r_378x504/solv3r_litert_export_report.json"),
    (OUTPUTS_DIR / "moge2_litert_export_report.json", "litert/moge2_480x640/moge2_litert_export_report.json"),
    (WEB_DIR / "skills/solv3r-moge-dp2-webgpu/SKILL.md", "skills/solv3r-moge-dp2-webgpu/SKILL.md"),
    (APPLE_THIRD_PARTY_DIR / "LICENSE_MODEL", "LICENSE_APPLE_ML_RESEARCH.txt"),
    (APPLE_THIRD_PARTY_DIR / "LICENSE", "LICENSE_APPLE_CODE.txt"),
]


def link_or_copy(src: Path, dst: Path) -> None:
    real_src = src.resolve()
    if not real_src.exists():
        raise FileNotFoundError(f"Missing required source file: {src} (resolved: {real_src})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(real_src, dst)
    except OSError:
        shutil.copy2(real_src, dst)


def sha256_streaming(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        fd = f.fileno()
        try:
            while True:
                buf = f.read(8 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
                total += len(buf)
        finally:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
    return h.hexdigest(), total


def parse_frontmatter(md_text: str) -> dict:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", md_text, re.DOTALL)
    if not m:
        raise ValueError("Missing YAML frontmatter block")
    data = yaml.safe_load(m.group(1))
    if not isinstance(data, dict):
        raise ValueError("YAML frontmatter must parse to a dict")
    return data


def build_license_notices() -> str:
    return """# License & Attribution Notices

This repository bundles WebGPU-ready derived weights and runtime metadata from four upstream research projects under a mixed open-source and non-commercial research license set.

## Summary by Component

| Component | Files | Upstream License | Derivative / Export Modifications |
| :--- | :--- | :--- | :--- |
| **Solv3R** (`ubc-vision/solv3r`) | `onnx/solv3r_{encoder,step,decoder}_fp16.onnx`, `litert/solv3r_378x504/solv3r_{encoder,step,decoder}_378x504_int8.tflite`, `onnx/solv3r_tokens.json` | Source code: **Apache-2.0**<br>Pretrained weights: **Non-Commercial Research / NVIDIA License** | Split into fixed-resolution `378x504` encoder, looped step, and decoder graphs for both ONNX FP16 and Weight-Only INT8 `.tflite`; removed WebGPU-incompatible ops and moved pinhole unprojection to JS. |
| **MoGe-2 ViT-S** (`Ruicheng/moge-2-vits-normal`) | `onnx/moge2_vits_fp16.onnx`, `litert/moge2_480x640/moge2_vits_480x640_int8.tflite` | **MIT License** | Exported at `420x560 -> 480x640` into WebGPU-compatible FP16 ONNX and pure <=4D Weight-Only INT8 `.tflite`. |
| **MoGe-3** (`Ruicheng/moge-3-vitl` derived) | `litert/moge3_480x640/moge3_stage1_480x640_s*_int8.tflite`, `moge3_stage2_distilled_480x640_fp16.tflite` | **MIT License** | Refactored ViT-L/14 + ConvStack into 4 pure-2D/4D Weight-Only INT8 `.tflite` shards (`<= 109 MB`/shard) plus a `bf16`-distilled 2D U-Net refiner (`MoGe3DistilledRefinerV2`, FP16 `20.22 MB`). |
| **Apple Depth Pro 2 S** (`apple/ml-depth-pro-2`) | `onnx/depthpro2s_fov_fp16.onnx`, `onnx/depthpro2s_depth_fp16.onnx` | **Apple Machine Learning Research Model License Agreement** (see [LICENSE_APPLE_ML_RESEARCH.txt](./LICENSE_APPLE_ML_RESEARCH.txt) & [LICENSE_APPLE_CODE.txt](./LICENSE_APPLE_CODE.txt)) | Exported at `288x384` into split FOV and 4-view inverse-depth ONNX FP16 Model Derivatives restricted strictly to non-commercial Research Purposes. |

## Required Apple Attribution Notice

> Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

Any redistribution or derived artifact using `depthpro2s_fov_fp16.onnx` or `depthpro2s_depth_fp16.onnx` must remain strictly within non-commercial Research Purposes, include the full text of [LICENSE_APPLE_ML_RESEARCH.txt](./LICENSE_APPLE_ML_RESEARCH.txt), and retain explicit disclosure of all Model Derivatives modifications.
"""


def build_readme(manifest: dict) -> str:
    rows = []
    n_weight_files = 0
    for key, info in manifest["models"].items():
        if info["runtime"] == "json":
            continue
        n_weight_files += 1
        rows.append(
            f"| `{key}` | `{info['hf_path']}` | `{info['runtime']}` (`{info['dtype']}`) | `{info['mb']:.2f} MB` | `{info['sha256'][:12]}...` |"
        )
    table_body = "\n".join(rows)
    return f"""---
license: other
license_name: non-commercial-research-mixed
license_link: https://huggingface.co/{REPO_ID}/blob/main/LICENSE_NOTICES.md
tags:
- webgpu
- 3d-reconstruction
- metric-depth
- litert
- onnxruntime-web
- solv3r
- moge-2
- moge-3
- depth-pro-2
- browser-ai
---

# Solv3R + MoGe-2 + MoGe-3 + Apple Depth Pro 2 S (Browser WebGPU Dual-Backend Core)

Client-side browser WebGPU model bundle (**{manifest['total_mb']:.2f} MB** across **{n_weight_files} model files** + tokens/manifests) supporting both **ONNX WebGPU (FP16)** and **Compact All-LiteRT WebGPU (INT8: 164.22 MB total for Solv3R + MoGe-2)**, plus **MoGe-3 Sharded Hybrid** and **Apple Depth Pro 2 S**.

> **Research Use Only:** Upstream Solv3R and Apple Depth Pro 2 S weights carry non-commercial research licenses. See [LICENSE_NOTICES.md](./LICENSE_NOTICES.md) and [LICENSE_APPLE_ML_RESEARCH.txt](./LICENSE_APPLE_ML_RESEARCH.txt) before redistribution.

## Model Inventory

| Key | File | Runtime & Precision | Size | SHA-256 |
| :--- | :--- | :--- | :---: | :--- |
{table_body}

- **Canonical Machine Manifest:** [manifest.json](./manifest.json)
- **Downloadable AI Agent Skill (`agentskills.io`):** [skills/solv3r-moge-dp2-webgpu/SKILL.md](./skills/solv3r-moge-dp2-webgpu/SKILL.md)

## Architecture Highlights

1. **Multi-View Poses (`onnxruntime-web` FP16 OR `@litertjs/core@2.6.0` INT8):** Solv3R encodes 4 views at `378x504`, executes 16 looped solver steps, and decodes camera poses + confidence maps without `DepthToSpace` WebGPU divergence. Under `backend=litert`, Solv3R runs in phased single-graph residency (`89.80 / 15.54 / 18.18 MB` INT8) paired with `moge2_vits_480x640_int8.tflite` (`40.70 MB`) for a compact **164.22 MB** All-LiteRT pipeline.
2. **MoGe-3 Hybrid Co-Resident (`@litertjs/core@2.6.0` in Dedicated Web Worker):**
   - Stage 1 DINOv2 ViT-L/14 + ConvStack is split into 4 Weight-Only INT8 `.tflite` shards (`94.3–108.5 MB` each, zero custom ops) to stay safely under Emscripten WASM32's graph compilation ceiling.
   - Stage 2 runs the distilled pure-2D `MoGe3DistilledRefinerV2` FP16 refiner (`20.22 MB`, `+32.9%` top-10% boundary gain vs. Stage 1) directly on GPU tensors, with Cache API persistence and automatic worker respawn into streaming mode on constrained devices.
3. **Cross-View Stage A -> B -> C Alignment:** Recovers focal/shift parameters in JS, locks global metric scale against Solv3R poses, runs 6-iteration Huber IRLS Sim(3), and applies a smooth `18x24` grid warp (`~4.3 cm` Stage C cross-view median residual verified on MoGe-2 + Solv3R vs. COLMAP GT on NVIDIA L4 WebGPU).

## Citation & Upstream Credits

- **Solv3R:** `ubc-vision/solv3r`
- **MoGe-2 & MoGe-3:** Wang et al., *MoGe: Unlocking Accurate Monocular Geometry Estimation* (`Ruicheng/moge-2-vits-normal`, `Ruicheng/moge-3-vitl`)
- **Depth Pro 2:** Apple Machine Learning Research (`apple/ml-depth-pro-2`)
"""


def validate_staging(staging_dir: Path) -> None:
    # 1. Strict agentskills.io validation for SKILL.md
    skill_path = staging_dir / "skills/solv3r-moge-dp2-webgpu/SKILL.md"
    fm_skill = parse_frontmatter(skill_path.read_text(encoding="utf-8"))
    name = fm_skill.get("name", "")
    desc = fm_skill.get("description", "")
    compat = fm_skill.get("compatibility", "")
    meta = fm_skill.get("metadata", {})
    assert isinstance(name, str) and 1 <= len(name) <= 64, f"Invalid skill name length: {name!r}"
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name), f"Invalid skill name pattern: {name!r}"
    assert name == skill_path.parent.name, f"Skill name {name!r} != folder {skill_path.parent.name!r}"
    assert isinstance(desc, str) and 1 <= len(desc) <= 1024, f"Invalid skill description len={len(str(desc))}"
    assert isinstance(compat, str) and len(compat) <= 500, f"Invalid skill compatibility len={len(str(compat))}"
    assert isinstance(meta, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()), (
        f"SKILL.md metadata must be flat string->string mapping: {meta!r}"
    )

    # 2. Validate README.md YAML frontmatter
    readme_fm = parse_frontmatter((staging_dir / "README.md").read_text(encoding="utf-8"))
    expected_lic_url = f"https://huggingface.co/{REPO_ID}/blob/main/LICENSE_NOTICES.md"
    assert readme_fm.get("license") == "other" and readme_fm.get("license_link") == expected_lic_url

    # 3. Verify zero local home-directory leakage in any .md or .json file
    for p in staging_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".json", ".txt"}:
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "/home/kaiser" in txt:
                raise AssertionError(f"Found local path '/home/kaiser' in staged file: {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Stage and validate without uploading to Hugging Face")
    parser.add_argument("--push", action="store_true", help="Upload staged repo to public Hugging Face Hub repo")
    args = parser.parse_args()
    if not args.dry_run and not args.push:
        args.dry_run = True

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    models_manifest = {}
    total_bytes = 0
    for spec in CORE_SPECS:
        dst_path = STAGING_DIR / spec["dst"]
        link_or_copy(spec["src"], dst_path)
        sha, nbytes = sha256_streaming(dst_path)
        total_bytes += nbytes
        models_manifest[spec["key"]] = {
            "hf_path": spec["dst"],
            "url": f"https://huggingface.co/{REPO_ID}/resolve/main/{spec['dst']}",
            "bytes": nbytes,
            "mb": round(nbytes / 1e6, 2),
            "sha256": sha,
            "runtime": spec["runtime"],
            "dtype": spec["dtype"],
            "inputs": spec["inputs"],
            "outputs": spec["outputs"],
        }

    aux_artifacts = []
    for src_p, rel_dst in AUX_COPIES:
        dst_p = STAGING_DIR / rel_dst
        link_or_copy(src_p, dst_p)
        sha, nbytes = sha256_streaming(dst_p)
        aux_artifacts.append({"hf_path": rel_dst, "bytes": nbytes, "sha256": sha})

    (STAGING_DIR / "LICENSE_NOTICES.md").write_text(build_license_notices(), encoding="utf-8")

    manifest = {
        "schema_version": "1.0.0",
        "repo_id": REPO_ID,
        "base_resolve_url": f"https://huggingface.co/{REPO_ID}/resolve/main",
        "skill_url": f"https://huggingface.co/{REPO_ID}/resolve/main/skills/solv3r-moge-dp2-webgpu/SKILL.md",
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "models": models_manifest,
        "artifacts": aux_artifacts,
    }
    (STAGING_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (STAGING_DIR / "README.md").write_text(build_readme(manifest), encoding="utf-8")

    validate_staging(STAGING_DIR)
    print(f"[HF-Stage] Validated {len(models_manifest)} model/config entries + {len(aux_artifacts)} aux files ({manifest['total_mb']:.2f} MB) in {STAGING_DIR}", flush=True)

    if args.push:
        api = HfApi()
        api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
        print(f"[HF-Push] Uploading {STAGING_DIR} -> https://huggingface.co/{REPO_ID} ...", flush=True)
        commit_info = api.upload_folder(
            folder_path=str(STAGING_DIR),
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Upload dual-backend Solv3R + MoGe-2 Compact INT8 LiteRT (164.22 MB), ONNX FP16, Depth Pro 2 S, MoGe-3 Hybrid, and SKILL.md v1.2.0",
        )
        print(f"[HF-Push] Upload complete: {commit_info}", flush=True)
        remote_files = api.list_repo_files(repo_id=REPO_ID, repo_type="model")
        print(f"[HF-Push] Verified {len(remote_files)} files on HF Hub:", flush=True)
        for rf in sorted(remote_files):
            print(f"  - {rf}", flush=True)
    else:
        print("[HF-Stage] Dry run complete; pass --push to upload.", flush=True)


if __name__ == "__main__":
    main()
