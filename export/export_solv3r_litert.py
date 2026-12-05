#!/usr/bin/env python3
"""
Direct PyTorch -> NHWC TensorFlow -> LiteRT (.tflite FP16 + Weight-Only INT8) exporter
for Official Solv3R (jgkwak/solv3r) at native 4:3 (S=4 views, 378x504, 16 solver calls).

Exports 3 strictly <= 4D WebGPU-native .tflite subgraphs (FP16 + Weight-Only INT8 each):
  1. solv3r_encoder_{tier}.tflite : [1, 378, 504, 3] NHWC -> [1, 972, 768] patch_feats
  2. solv3r_step_{tier}.tflite    : z [4, 977, 768], x0 [4, 977, 768] -> z_next [4, 977, 768]
     (Per-view frame_attn [<=45.8 MB] + 2-chunk per-head global_attn [<=30.5 MB] for WebGPU limits)
  3. solv3r_decoder_{tier}.tflite : z_view [1, 977, 768] -> depth_and_conf [1, 378, 504, 2], pose_enc [1, 9]

Subprocess phases (--phase all | extract_pt | export_tf | eval_e2e):
  - Gate 1: TF Eager vs PyTorch FP32 (cos > 0.9999 on enc, 1-call & 16-call step, dec)
  - Gate 2: Zero custom/Flex/XLA/L2_NORMALIZATION/READ_VARIABLE ops in all 6 .tflite graphs
  - Gate 3: Closed-loop 4-view 16-call ai_edge_litert evaluation across all 4 tier combos
            to select the smallest combo passing pose/depth/unproj parity gates.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
from PIL import Image

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(PROJECT_DIR / "web" / "models" / "litert"))).resolve()
ONNX_MODELS_DIR = Path(os.environ.get("ONNX_MODELS_DIR", str(PROJECT_DIR / "web" / "models"))).resolve()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_DIR / "outputs"))).resolve()
SAMPLE_DIR = Path(os.environ.get("SAMPLE_DIR", str(PROJECT_DIR / "web" / "sample_frames"))).resolve()

DEFAULT_CKPT = PROJECT_DIR / "checkpoints" / "solv3r" / "solv3r.safetensors"
DEFAULT_SOLV3R_REPO = Path(os.environ.get("SOLV3R_REPO", str(PROJECT_DIR / "third_party" / "solv3r")))

EXPORT_H, EXPORT_W = 378, 504
PATCH_H, PATCH_W = 27, 36
N_PATCHES = PATCH_H * PATCH_W  # 972
N_TOKENS = 5 + N_PATCHES  # 977
DIM = 768
ENC_HEADS = 12
ENC_HEAD_DIM = 64
HEAD_DIM = 384
HEAD_HEADS = 6
HEAD_HEAD_DIM = 64
NUM_VIEWS = 4
NUM_SOLVER_CALLS = 16


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def pose_enc_to_c2w_and_K_np(pose_enc: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact numpy port of solv3r.network.cameras.pose_enc_to_extri_intri + c2w OpenCV."""
    s_n = pose_enc.shape[0]
    c2w_list = []
    k_list = []
    for s in range(s_n):
        tx, ty, tz, qx, qy, qz, qw, fov_h_raw, fov_w_raw = [float(v) for v in pose_enc[s]]
        qn = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5 or 1.0
        i, j, k, r = qx / qn, qy / qn, qz / qn, qw / qn
        two_s = 2.0 / (i * i + j * j + k * k + r * r)
        R = np.array([
            [1.0 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r)],
            [two_s * (i * j + k * r), 1.0 - two_s * (i * i + k * k), two_s * (j * k - i * r)],
            [two_s * (i * k - j * r), two_s * (j * k + i * r), 1.0 - two_s * (i * i + j * j)],
        ], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = [tx, ty, tz]
        fov_h = min(max(fov_h_raw, 1e-3), np.pi - 1e-3)
        fov_w = min(max(fov_w_raw, 1e-3), np.pi - 1e-3)
        fy = (0.5 * h) / np.tan(0.5 * fov_h)
        fx = (0.5 * w) / np.tan(0.5 * fov_w)
        K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
        c2w_list.append(T)
        k_list.append(K)
    return np.stack(c2w_list, axis=0), np.stack(k_list, axis=0)


def unproject_cv_np(depths: np.ndarray, c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Exact numpy port of solv3r.export.unproject."""
    s_n, h, w = depths.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    out = np.zeros((s_n, h, w, 3), dtype=np.float32)
    for s in range(s_n):
        fx, fy = K[s, 0, 0], K[s, 1, 1]
        cx, cy = K[s, 0, 2], K[s, 1, 2]
        d = depths[s].astype(np.float64)
        xc = ((xs - cx) / fx) * d
        yc = ((ys - cy) / fy) * d
        zc = d
        pts_cam = np.stack([xc, yc, zc], axis=-1)
        R = c2w[s, :3, :3]
        t = c2w[s, :3, 3]
        pts_w = pts_cam @ R.T + t
        out[s] = pts_w.astype(np.float32)
    return out


def extract_pt_phase(ckpt_path: Path, solv3r_repo: Path, sample_dir: Path, bridge_dir: Path) -> None:
    import torch
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(min(8, os.cpu_count() or 3))
    if str(solv3r_repo) not in sys.path:
        sys.path.insert(0, str(solv3r_repo))

    from solv3r import Solv3R, cameras_from_pose_enc  # noqa: E402
    from solv3r.export import unproject  # noqa: E402
    from solv3r.images import resize as solv3r_resize  # noqa: E402
    from solv3r.network.heads import uv_grid  # noqa: E402

    if not ckpt_path.exists():
        print(f"[Solv3R-PT] Downloading jgkwak/solv3r ({ckpt_path})...", flush=True)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download("jgkwak/solv3r", "solv3r.safetensors")
        shutil.copy2(dl, ckpt_path)

    print(f"[Solv3R-PT] Loading Solv3R from {ckpt_path}...", flush=True)
    t0 = time.time()
    solv = Solv3R.from_pretrained(str(ckpt_path), device="cpu").float().eval()
    net = solv.net

    imgs_nchw_list = []
    for k in range(NUM_VIEWS):
        im = Image.open(sample_dir / f"frame_{k:02d}.jpg").convert("RGB")
        t_im = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        imgs_nchw_list.append(solv3r_resize(t_im, (EXPORT_H, EXPORT_W)))
    imgs_nchw = torch.cat(imgs_nchw_list, dim=0)
    imgs_nhwc = imgs_nchw.permute(0, 2, 3, 1).contiguous().numpy().astype(np.float32)

    with torch.no_grad():
        patch_feats_ref = net.encode_images(imgs_nchw)
        ctx_ref = solv.encode(imgs_nchw)
        z1_ref = solv.step(solv.start(ctx_ref), ctx_ref)
        z_cur = solv.start(ctx_ref)
        for _ in range(NUM_SOLVER_CALLS):
            z_cur = solv.step(z_cur, ctx_ref)
        z16_ref = z_cur
        out_ref = solv.decode(z16_ref, ctx_ref)

        ref_depth = out_ref["depth"][..., 0].numpy().astype(np.float32)
        ref_conf = out_ref["depth_conf"].numpy().astype(np.float32)
        ref_pose = out_ref["pose_enc"].numpy().astype(np.float32)
        c2w_ref, K_ref = cameras_from_pose_enc(torch.from_numpy(ref_pose), (EXPORT_H, EXPORT_W))
        ref_unproj_cv = unproject(ref_depth, c2w_ref.numpy(), K_ref.numpy()).astype(np.float32)

    bridge_dir.mkdir(parents=True, exist_ok=True)

    # Precomputed static RoPE tables [1, 1, 977, 32] matching StaticRoPE2D in export_solv3r_onnx.py
    with torch.no_grad():
        dummy_patch = torch.zeros(1, 1 + N_PATCHES, DIM, dtype=torch.float32)
        pos_embed_fixed = net.encoder.interpolate_pos_encoding(dummy_patch, EXPORT_H, EXPORT_W).numpy().astype(np.float32)
        pos_1 = net.rope_positions(1, EXPORT_H, EXPORT_W, torch.device("cpu"))
        max_seq = max(64, max(PATCH_H, PATCH_W) + 4)
        cos_t, sin_t = net.rope._compute_frequency_components(32, max_seq, torch.device("cpu"), torch.float32)
        pos_v = pos_1[0, :, 0].long()
        pos_h = pos_1[0, :, 1].long()
        rope_cos_v = cos_t[pos_v][None, None, :, :].contiguous().numpy().astype(np.float32)
        rope_sin_v = sin_t[pos_v][None, None, :, :].contiguous().numpy().astype(np.float32)
        rope_cos_h = cos_t[pos_h][None, None, :, :].contiguous().numpy().astype(np.float32)
        rope_sin_h = sin_t[pos_h][None, None, :, :].contiguous().numpy().astype(np.float32)

    # 1. Encoder weights
    enc = net.encoder
    enc_w: dict[str, np.ndarray] = {
        "image_mean": net._mean.detach().cpu().numpy().reshape(1, 1, 1, 3).astype(np.float32),
        "image_inv_std": (1.0 / net._std.detach().cpu().numpy().reshape(1, 1, 1, 3)).astype(np.float32),
        "patch_proj_w": np.transpose(enc.patch_embed.proj.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32),
        "patch_proj_b": enc.patch_embed.proj.bias.detach().cpu().numpy().astype(np.float32),
        "cls_token": enc.cls_token.detach().cpu().numpy().astype(np.float32),
        "register_tokens": enc.register_tokens.detach().cpu().numpy().astype(np.float32),
        "pos_embed_fixed": pos_embed_fixed,
        "enc_norm_w": None,  # unused placeholder; handled below
    }
    enc_w.pop("enc_norm_w")
    for bi, blk in enumerate(enc.blocks):
        p = f"eb{bi}_"
        enc_w[p + "n1_w"] = blk.norm1.weight.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "n1_b"] = blk.norm1.bias.detach().cpu().numpy().astype(np.float32)
        qkv_w = blk.attn.qkv.weight.detach().cpu().numpy().T.astype(np.float32)
        qkv_b = blk.attn.qkv.bias.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "q_w"] = qkv_w[:, :DIM].copy()
        enc_w[p + "k_w"] = qkv_w[:, DIM : 2 * DIM].copy()
        enc_w[p + "v_w"] = qkv_w[:, 2 * DIM :].copy()
        enc_w[p + "q_b"] = qkv_b[:DIM].copy()
        enc_w[p + "k_b"] = qkv_b[DIM : 2 * DIM].copy()
        enc_w[p + "v_b"] = qkv_b[2 * DIM :].copy()
        enc_w[p + "proj_w"] = blk.attn.proj.weight.detach().cpu().numpy().T.astype(np.float32)
        enc_w[p + "proj_b"] = blk.attn.proj.bias.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "ls1"] = blk.ls1.gamma.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "n2_w"] = blk.norm2.weight.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "n2_b"] = blk.norm2.bias.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "fc1_w"] = blk.mlp.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
        enc_w[p + "fc1_b"] = blk.mlp.fc1.bias.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "fc2_w"] = blk.mlp.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
        enc_w[p + "fc2_b"] = blk.mlp.fc2.bias.detach().cpu().numpy().astype(np.float32)
        enc_w[p + "ls2"] = blk.ls2.gamma.detach().cpu().numpy().astype(np.float32)

    # 2. Step weights
    def pack_gated_block(gb, prefix: str, dst: dict[str, np.ndarray]) -> dict[str, Any]:
        dst[prefix + "n1_w"] = gb.norm1.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "n1_b"] = gb.norm1.bias.detach().cpu().numpy().astype(np.float32)
        qkv_w = gb.attn.qkv.weight.detach().cpu().numpy().T.astype(np.float32)
        qkv_b = gb.attn.qkv.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "q_w"] = qkv_w[:, :DIM].copy()
        dst[prefix + "k_w"] = qkv_w[:, DIM : 2 * DIM].copy()
        dst[prefix + "v_w"] = qkv_w[:, 2 * DIM :].copy()
        dst[prefix + "q_b"] = qkv_b[:DIM].copy()
        dst[prefix + "k_b"] = qkv_b[DIM : 2 * DIM].copy()
        dst[prefix + "v_b"] = qkv_b[2 * DIM :].copy()
        dst[prefix + "qn_w"] = gb.attn.q_norm.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "qn_b"] = gb.attn.q_norm.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "kn_w"] = gb.attn.k_norm.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "kn_b"] = gb.attn.k_norm.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "proj_w"] = gb.attn.proj.weight.detach().cpu().numpy().T.astype(np.float32)
        dst[prefix + "proj_b"] = gb.attn.proj.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "ls1"] = gb.ls1.gamma.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "n2_w"] = gb.norm2.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "n2_b"] = gb.norm2.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "fc1_w"] = gb.mlp.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
        dst[prefix + "fc1_b"] = gb.mlp.fc1.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "fc2_w"] = gb.mlp.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
        dst[prefix + "fc2_b"] = gb.mlp.fc2.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "ls2"] = gb.ls2.gamma.detach().cpu().numpy().astype(np.float32)
        return {
            "n1_eps": float(gb.norm1.eps),
            "n2_eps": float(gb.norm2.eps),
            "qn_eps": float(gb.attn.q_norm.eps),
            "kn_eps": float(gb.attn.k_norm.eps),
        }

    blk = net.block
    step_w: dict[str, np.ndarray] = {
        "inj_w": blk.inj.weight.detach().cpu().numpy().T.astype(np.float32),
        "inj_b": blk.inj.bias.detach().cpu().numpy().astype(np.float32),
        "g_frame_0": blk.g_frame[0:1, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "g_frame_1": blk.g_frame[1:2, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "g_frame_2": blk.g_frame[2:3, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "g_global_0": blk.g_global[0:1, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "g_global_1": blk.g_global[1:2, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "g_global_2": blk.g_global[2:3, :].detach().cpu().numpy().reshape(1, 1, DIM).astype(np.float32),
        "target_rms_3": blk.target_rms[3].detach().cpu().numpy().reshape(1, 1, 1).astype(np.float32),
        "rope_cos_v": rope_cos_v,
        "rope_sin_v": rope_sin_v,
        "rope_cos_h": rope_cos_h,
        "rope_sin_h": rope_sin_h,
    }
    step_meta = {
        "inj_eps": float(blk.inj_norm.eps),
        "frame": pack_gated_block(blk.frame_attn, "fr_", step_w),
        "global": pack_gated_block(blk.global_attn, "gl_", step_w),
    }

    # 3. Decoder weights (ray_head.tokens + camera_head + depth_head)
    dec_w: dict[str, np.ndarray] = {
        "rope_cos_v": rope_cos_v,
        "rope_sin_v": rope_sin_v,
        "rope_cos_h": rope_cos_h,
        "rope_sin_h": rope_sin_h,
    }

    def pack_decoder_tokens(dh, prefix: str) -> dict[str, Any]:
        dec_w[prefix + "proj_in_w"] = dh.proj_in.weight.detach().cpu().numpy().T.astype(np.float32)
        dec_w[prefix + "proj_in_b"] = dh.proj_in.bias.detach().cpu().numpy().astype(np.float32)
        blk_metas = []
        for bi, b in enumerate(dh.blocks):
            bp = f"{prefix}b{bi}_"
            dec_w[bp + "n1_w"] = b.norm1.weight.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "n1_b"] = b.norm1.bias.detach().cpu().numpy().astype(np.float32)
            qkv_w = b.attn.qkv.weight.detach().cpu().numpy().T.astype(np.float32)
            qkv_b = b.attn.qkv.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "q_w"] = qkv_w[:, :HEAD_DIM].copy()
            dec_w[bp + "k_w"] = qkv_w[:, HEAD_DIM : 2 * HEAD_DIM].copy()
            dec_w[bp + "v_w"] = qkv_w[:, 2 * HEAD_DIM :].copy()
            dec_w[bp + "q_b"] = qkv_b[:HEAD_DIM].copy()
            dec_w[bp + "k_b"] = qkv_b[HEAD_DIM : 2 * HEAD_DIM].copy()
            dec_w[bp + "v_b"] = qkv_b[2 * HEAD_DIM :].copy()
            dec_w[bp + "qn_w"] = b.attn.q_norm.weight.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "qn_b"] = b.attn.q_norm.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "kn_w"] = b.attn.k_norm.weight.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "kn_b"] = b.attn.k_norm.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "proj_w"] = b.attn.proj.weight.detach().cpu().numpy().T.astype(np.float32)
            dec_w[bp + "proj_b"] = b.attn.proj.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "n2_w"] = b.norm2.weight.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "n2_b"] = b.norm2.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "fc1_w"] = b.mlp.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            dec_w[bp + "fc1_b"] = b.mlp.fc1.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[bp + "fc2_w"] = b.mlp.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            dec_w[bp + "fc2_b"] = b.mlp.fc2.bias.detach().cpu().numpy().astype(np.float32)
            blk_metas.append({
                "n1_eps": float(b.norm1.eps),
                "n2_eps": float(b.norm2.eps),
                "qn_eps": float(b.attn.q_norm.eps),
                "kn_eps": float(b.attn.k_norm.eps),
            })
        return {"depth": len(dh.blocks), "blocks": blk_metas}

    ray_tok_meta = pack_decoder_tokens(net.ray_head, "ray_")
    dep_tok_meta = pack_decoder_tokens(net.depth_head, "dep_")
    dec_w["dep_norm_w"] = net.depth_head.norm.weight.detach().cpu().numpy().astype(np.float32)
    dec_w["dep_norm_b"] = net.depth_head.norm.bias.detach().cpu().numpy().astype(np.float32)

    # CameraHead
    ch = net.camera_head
    dec_w["cam_n_w"] = ch.mlp[0].weight.detach().cpu().numpy().astype(np.float32)
    dec_w["cam_n_b"] = ch.mlp[0].bias.detach().cpu().numpy().astype(np.float32)
    dec_w["cam_l1_w"] = ch.mlp[1].weight.detach().cpu().numpy().T.astype(np.float32)
    dec_w["cam_l1_b"] = ch.mlp[1].bias.detach().cpu().numpy().astype(np.float32)
    dec_w["cam_l2_w"] = ch.mlp[3].weight.detach().cpu().numpy().T.astype(np.float32)
    dec_w["cam_l2_b"] = ch.mlp[3].bias.detach().cpu().numpy().astype(np.float32)
    dec_w["cam_fc_w"] = ch.fc_pose.weight.detach().cpu().numpy().T.astype(np.float32)
    dec_w["cam_fc_b"] = ch.fc_pose.bias.detach().cpu().numpy().astype(np.float32)

    # DepthHead dense upsample_blocks + output_block
    ar = float(EXPORT_W) / float(EXPORT_H)
    upsample_meta = []
    for ui, block in enumerate(net.depth_head.upsample_blocks):
        h_in = PATCH_H * (2 ** ui)
        w_in = PATCH_W * (2 ** ui)
        uv = uv_grid(w_in, h_in, aspect_ratio=ar, dtype=torch.float32, device=torch.device("cpu"))
        dec_w[f"dep_uv_{ui}"] = uv.unsqueeze(0).numpy().astype(np.float32)  # [1, h_in, w_in, 2]
        ct = block[0][0]
        c_in, c_out, _, _ = ct.weight.shape
        w_ct = ct.weight.detach().cpu().numpy()
        dec_w[f"dep_u{ui}_up_w"] = np.transpose(w_ct, (0, 2, 3, 1)).reshape(1, 1, c_in, 4 * c_out).astype(np.float32)
        dec_w[f"dep_u{ui}_up_b"] = ct.bias.detach().cpu().numpy().astype(np.float32)
        c3 = block[0][1]
        dec_w[f"dep_u{ui}_c3_w"] = np.transpose(c3.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        dec_w[f"dep_u{ui}_c3_b"] = c3.bias.detach().cpu().numpy().astype(np.float32)

        rb_list = []
        for rbi, rb in enumerate(block[1:]):
            gn0, cv0, gn1, cv1 = rb.layers[0], rb.layers[2], rb.layers[3], rb.layers[5]
            rp = f"dep_u{ui}_rb{rbi}_"
            dec_w[rp + "gn0_w"] = gn0.weight.detach().cpu().numpy().reshape(1, 1, 1, -1).astype(np.float32)
            dec_w[rp + "gn0_b"] = gn0.bias.detach().cpu().numpy().reshape(1, 1, 1, -1).astype(np.float32)
            dec_w[rp + "c0_w"] = np.transpose(cv0.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
            dec_w[rp + "c0_b"] = cv0.bias.detach().cpu().numpy().astype(np.float32)
            dec_w[rp + "gn1_w"] = gn1.weight.detach().cpu().numpy().reshape(1, 1, 1, -1).astype(np.float32)
            dec_w[rp + "gn1_b"] = gn1.bias.detach().cpu().numpy().reshape(1, 1, 1, -1).astype(np.float32)
            dec_w[rp + "c1_w"] = np.transpose(cv1.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
            dec_w[rp + "c1_b"] = cv1.bias.detach().cpu().numpy().astype(np.float32)
            rb_list.append({
                "h": h_in * 2,
                "w": w_in * 2,
                "c_out": int(c_out),
                "c_hid": int(cv0.out_channels),
                "g0": int(gn0.num_groups),
                "g0_eps": float(gn0.eps),
                "g1": int(gn1.num_groups),
                "g1_eps": float(gn1.eps),
            })
        upsample_meta.append({"h_in": h_in, "w_in": w_in, "res_blocks": rb_list})

    uv_final = uv_grid(EXPORT_W, EXPORT_H, aspect_ratio=ar, dtype=torch.float32, device=torch.device("cpu"))
    dec_w["dep_uv_final"] = uv_final.unsqueeze(0).numpy().astype(np.float32)
    ob0, ob2 = net.depth_head.output_block[0], net.depth_head.output_block[2]
    dec_w["dep_out0_w"] = np.transpose(ob0.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
    dec_w["dep_out0_b"] = ob0.bias.detach().cpu().numpy().astype(np.float32)
    dec_w["dep_out2_w"] = np.transpose(ob2.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
    dec_w["dep_out2_b"] = ob2.bias.detach().cpu().numpy().astype(np.float32)

    np.savez(bridge_dir / "enc_weights.npz", **enc_w)
    np.savez(bridge_dir / "step_weights.npz", **step_w)
    np.savez(bridge_dir / "dec_weights.npz", **dec_w)
    np.savez(
        bridge_dir / "pt_refs.npz",
        imgs_nhwc=imgs_nhwc,
        patch_feats=patch_feats_ref.numpy().astype(np.float32),
        x0=ctx_ref.x0.numpy().astype(np.float32),
        z1=z1_ref.numpy().astype(np.float32),
        z16=z16_ref.numpy().astype(np.float32),
        depth=ref_depth,
        conf=ref_conf,
        pose=ref_pose,
        unproj_cv=ref_unproj_cv,
    )

    meta = {
        "enc": {
            "depth": len(enc.blocks),
            "num_reg": int(enc.num_register_tokens),
            "norm_eps": float(enc.blocks[0].norm1.eps),
            "final_norm_eps": float(enc.norm.eps),
        },
        "step": step_meta,
        "dec": {
            "ray_tok": ray_tok_meta,
            "dep_tok": dep_tok_meta,
            "dep_norm_eps": float(net.depth_head.norm.eps),
            "cam_norm_eps": float(ch.mlp[0].eps),
            "upsample_blocks": upsample_meta,
        },
        "cam_tok_ref": net.camera_token[0, 0, 0].detach().cpu().numpy().reshape(1, 1, DIM).tolist(),
        "cam_tok_other": net.camera_token[0, 1, 0].detach().cpu().numpy().reshape(1, 1, DIM).tolist(),
        "reg_tok": net.register_token[0, 0].detach().cpu().numpy().reshape(1, 4, DIM).tolist(),
    }
    (bridge_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Solv3R-PT] Extracted all weights & 4-view 16-call PyTorch refs in {time.time() - t0:.1f}s", flush=True)


def _setup_cpu_tf():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    try:
        import ai_edge_litert.interpreter as litert
        litert_cls = litert.Interpreter
    except ImportError:
        litert_cls = tf.lite.Interpreter
    return tf, litert_cls


def _tf_helpers(tf):
    def tf_layernorm(x, gamma, beta, eps: float):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        out = (x - mean) * tf.math.rsqrt(var + eps)
        if gamma is not None and beta is not None:
            out = out * gamma + beta
        return out

    def tf_rotate_half(v):
        return tf.concat([-v[..., 16:], v[..., :16]], axis=-1)

    def tf_apply_rope(tokens, cos_v, sin_v, cos_h, sin_h):
        vert = tokens[..., :32]
        horz = tokens[..., 32:]
        vert = (vert * cos_v) + (tf_rotate_half(vert) * sin_v)
        horz = (horz * cos_h) + (tf_rotate_half(horz) * sin_h)
        return tf.concat([vert, horz], axis=-1)

    def tf_replicate_pad1(x):
        top = x[:, :1, :, :]
        bot = x[:, -1:, :, :]
        xh = tf.concat([top, x, bot], axis=1)
        left = xh[:, :, :1, :]
        right = xh[:, :, -1:, :]
        return tf.concat([left, xh, right], axis=2)

    def tf_conv3_rep(x, k, b):
        return tf.nn.conv2d(tf_replicate_pad1(x), k, strides=1, padding="VALID") + b

    def tf_groupnorm_nhwc(x, gamma, beta, h: int, w: int, g: int, c: int, eps: float):
        """Strictly <=4D GroupNorm reducing along axis=-1 only (Cg <= 256, W <= 288, H <= 216)."""
        cg = c // g
        xg = tf.transpose(tf.reshape(x, [1, h * w, g, cg]), [0, 2, 1, 3])  # [1, g, hw, cg]
        m0 = tf.reduce_mean(xg, axis=-1, keepdims=False)  # [1, g, hw]
        m1 = tf.reduce_mean(tf.reshape(m0, [1, g, h, w]), axis=-1, keepdims=False)  # [1, g, h]
        m2 = tf.reshape(tf.reduce_mean(m1, axis=-1, keepdims=False), [1, g, 1, 1])
        diff = xg - m2
        sq = diff * diff
        v0 = tf.reduce_mean(sq, axis=-1, keepdims=False)
        v1 = tf.reduce_mean(tf.reshape(v0, [1, g, h, w]), axis=-1, keepdims=False)
        v2 = tf.reshape(tf.reduce_mean(v1, axis=-1, keepdims=False), [1, g, 1, 1])
        xn = diff * tf.math.rsqrt(v2 + eps)
        out = tf.reshape(tf.transpose(xn, [0, 2, 1, 3]), [1, h, w, c])
        return out * gamma + beta

    return tf_layernorm, tf_apply_rope, tf_conv3_rep, tf_groupnorm_nhwc


def _convert_and_check_ops(tf, litert_cls, tf_mod, concrete_fn, sm_dir: Path, models_dir: Path, stem: str, tiers=("int8", "fp16")) -> dict[str, Any]:
    shutil.rmtree(sm_dir, ignore_errors=True)
    t_sm = time.time()
    tf.saved_model.save(tf_mod, str(sm_dir), signatures={"serving_default": concrete_fn})
    pb_mb = round((sm_dir / "saved_model.pb").stat().st_size / 1e6, 3)
    sm_s = round(time.time() - t_sm, 2)
    tf.keras.backend.clear_session()
    gc.collect()

    out_tiers: dict[str, Any] = {}
    for tier in tiers:
        fname = f"{stem}_{tier}.tflite"
        out_path = models_dir / fname
        t_c = time.time()
        conv = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir), signature_keys=["serving_default"])
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if tier == "fp16":
            conv.target_spec.supported_types = [tf.float16]
        tfl_bytes = conv.convert()
        out_path.write_bytes(tfl_bytes)
        conv_s = round(time.time() - t_c, 2)
        del tfl_bytes, conv
        gc.collect()

        # Gate 2: Op Hygiene
        itp = litert_cls(model_path=str(out_path), num_threads=min(8, os.cpu_count() or 4))
        itp.allocate_tensors()
        in_dets = itp.get_input_details()
        out_dets = itp.get_output_details()
        ops = sorted({str(d.get("op_name", "UNKNOWN")) for d in itp._get_ops_details()}) if hasattr(itp, "_get_ops_details") else []
        custom_ops = [op for op in ops if op.startswith("Flex") or "Xla" in op or "CUSTOM" in op]
        assert not custom_ops, f"Custom/Flex ops in {fname}: {custom_ops}"
        assert "L2_NORMALIZATION" not in ops, f"WebGPU-unsupported L2_NORMALIZATION in {fname}: {ops}"
        assert "READ_VARIABLE" not in ops and "VAR_HANDLE" not in ops, f"Unfrozen variable ops in {fname}: {ops}"

        out_tiers[tier] = {
            "file": fname,
            "mb": round(out_path.stat().st_size / 1e6, 2),
            "mib": round(out_path.stat().st_size / (1024 * 1024), 2),
            "saved_model_s": sm_s,
            "saved_model_pb_mb": pb_mb,
            "convert_s": conv_s,
            "unique_ops": ops,
            "custom_ops": custom_ops,
            "inputs_io": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in in_dets],
            "outputs_io": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in out_dets],
        }
        print(
            f"[Gate2 Solv3R] {fname}: {out_tiers[tier]['mb']} MB ({out_tiers[tier]['mib']} MiB) | "
            f"ops={len(ops)} (0 custom) | in={[d['name'] for d in out_tiers[tier]['inputs_io']]}",
            flush=True,
        )
        del itp
        gc.collect()

    shutil.rmtree(sm_dir, ignore_errors=True)
    return out_tiers


def export_tf_phase(bridge_dir: Path, models_dir: Path, output_dir: Path) -> None:
    tf, litert_cls = _setup_cpu_tf()
    tf_layernorm, tf_apply_rope, tf_conv3_rep, tf_groupnorm_nhwc = _tf_helpers(tf)

    meta = json.loads((bridge_dir / "meta.json").read_text())
    refs_npz = np.load(bridge_dir / "pt_refs.npz")
    refs = {k: refs_npz[k] for k in refs_npz.files}
    refs_npz.close()

    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    eager_report: dict[str, Any] = {}
    subgraphs_report: dict[str, Any] = {}

    # ------------------------------------------------------------------ 1. ENCODER
    enc_npz = np.load(bridge_dir / "enc_weights.npz")
    W_enc = {k: tf.Variable(enc_npz[k], trainable=False, dtype=tf.float32, name=k) for k in enc_npz.files}
    enc_npz.close()
    enc_meta = meta["enc"]

    class Solv3REncoderTF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(W_enc.values())

        @tf.function(input_signature=[tf.TensorSpec(shape=(1, EXPORT_H, EXPORT_W, 3), dtype=tf.float32, name="image")], autograph=False)
        def __call__(self, image):
            x = (image - W_enc["image_mean"]) * W_enc["image_inv_std"]
            x = tf.nn.conv2d(x, W_enc["patch_proj_w"], strides=[1, 14, 14, 1], padding="VALID") + W_enc["patch_proj_b"]
            x = tf.reshape(x, [1, N_PATCHES, DIM])
            x = tf.concat([W_enc["cls_token"], x], axis=1)
            x = x + W_enc["pos_embed_fixed"]
            x = tf.concat([x[:, :1, :], W_enc["register_tokens"], x[:, 1:, :]], axis=1)
            n_seq = 1 + enc_meta["num_reg"] + N_PATCHES
            scale_qk = float(ENC_HEAD_DIM ** -0.5)
            for bi in range(enc_meta["depth"]):
                p = f"eb{bi}_"
                h1 = tf_layernorm(x, W_enc[p + "n1_w"], W_enc[p + "n1_b"], enc_meta["norm_eps"])
                q = tf.matmul(h1, W_enc[p + "q_w"]) + W_enc[p + "q_b"]
                k = tf.matmul(h1, W_enc[p + "k_w"]) + W_enc[p + "k_b"]
                v = tf.matmul(h1, W_enc[p + "v_w"]) + W_enc[p + "v_b"]
                q = tf.transpose(tf.reshape(q, [1, n_seq, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
                k = tf.transpose(tf.reshape(k, [1, n_seq, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
                v = tf.transpose(tf.reshape(v, [1, n_seq, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
                attn = tf.nn.softmax(tf.matmul(q * scale_qk, k, transpose_b=True), axis=-1)
                aout = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, n_seq, DIM])
                aout = (tf.matmul(aout, W_enc[p + "proj_w"]) + W_enc[p + "proj_b"]) * W_enc[p + "ls1"]
                x = x + aout
                h2 = tf_layernorm(x, W_enc[p + "n2_w"], W_enc[p + "n2_b"], enc_meta["norm_eps"])
                mout = tf.nn.gelu(tf.matmul(h2, W_enc[p + "fc1_w"]) + W_enc[p + "fc1_b"], approximate=False)
                mout = (tf.matmul(mout, W_enc[p + "fc2_w"]) + W_enc[p + "fc2_b"]) * W_enc[p + "ls2"]
                x = x + mout
            x_norm = tf_layernorm(x, None, None, enc_meta["final_norm_eps"])
            return {"patch_feats": x_norm[:, 1 + enc_meta["num_reg"] :, :]}

    enc_mod = Solv3REncoderTF()
    enc_eager = np.concatenate([enc_mod(tf.constant(refs["imgs_nhwc"][k : k + 1]))["patch_feats"].numpy() for k in range(NUM_VIEWS)], axis=0)
    enc_cos = cos_sim(enc_eager, refs["patch_feats"])
    enc_max = float(np.max(np.abs(enc_eager - refs["patch_feats"])))
    eager_report["encoder"] = {"cos_sim": round(enc_cos, 7), "max_abs": round(enc_max, 6)}
    print(f"[Gate1 Solv3R Eager] encoder     : cos={enc_cos:.7f}, max_abs={enc_max:.6f}", flush=True)
    assert enc_cos > 0.9999 and enc_max < 2e-3, f"Encoder eager failed: cos={enc_cos}, max={enc_max}"
    subgraphs_report["encoder"] = _convert_and_check_ops(
        tf, litert_cls, enc_mod, enc_mod.__call__.get_concrete_function(), bridge_dir / "sm_enc", models_dir, "solv3r_encoder_378x504"
    )
    del enc_mod, W_enc
    gc.collect()

    # ------------------------------------------------------------------ 2. STEP
    step_npz = np.load(bridge_dir / "step_weights.npz")
    W_step = {k: tf.Variable(step_npz[k], trainable=False, dtype=tf.float32, name=k) for k in step_npz.files}
    step_npz.close()
    step_meta = meta["step"]

    class Solv3RStepTF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(W_step.values())

        def _run_frame_block(self, x):
            bm = step_meta["frame"]
            p = "fr_"
            scale_qk = float(ENC_HEAD_DIM ** -0.5)
            h1 = tf_layernorm(x, W_step[p + "n1_w"], W_step[p + "n1_b"], bm["n1_eps"])
            q = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "q_w"]) + W_step[p + "q_b"], [NUM_VIEWS, N_TOKENS, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            k = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "k_w"]) + W_step[p + "k_b"], [NUM_VIEWS, N_TOKENS, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            v = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "v_w"]) + W_step[p + "v_b"], [NUM_VIEWS, N_TOKENS, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            q = tf_apply_rope(tf_layernorm(q, W_step[p + "qn_w"], W_step[p + "qn_b"], bm["qn_eps"]), W_step["rope_cos_v"], W_step["rope_sin_v"], W_step["rope_cos_h"], W_step["rope_sin_h"])
            k = tf_apply_rope(tf_layernorm(k, W_step[p + "kn_w"], W_step[p + "kn_b"], bm["kn_eps"]), W_step["rope_cos_v"], W_step["rope_sin_v"], W_step["rope_cos_h"], W_step["rope_sin_h"])
            q_scaled = q * scale_qk
            # Per-view attention keeps each tensor <= 45.8 MB for WebGPU storage limits
            view_outs = []
            for s in range(NUM_VIEWS):
                att_s = tf.nn.softmax(tf.matmul(q_scaled[s : s + 1], k[s : s + 1], transpose_b=True), axis=-1)
                view_outs.append(tf.matmul(att_s, v[s : s + 1]))
            aout = tf.reshape(tf.transpose(tf.concat(view_outs, axis=0), [0, 2, 1, 3]), [NUM_VIEWS, N_TOKENS, DIM])
            aout = (tf.matmul(aout, W_step[p + "proj_w"]) + W_step[p + "proj_b"]) * W_step[p + "ls1"]
            x = x + W_step["g_frame_0"] * aout
            h2 = tf_layernorm(x, W_step[p + "n2_w"], W_step[p + "n2_b"], bm["n2_eps"])
            mout = tf.nn.gelu(tf.matmul(h2, W_step[p + "fc1_w"]) + W_step[p + "fc1_b"], approximate=False)
            mout = (tf.matmul(mout, W_step[p + "fc2_w"]) + W_step[p + "fc2_b"]) * W_step[p + "ls2"]
            x = x + W_step["g_frame_1"] * mout
            return W_step["g_frame_2"] * x

        def _run_global_block(self, x):
            bm = step_meta["global"]
            p = "gl_"
            n_glob = NUM_VIEWS * N_TOKENS  # 3908
            half_q = n_glob // 2  # 1954
            scale_qk = float(ENC_HEAD_DIM ** -0.5)
            h1 = tf_layernorm(x, W_step[p + "n1_w"], W_step[p + "n1_b"], bm["n1_eps"])
            q = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "q_w"]) + W_step[p + "q_b"], [1, n_glob, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            k = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "k_w"]) + W_step[p + "k_b"], [1, n_glob, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            v = tf.transpose(tf.reshape(tf.matmul(h1, W_step[p + "v_w"]) + W_step[p + "v_b"], [1, n_glob, ENC_HEADS, ENC_HEAD_DIM]), [0, 2, 1, 3])
            q_scaled = tf_layernorm(q, W_step[p + "qn_w"], W_step[p + "qn_b"], bm["qn_eps"]) * scale_qk
            k = tf_layernorm(k, W_step[p + "kn_w"], W_step[p + "kn_b"], bm["kn_eps"])
            # Per-head 2-chunk query attention keeps peak score matrix to [1, 1954, 3908] (30.5 MB)
            head_outs = []
            for hi in range(ENC_HEADS):
                q_h = q_scaled[:, hi, :, :]
                k_h = k[:, hi, :, :]
                v_h = v[:, hi, :, :]
                a0 = tf.matmul(tf.nn.softmax(tf.matmul(q_h[:, :half_q, :], k_h, transpose_b=True), axis=-1), v_h)
                a1 = tf.matmul(tf.nn.softmax(tf.matmul(q_h[:, half_q:, :], k_h, transpose_b=True), axis=-1), v_h)
                head_outs.append(tf.reshape(tf.concat([a0, a1], axis=1), [1, 1, n_glob, ENC_HEAD_DIM]))
            aout = tf.reshape(tf.transpose(tf.concat(head_outs, axis=1), [0, 2, 1, 3]), [1, n_glob, DIM])
            aout = (tf.matmul(aout, W_step[p + "proj_w"]) + W_step[p + "proj_b"]) * W_step[p + "ls1"]
            x = x + W_step["g_global_0"] * aout
            h2 = tf_layernorm(x, W_step[p + "n2_w"], W_step[p + "n2_b"], bm["n2_eps"])
            mout = tf.nn.gelu(tf.matmul(h2, W_step[p + "fc1_w"]) + W_step[p + "fc1_b"], approximate=False)
            mout = (tf.matmul(mout, W_step[p + "fc2_w"]) + W_step[p + "fc2_b"]) * W_step[p + "ls2"]
            x = x + W_step["g_global_1"] * mout
            return W_step["g_global_2"] * x

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=(NUM_VIEWS, N_TOKENS, DIM), dtype=tf.float32, name="z"),
                tf.TensorSpec(shape=(NUM_VIEWS, N_TOKENS, DIM), dtype=tf.float32, name="x0"),
            ],
            autograph=False,
        )
        def __call__(self, z, x0):
            inj = tf.matmul(tf_layernorm(x0, None, None, step_meta["inj_eps"]), W_step["inj_w"]) + W_step["inj_b"]
            y = self._run_frame_block(z + inj)
            y = self._run_global_block(tf.reshape(y, [1, NUM_VIEWS * N_TOKENS, DIM]))
            y_sq = y * y
            ms_c = tf.reduce_mean(y_sq, axis=-1, keepdims=False)  # [1, 3908]
            ms = tf.reshape(tf.reduce_mean(ms_c, axis=-1, keepdims=False), [1, 1, 1])
            ms_safe = ms + tf.nn.relu(1e-12 - ms)
            scale = W_step["target_rms_3"] * tf.math.rsqrt(ms_safe)
            return {"z_next": tf.reshape(y * scale, [NUM_VIEWS, N_TOKENS, DIM])}

    step_mod = Solv3RStepTF()
    x0_tf = tf.constant(refs["x0"], dtype=tf.float32)
    z_cur = tf.constant(refs["x0"], dtype=tf.float32)
    z1_eager = None
    for ci in range(NUM_SOLVER_CALLS):
        z_cur = step_mod(z_cur, x0_tf)["z_next"]
        if ci == 0:
            z1_eager = z_cur.numpy()
    z16_eager = z_cur.numpy()
    s1_cos, s1_max = cos_sim(z1_eager, refs["z1"]), float(np.max(np.abs(z1_eager - refs["z1"])))
    s16_cos, s16_max = cos_sim(z16_eager, refs["z16"]), float(np.max(np.abs(z16_eager - refs["z16"])))
    eager_report["step_call1"] = {"cos_sim": round(s1_cos, 7), "max_abs": round(s1_max, 6)}
    eager_report["step_call16"] = {"cos_sim": round(s16_cos, 7), "max_abs": round(s16_max, 6)}
    print(f"[Gate1 Solv3R Eager] step_call1  : cos={s1_cos:.7f}, max_abs={s1_max:.6f}", flush=True)
    print(f"[Gate1 Solv3R Eager] step_call16 : cos={s16_cos:.7f}, max_abs={s16_max:.6f}", flush=True)
    assert s1_cos > 0.9999 and s1_max < 2e-3, f"Step call 1 eager failed: cos={s1_cos}, max={s1_max}"
    assert s16_cos > 0.9999 and s16_max < 5e-3, f"Step call 16 eager failed: cos={s16_cos}, max={s16_max}"
    subgraphs_report["step"] = _convert_and_check_ops(
        tf, litert_cls, step_mod, step_mod.__call__.get_concrete_function(), bridge_dir / "sm_step", models_dir, "solv3r_step_378x504"
    )
    del step_mod, W_step
    gc.collect()

    # ------------------------------------------------------------------ 3. DECODER
    dec_npz = np.load(bridge_dir / "dec_weights.npz")
    W_dec = {k: tf.Variable(dec_npz[k], trainable=False, dtype=tf.float32, name=k) for k in dec_npz.files}
    dec_npz.close()
    dec_meta = meta["dec"]

    class Solv3RDecoderTF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(W_dec.values())

        def _run_tokens(self, z_view, prefix: str, tok_meta: dict):
            x = tf.matmul(z_view, W_dec[prefix + "proj_in_w"]) + W_dec[prefix + "proj_in_b"]
            scale_qk = float(HEAD_HEAD_DIM ** -0.5)
            for bi, bm in enumerate(tok_meta["blocks"]):
                bp = f"{prefix}b{bi}_"
                h1 = tf_layernorm(x, W_dec[bp + "n1_w"], W_dec[bp + "n1_b"], bm["n1_eps"])
                q = tf.transpose(tf.reshape(tf.matmul(h1, W_dec[bp + "q_w"]) + W_dec[bp + "q_b"], [1, N_TOKENS, HEAD_HEADS, HEAD_HEAD_DIM]), [0, 2, 1, 3])
                k = tf.transpose(tf.reshape(tf.matmul(h1, W_dec[bp + "k_w"]) + W_dec[bp + "k_b"], [1, N_TOKENS, HEAD_HEADS, HEAD_HEAD_DIM]), [0, 2, 1, 3])
                v = tf.transpose(tf.reshape(tf.matmul(h1, W_dec[bp + "v_w"]) + W_dec[bp + "v_b"], [1, N_TOKENS, HEAD_HEADS, HEAD_HEAD_DIM]), [0, 2, 1, 3])
                q = tf_apply_rope(tf_layernorm(q, W_dec[bp + "qn_w"], W_dec[bp + "qn_b"], bm["qn_eps"]), W_dec["rope_cos_v"], W_dec["rope_sin_v"], W_dec["rope_cos_h"], W_dec["rope_sin_h"])
                k = tf_apply_rope(tf_layernorm(k, W_dec[bp + "kn_w"], W_dec[bp + "kn_b"], bm["kn_eps"]), W_dec["rope_cos_v"], W_dec["rope_sin_v"], W_dec["rope_cos_h"], W_dec["rope_sin_h"])
                attn = tf.nn.softmax(tf.matmul(q * scale_qk, k, transpose_b=True), axis=-1)
                aout = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, N_TOKENS, HEAD_DIM])
                x = x + (tf.matmul(aout, W_dec[bp + "proj_w"]) + W_dec[bp + "proj_b"])
                h2 = tf_layernorm(x, W_dec[bp + "n2_w"], W_dec[bp + "n2_b"], bm["n2_eps"])
                mout = tf.nn.gelu(tf.matmul(h2, W_dec[bp + "fc1_w"]) + W_dec[bp + "fc1_b"], approximate=False)
                x = x + (tf.matmul(mout, W_dec[bp + "fc2_w"]) + W_dec[bp + "fc2_b"])
            return x

        @tf.function(input_signature=[tf.TensorSpec(shape=(1, N_TOKENS, DIM), dtype=tf.float32, name="z_view")], autograph=False)
        def __call__(self, z_view):
            # CameraHead via ray_head.tokens[:, 0]
            ray_toks = self._run_tokens(z_view, "ray_", dec_meta["ray_tok"])
            cam = tf_layernorm(ray_toks[:, 0, :], W_dec["cam_n_w"], W_dec["cam_n_b"], dec_meta["cam_norm_eps"])
            cam = tf.nn.relu(tf.matmul(cam, W_dec["cam_l1_w"]) + W_dec["cam_l1_b"])
            cam = tf.nn.relu(tf.matmul(cam, W_dec["cam_l2_w"]) + W_dec["cam_l2_b"])
            pose_raw = tf.matmul(cam, W_dec["cam_fc_w"]) + W_dec["cam_fc_b"]
            pose_enc = tf.concat([pose_raw[:, :7], tf.nn.relu(pose_raw[:, 7:])], axis=-1)

            # DepthHead
            dep_toks = self._run_tokens(z_view, "dep_", dec_meta["dep_tok"])
            dep_norm = tf_layernorm(dep_toks, W_dec["dep_norm_w"], W_dec["dep_norm_b"], dec_meta["dep_norm_eps"])
            x = tf.reshape(dep_norm[:, 5:, :], [1, PATCH_H, PATCH_W, HEAD_DIM])
            for ui, um in enumerate(dec_meta["upsample_blocks"]):
                x = tf.concat([x, W_dec[f"dep_uv_{ui}"]], axis=-1)
                up_1x1 = tf.nn.conv2d(x, W_dec[f"dep_u{ui}_up_w"], strides=1, padding="VALID")
                up = tf.nn.depth_to_space(up_1x1, block_size=2) + W_dec[f"dep_u{ui}_up_b"]
                x = tf_conv3_rep(up, W_dec[f"dep_u{ui}_c3_w"], W_dec[f"dep_u{ui}_c3_b"])
                for rbi, rbm in enumerate(um["res_blocks"]):
                    rp = f"dep_u{ui}_rb{rbi}_"
                    h = tf_groupnorm_nhwc(x, W_dec[rp + "gn0_w"], W_dec[rp + "gn0_b"], rbm["h"], rbm["w"], rbm["g0"], rbm["c_out"], rbm["g0_eps"])
                    h = tf.nn.relu(h)
                    h = tf_conv3_rep(h, W_dec[rp + "c0_w"], W_dec[rp + "c0_b"])
                    h = tf_groupnorm_nhwc(h, W_dec[rp + "gn1_w"], W_dec[rp + "gn1_b"], rbm["h"], rbm["w"], rbm["g1"], rbm["c_hid"], rbm["g1_eps"])
                    h = tf.nn.relu(h)
                    h = tf_conv3_rep(h, W_dec[rp + "c1_w"], W_dec[rp + "c1_b"])
                    x = x + h

            x = tf.image.resize(x, [EXPORT_H, EXPORT_W], method="bilinear")
            x = tf.concat([x, W_dec["dep_uv_final"]], axis=-1)
            out_h = tf.nn.relu(tf_conv3_rep(x, W_dec["dep_out0_w"], W_dec["dep_out0_b"]))
            out_raw = tf.nn.conv2d(out_h, W_dec["dep_out2_w"], strides=1, padding="VALID") + W_dec["dep_out2_b"]
            raw_d = out_raw[..., 0:1]
            raw_c = out_raw[..., 1:2]
            depth = tf.exp(raw_d - tf.nn.relu(raw_d - 15.0))
            conf = tf.exp(raw_c) + 1.0
            depth_and_conf = tf.concat([depth, conf], axis=-1)
            return {"depth_and_conf": depth_and_conf, "pose_enc": pose_enc}

    dec_mod = Solv3RDecoderTF()
    d_list, c_list, p_list = [], [], []
    for k in range(NUM_VIEWS):
        eo = dec_mod(tf.constant(refs["z16"][k : k + 1]))
        dc = eo["depth_and_conf"].numpy()[0]
        d_list.append(dc[..., 0])
        c_list.append(dc[..., 1])
        p_list.append(eo["pose_enc"].numpy()[0])
    d_eager, c_eager, p_eager = np.stack(d_list, axis=0), np.stack(c_list, axis=0), np.stack(p_list, axis=0)
    d_cos, d_max = cos_sim(d_eager, refs["depth"]), float(np.max(np.abs(d_eager - refs["depth"])))
    c_cos = cos_sim(c_eager, refs["conf"])
    p_cos, p_max = cos_sim(p_eager, refs["pose"]), float(np.max(np.abs(p_eager - refs["pose"])))
    eager_report["decoder"] = {
        "depth_cos_sim": round(d_cos, 7),
        "depth_max_abs": round(d_max, 6),
        "conf_cos_sim": round(c_cos, 7),
        "pose_cos_sim": round(p_cos, 7),
        "pose_max_abs": round(p_max, 6),
    }
    print(f"[Gate1 Solv3R Eager] decoder     : depth_cos={d_cos:.7f}, conf_cos={c_cos:.7f}, pose_max_abs={p_max:.6f}", flush=True)
    assert d_cos > 0.9999 and c_cos > 0.9999 and p_max < 2e-3, f"Decoder eager failed: d_cos={d_cos}, p_max={p_max}"
    subgraphs_report["decoder"] = _convert_and_check_ops(
        tf, litert_cls, dec_mod, dec_mod.__call__.get_concrete_function(), bridge_dir / "sm_dec", models_dir, "solv3r_decoder_378x504"
    )
    del dec_mod, W_dec
    gc.collect()

    tf_summary = {
        "H": EXPORT_H,
        "W": EXPORT_W,
        "n_patches": N_PATCHES,
        "n_tokens": N_TOKENS,
        "embed_dim": DIM,
        "num_solver_calls": NUM_SOLVER_CALLS,
        "eager_vs_pytorch": eager_report,
        "subgraphs": subgraphs_report,
    }
    (bridge_dir / "tf_summary.json").write_text(json.dumps(tf_summary, indent=2))
    print("[Solv3R TF Export] All 6 .tflite graphs exported and passed Gates 1 & 2.", flush=True)


def _clean_io_name(name: str) -> str:
    base = str(name).split(":")[0]
    if base.startswith("serving_default_"):
        base = base[len("serving_default_") :]
    return base


def eval_e2e_phase(bridge_dir: Path, models_dir: Path, output_dir: Path, checksums_path: Path | None) -> None:
    _, litert_cls = _setup_cpu_tf()
    meta = json.loads((bridge_dir / "meta.json").read_text())
    tf_summary = json.loads((bridge_dir / "tf_summary.json").read_text())
    refs_npz = np.load(bridge_dir / "pt_refs.npz")
    refs = {k: refs_npz[k] for k in refs_npz.files}
    refs_npz.close()

    cam_ref = np.asarray(meta["cam_tok_ref"], dtype=np.float32)
    cam_oth = np.asarray(meta["cam_tok_other"], dtype=np.float32)
    reg_tok = np.asarray(meta["reg_tok"], dtype=np.float32)
    cam_all = np.concatenate([cam_ref, np.repeat(cam_oth, NUM_VIEWS - 1, axis=0)], axis=0)
    reg_all = np.repeat(reg_tok, NUM_VIEWS, axis=0)

    n_threads = min(8, os.cpu_count() or 4)
    combos = [
        ("all_int8", "int8", "int8", "int8"),
        ("enc_int8_step_fp16_dec_int8", "int8", "fp16", "int8"),
        ("enc_int8_step_fp16_dec_fp16", "int8", "fp16", "fp16"),
        ("all_fp16", "fp16", "fp16", "fp16"),
    ]

    ref_checksums = json.loads(checksums_path.read_text()) if checksums_path and checksums_path.exists() else None
    combos_report: dict[str, Any] = {}

    for combo_name, enc_t, step_t, dec_t in combos:
        t0 = time.perf_counter()
        itp_enc = litert_cls(model_path=str(models_dir / f"solv3r_encoder_378x504_{enc_t}.tflite"), num_threads=n_threads)
        itp_enc.allocate_tensors()
        enc_in = itp_enc.get_input_details()[0]
        enc_out = itp_enc.get_output_details()[0]

        pf_list = []
        for s in range(NUM_VIEWS):
            itp_enc.set_tensor(enc_in["index"], np.ascontiguousarray(refs["imgs_nhwc"][s : s + 1], dtype=np.float32))
            itp_enc.invoke()
            pf_list.append(itp_enc.get_tensor(enc_out["index"]).copy())
        patch_feats = np.concatenate(pf_list, axis=0)
        del itp_enc

        x0 = np.concatenate([cam_all, reg_all, patch_feats], axis=1).astype(np.float32)

        itp_step = litert_cls(model_path=str(models_dir / f"solv3r_step_378x504_{step_t}.tflite"), num_threads=n_threads)
        itp_step.allocate_tensors()
        step_in_map = {_clean_io_name(d["name"]): d["index"] for d in itp_step.get_input_details()}
        assert "z" in step_in_map and "x0" in step_in_map, f"Expected explicit z and x0 input names, got {step_in_map}"
        step_out = itp_step.get_output_details()[0]

        z_cur = np.ascontiguousarray(x0.copy(), dtype=np.float32)
        x0_c = np.ascontiguousarray(x0, dtype=np.float32)
        call_deltas = []
        for _ in range(NUM_SOLVER_CALLS):
            itp_step.set_tensor(step_in_map["z"], z_cur)
            itp_step.set_tensor(step_in_map["x0"], x0_c)
            itp_step.invoke()
            z_next = itp_step.get_tensor(step_out["index"]).copy()
            call_deltas.append(round(float(np.sqrt(np.mean((z_next - z_cur) ** 2))), 5))
            z_cur = z_next
        del itp_step

        itp_dec = litert_cls(model_path=str(models_dir / f"solv3r_decoder_378x504_{dec_t}.tflite"), num_threads=n_threads)
        itp_dec.allocate_tensors()
        dec_in = itp_dec.get_input_details()[0]
        dec_outs = itp_dec.get_output_details()

        d_arrs, c_arrs, p_arrs = [], [], []
        for s in range(NUM_VIEWS):
            itp_dec.set_tensor(dec_in["index"], np.ascontiguousarray(z_cur[s : s + 1], dtype=np.float32))
            itp_dec.invoke()
            raw_outs = [itp_dec.get_tensor(od["index"]).copy() for od in dec_outs]
            dc = next(a for a in raw_outs if a.ndim == 4 and a.shape[-1] == 2)
            pe = next(a for a in raw_outs if a.ndim == 2 and a.shape[-1] == 9)
            d_arrs.append(dc[0, ..., 0])
            c_arrs.append(dc[0, ..., 1])
            p_arrs.append(pe[0])
        del itp_dec

        depths = np.stack(d_arrs, axis=0)
        confs = np.stack(c_arrs, axis=0)
        poses = np.stack(p_arrs, axis=0)
        c2w, K = pose_enc_to_c2w_and_K_np(poses, EXPORT_H, EXPORT_W)
        unproj_cv = unproject_cv_np(depths, c2w, K)

        pose_err = float(np.max(np.abs(poses - refs["pose"])))
        depth_cos = cos_sim(depths, refs["depth"])
        conf_cos = cos_sim(confs, refs["conf"])
        unproj_cos = cos_sim(unproj_cv, refs["unproj_cv"])
        depth_med_rel = float(
            max(
                abs(float(np.median(depths[s])) - float(np.median(refs["depth"][s])))
                / max(float(np.median(refs["depth"][s])), 1e-6)
                for s in range(NUM_VIEWS)
            )
        )
        unproj_center_err = 0.0
        for s in range(NUM_VIEWS):
            c_got = np.median((unproj_cv[s] * np.array([1.0, -1.0, -1.0], np.float32)).reshape(-1, 3), axis=0)
            c_ref = (
                np.asarray(ref_checksums["views"][s]["unproj_center_gl"], dtype=np.float32)
                if ref_checksums
                else np.median((refs["unproj_cv"][s] * np.array([1.0, -1.0, -1.0], np.float32)).reshape(-1, 3), axis=0)
            )
            unproj_center_err = max(unproj_center_err, float(np.linalg.norm(c_got - c_ref)))

        total_mb = round(
            tf_summary["subgraphs"]["encoder"][enc_t]["mb"]
            + tf_summary["subgraphs"]["step"][step_t]["mb"]
            + tf_summary["subgraphs"]["decoder"][dec_t]["mb"],
            2,
        )
        passed_gate3 = (
            pose_err < 0.02
            and depth_med_rel < 0.03
            and depth_cos >= 0.99
            and unproj_center_err < 0.05
        )
        combos_report[combo_name] = {
            "tiers": {"encoder": enc_t, "step": step_t, "decoder": dec_t},
            "files": {
                "encoder": f"solv3r_encoder_378x504_{enc_t}.tflite",
                "step": f"solv3r_step_378x504_{step_t}.tflite",
                "decoder": f"solv3r_decoder_378x504_{dec_t}.tflite",
            },
            "total_mb": total_mb,
            "elapsed_cpu_s": round(time.perf_counter() - t0, 2),
            "pose_enc_max_abs_err": round(pose_err, 6),
            "depth_med_max_rel_err": round(depth_med_rel, 6),
            "depth_cos_sim": round(depth_cos, 6),
            "conf_cos_sim": round(conf_cos, 6),
            "unproj_cos_sim": round(unproj_cos, 6),
            "unproj_center_max_err": round(unproj_center_err, 6),
            "call_deltas": call_deltas,
            "passed_gate3": passed_gate3,
        }
        print(
            f"[Gate3 Solv3R {combo_name:26s}] {total_mb:6.2f} MB | pose_err={pose_err:.5f} | "
            f"d_med_rel={depth_med_rel:.5f} | d_cos={depth_cos:.5f} | unproj_c={unproj_center_err:.5f} | pass={passed_gate3}",
            flush=True,
        )

    passing = [k for k, v in combos_report.items() if v["passed_gate3"]]
    assert passing, f"No Solv3R LiteRT tier combo passed Gate 3! Metrics: {combos_report}"
    # Prefer smallest passing combo
    rec_name = min(passing, key=lambda k: combos_report[k]["total_mb"])
    rec = combos_report[rec_name]

    report = {
        **tf_summary,
        "recommended_combo": rec_name,
        "recommended_tiers": rec["tiers"],
        "recommended_files": rec["files"],
        "recommended_total_mb": rec["total_mb"],
        "combos": combos_report,
    }
    report_path = output_dir / "solv3r_litert_export_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[Solv3R-LiteRT] Recommended: {rec_name} ({rec['total_mb']} MB) -> {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "extract_pt", "export_tf", "eval_e2e"], default="all")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--solv3r-repo", type=Path, default=DEFAULT_SOLV3R_REPO)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--checksums", type=Path, default=ONNX_MODELS_DIR / "solv3r_ref_checksums.json")
    parser.add_argument("--bridge-dir", type=Path, default=Path("/tmp/solv3r_litert_bridge"))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.phase == "extract_pt":
        extract_pt_phase(args.ckpt, args.solv3r_repo, args.sample_dir, args.bridge_dir)
    elif args.phase == "export_tf":
        export_tf_phase(args.bridge_dir, args.models_dir, args.output_dir)
    elif args.phase == "eval_e2e":
        eval_e2e_phase(args.bridge_dir, args.models_dir, args.output_dir, args.checksums)
    else:
        script = str(Path(__file__).resolve())
        subprocess.run(
            [
                sys.executable,
                script,
                "--phase",
                "extract_pt",
                "--ckpt",
                str(args.ckpt),
                "--solv3r-repo",
                str(args.solv3r_repo),
                "--sample-dir",
                str(args.sample_dir),
                "--bridge-dir",
                str(args.bridge_dir),
            ],
            check=True,
        )
        tf_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        for ph in ("export_tf", "eval_e2e"):
            cmd = [
                sys.executable,
                script,
                "--phase",
                ph,
                "--bridge-dir",
                str(args.bridge_dir),
                "--models-dir",
                str(args.models_dir),
                "--output-dir",
                str(args.output_dir),
            ]
            if ph == "eval_e2e":
                cmd.extend(["--checksums", str(args.checksums)])
            subprocess.run(cmd, env=tf_env, check=True)


if __name__ == "__main__":
    main()
