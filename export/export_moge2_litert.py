#!/usr/bin/env python3
"""
Direct PyTorch -> NHWC TensorFlow -> LiteRT (.tflite FP16 + Weight-Only INT8) exporter
for Official MoGe-2 ViT-S Normal (Ruicheng/moge-2-vits-normal) at 4:3 (420x560 in -> 480x640 out).

Runs in isolated subprocess phases (--phase all | extract_pt | export_tf):
  1. extract_pt : Loads official MoGe-2 ViT-S checkpoint (with lightweight utils3d stub if absent),
                  extracts float32 NHWC/OHWI weights & 4-frame PyTorch FP32 references.
  2. export_tf  : Runs with CUDA_VISIBLE_DEVICES="" (CPU-only TF) to build pure <=4D WebGPU-native
                  NHWC ConcreteFunction, enforces:
                    - Gate 1: TF Eager vs PyTorch FP32 parity (cos > 0.9999, max_abs < 2e-3)
                    - Gate 2: Zero custom/Flex/XLA/L2_NORMALIZATION/READ_VARIABLE ops
                    - Gate 3: 4-frame ai_edge_litert parity (points/normal/mask cos, scale err, unit_dev)
                  Exports both Weight-Only INT8 and FP16 `.tflite` and writes moge2_litert_export_report.json.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
from PIL import Image

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(PROJECT_DIR / "web" / "models" / "litert"))).resolve()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_DIR / "outputs"))).resolve()
SAMPLE_DIR = Path(os.environ.get("SAMPLE_DIR", str(PROJECT_DIR / "web" / "sample_frames"))).resolve()

DEFAULT_MOGE_REPO = (
    PROJECT_DIR / "third_party" / "MoGe"
    if (PROJECT_DIR / "third_party" / "MoGe").exists()
    else PROJECT_DIR.parent / "moge_benchmark" / "MoGe"
)
MODEL_ID = "Ruicheng/moge-2-vits-normal"

BASE_H, BASE_W = 30, 40
NUM_TOKENS = BASE_H * BASE_W  # 1200
IN_H, IN_W = BASE_H * 14, BASE_W * 14  # 420x560
OUT_H, OUT_W = BASE_H * 16, BASE_W * 16  # 480x640
ASPECT_RATIO = float(OUT_W) / float(OUT_H)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def unit_norm_dev(vec3: np.ndarray) -> float:
    norms = np.linalg.norm(vec3.reshape(-1, 3).astype(np.float64), axis=-1)
    return float(np.mean(np.abs(norms - 1.0)))


def ensure_utils3d_stub() -> None:
    """Inject minimal utils3d stub so moge.model.v2 imports cleanly without utils3d installed."""
    for mod_name in ("utils3d_moge", "utils3d"):
        try:
            __import__(mod_name)
            return
        except ImportError:
            pass
    stub = types.ModuleType("utils3d")
    stub.pt = types.SimpleNamespace()
    stub.np = types.SimpleNamespace()
    sys.modules["utils3d"] = stub


def resolve_ckpt_arg(ckpt_arg: str) -> str:
    if ckpt_arg and Path(ckpt_arg).exists():
        return ckpt_arg
    env_ckpt = os.environ.get("MOGE2_CKPT", "").strip()
    if env_ckpt and Path(env_ckpt).exists():
        return env_ckpt
    cached = sorted(
        glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Ruicheng--moge-2-vits-normal/snapshots/*/model.pt"))
    )
    if cached:
        return cached[-1]
    return MODEL_ID


def extract_pt_phase(ckpt_src: str, moge_repo: Path, sample_dir: Path, bridge_dir: Path) -> None:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(min(8, os.cpu_count() or 3))
    ensure_utils3d_stub()
    if str(moge_repo) not in sys.path:
        sys.path.insert(0, str(moge_repo))

    from moge.model.v2 import MoGeModel  # noqa: E402
    from moge.utils.geometry_torch import normalized_view_plane_uv  # noqa: E402

    ckpt_resolved = resolve_ckpt_arg(ckpt_src)
    print(f"[MoGe2-PT] Loading {MODEL_ID} from {ckpt_resolved}...", flush=True)
    t0 = time.time()
    model = MoGeModel.from_pretrained(ckpt_resolved).float().eval().to("cpu")

    enc = model.encoder
    bb = enc.backbone
    blocks = []
    if getattr(bb, "chunked_blocks", False):
        for chunk in bb.blocks:
            for b in chunk:
                if not isinstance(b, torch.nn.Identity):
                    blocks.append(b)
    else:
        blocks = list(bb.blocks)

    first_blk = blocks[0]
    use_swiglu = hasattr(first_blk.mlp, "w12")
    has_ls = hasattr(first_blk.ls1, "gamma")
    inter_layers = (
        list(enc.intermediate_layers)
        if isinstance(enc.intermediate_layers, (list, tuple))
        else list(range(len(blocks) - int(enc.intermediate_layers), len(blocks)))
    )
    print(
        f"[MoGe2-PT] DINOv2: dim={bb.embed_dim}, depth={len(blocks)}, heads={first_blk.attn.num_heads}, "
        f"reg={bb.num_register_tokens}, swiglu={use_swiglu}, layerscale={has_ls}, inter={inter_layers}",
        flush=True,
    )

    bridge_dir.mkdir(parents=True, exist_ok=True)
    weights: dict[str, np.ndarray] = {}
    weights["image_mean"] = enc.image_mean.detach().cpu().numpy().reshape(1, 1, 1, 3).astype(np.float32)
    weights["image_std"] = enc.image_std.detach().cpu().numpy().reshape(1, 1, 1, 3).astype(np.float32)
    weights["patch_proj_w"] = np.transpose(bb.patch_embed.proj.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
    weights["patch_proj_b"] = bb.patch_embed.proj.bias.detach().cpu().numpy().astype(np.float32)
    weights["cls_token"] = bb.cls_token.detach().cpu().numpy().astype(np.float32)
    if bb.register_tokens is not None and bb.num_register_tokens > 0:
        weights["register_tokens"] = bb.register_tokens.detach().cpu().numpy().astype(np.float32)

    with torch.no_grad():
        dummy_tok = torch.zeros(1, 1 + NUM_TOKENS, bb.embed_dim, dtype=torch.float32)
        pos_fixed = bb.interpolate_pos_encoding(dummy_tok, IN_H, IN_W).detach().cpu().numpy().astype(np.float32)
    weights["pos_embed_fixed"] = pos_fixed

    for bi, blk in enumerate(blocks):
        p = f"b{bi}_"
        weights[p + "n1_w"] = blk.norm1.weight.detach().cpu().numpy().astype(np.float32)
        weights[p + "n1_b"] = blk.norm1.bias.detach().cpu().numpy().astype(np.float32)
        qkv_w = blk.attn.qkv.weight.detach().cpu().numpy().T.astype(np.float32)
        qkv_b = (
            blk.attn.qkv.bias.detach().cpu().numpy().astype(np.float32)
            if blk.attn.qkv.bias is not None
            else np.zeros(bb.embed_dim * 3, np.float32)
        )
        weights[p + "q_w"] = qkv_w[:, : bb.embed_dim].copy()
        weights[p + "k_w"] = qkv_w[:, bb.embed_dim : 2 * bb.embed_dim].copy()
        weights[p + "v_w"] = qkv_w[:, 2 * bb.embed_dim :].copy()
        weights[p + "q_b"] = qkv_b[: bb.embed_dim].copy()
        weights[p + "k_b"] = qkv_b[bb.embed_dim : 2 * bb.embed_dim].copy()
        weights[p + "v_b"] = qkv_b[2 * bb.embed_dim :].copy()
        weights[p + "proj_w"] = blk.attn.proj.weight.detach().cpu().numpy().T.astype(np.float32)
        weights[p + "proj_b"] = (
            blk.attn.proj.bias.detach().cpu().numpy().astype(np.float32)
            if blk.attn.proj.bias is not None
            else np.zeros(bb.embed_dim, np.float32)
        )
        if has_ls:
            weights[p + "ls1"] = blk.ls1.gamma.detach().cpu().numpy().astype(np.float32)
        weights[p + "n2_w"] = blk.norm2.weight.detach().cpu().numpy().astype(np.float32)
        weights[p + "n2_b"] = blk.norm2.bias.detach().cpu().numpy().astype(np.float32)
        if use_swiglu:
            weights[p + "w12_w"] = blk.mlp.w12.weight.detach().cpu().numpy().T.astype(np.float32)
            weights[p + "w12_b"] = blk.mlp.w12.bias.detach().cpu().numpy().astype(np.float32)
            weights[p + "w3_w"] = blk.mlp.w3.weight.detach().cpu().numpy().T.astype(np.float32)
            weights[p + "w3_b"] = blk.mlp.w3.bias.detach().cpu().numpy().astype(np.float32)
        else:
            weights[p + "fc1_w"] = blk.mlp.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            weights[p + "fc1_b"] = blk.mlp.fc1.bias.detach().cpu().numpy().astype(np.float32)
            weights[p + "fc2_w"] = blk.mlp.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            weights[p + "fc2_b"] = blk.mlp.fc2.bias.detach().cpu().numpy().astype(np.float32)
        if has_ls:
            weights[p + "ls2"] = blk.ls2.gamma.detach().cpu().numpy().astype(np.float32)

    weights["bb_norm_w"] = bb.norm.weight.detach().cpu().numpy().astype(np.float32)
    weights["bb_norm_b"] = bb.norm.bias.detach().cpu().numpy().astype(np.float32)

    for oi, conv in enumerate(enc.output_projections):
        weights[f"out_proj_{oi}_w"] = np.transpose(conv.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        weights[f"out_proj_{oi}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)

    for lvl in range(5):
        uv = normalized_view_plane_uv(
            width=BASE_W * (2 ** lvl),
            height=BASE_H * (2 ** lvl),
            aspect_ratio=ASPECT_RATIO,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        weights[f"uv_{lvl}"] = uv.unsqueeze(0).numpy().astype(np.float32)

    def extract_convstack(cs, prefix: str) -> dict[str, Any]:
        meta_cs: dict[str, Any] = {"num_levels": len(cs.res_blocks), "resamplers": [], "res_blocks": []}
        for i, ib in enumerate(cs.input_blocks):
            if isinstance(ib, torch.nn.Conv2d):
                weights[f"{prefix}_in_{i}_w"] = np.transpose(ib.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                weights[f"{prefix}_in_{i}_b"] = ib.bias.detach().cpu().numpy().astype(np.float32)
        for i, rs in enumerate(cs.resamplers):
            if isinstance(rs[0], torch.nn.ConvTranspose2d):
                ct = rs[0]
                c_in, c_out, _, _ = ct.weight.shape
                w_ct = ct.weight.detach().cpu().numpy()
                weights[f"{prefix}_rs_{i}_up_w"] = np.transpose(w_ct, (0, 2, 3, 1)).reshape(1, 1, c_in, 4 * c_out).astype(np.float32)
                weights[f"{prefix}_rs_{i}_up_b"] = ct.bias.detach().cpu().numpy().astype(np.float32)
                c3 = rs[1]
                weights[f"{prefix}_rs_{i}_c3_w"] = np.transpose(c3.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                weights[f"{prefix}_rs_{i}_c3_b"] = c3.bias.detach().cpu().numpy().astype(np.float32)
                meta_cs["resamplers"].append("conv_transpose")
            elif isinstance(rs[0], torch.nn.Upsample):
                c3 = rs[1]
                weights[f"{prefix}_rs_{i}_c3_w"] = np.transpose(c3.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                weights[f"{prefix}_rs_{i}_c3_b"] = c3.bias.detach().cpu().numpy().astype(np.float32)
                meta_cs["resamplers"].append("bilinear")
            else:
                raise RuntimeError(f"Unsupported resampler type in {prefix}: {type(rs[0])}")
        for i, seq in enumerate(cs.res_blocks):
            lvl_list = []
            for j, rb in enumerate(seq):
                assert isinstance(rb.layers[0], torch.nn.Identity), f"Expected Identity in_norm, got {type(rb.layers[0])}"
                assert isinstance(rb.layers[3], torch.nn.Identity), f"Expected Identity hidden_norm, got {type(rb.layers[3])}"
                for lidx, conv_idx in [(0, 2), (1, 5)]:
                    cv = rb.layers[conv_idx]
                    weights[f"{prefix}_rb_{i}_{j}_c{lidx}_w"] = np.transpose(cv.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                    weights[f"{prefix}_rb_{i}_{j}_c{lidx}_b"] = cv.bias.detach().cpu().numpy().astype(np.float32)
                has_skip_conv = isinstance(rb.skip_connection, torch.nn.Conv2d)
                if has_skip_conv:
                    weights[f"{prefix}_rb_{i}_{j}_skip_w"] = np.transpose(rb.skip_connection.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                    weights[f"{prefix}_rb_{i}_{j}_skip_b"] = rb.skip_connection.bias.detach().cpu().numpy().astype(np.float32)
                lvl_list.append({"has_skip_conv": has_skip_conv})
            meta_cs["res_blocks"].append(lvl_list)
        for i, ob in enumerate(cs.output_blocks):
            if isinstance(ob, torch.nn.Conv2d):
                weights[f"{prefix}_out_{i}_w"] = np.transpose(ob.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
                weights[f"{prefix}_out_{i}_b"] = ob.bias.detach().cpu().numpy().astype(np.float32)
        return meta_cs

    cs_meta = {
        "neck": extract_convstack(model.neck, "neck"),
        "points": extract_convstack(model.points_head, "pts"),
        "normal": extract_convstack(model.normal_head, "nrm"),
        "mask": extract_convstack(model.mask_head, "msk"),
    }

    sh_linears = [m for m in model.scale_head if isinstance(m, torch.nn.Linear)]
    for li, lin in enumerate(sh_linears):
        weights[f"scale_{li}_w"] = lin.weight.detach().cpu().numpy().T.astype(np.float32)
        weights[f"scale_{li}_b"] = lin.bias.detach().cpu().numpy().astype(np.float32)

    sample_paths = sorted(sample_dir.glob("frame_0*.jpg"))
    assert len(sample_paths) == 4, f"Expected 4 sample_frames in {sample_dir}, found {len(sample_paths)}"
    refs = []
    with torch.no_grad():
        for sp in sample_paths:
            im_orig = Image.open(sp).convert("RGB")
            im_480 = im_orig.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR)
            x_480_nchw = torch.from_numpy(np.transpose(np.asarray(im_480, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...])
            # Exact input seen by DINOv2 inside model.forward(imgs_480):
            x_420_nchw = F.interpolate(x_480_nchw, (IN_H, IN_W), mode="bilinear", align_corners=False, antialias=True)
            out = model.forward(x_480_nchw, num_tokens=NUM_TOKENS)
            refs.append({
                "name": sp.name,
                "x_nhwc": x_420_nchw.permute(0, 2, 3, 1).contiguous().numpy().astype(np.float32),
                "points": out["points"].numpy().astype(np.float32),
                "normal": out["normal"].numpy().astype(np.float32),
                "mask": out["mask"].numpy().astype(np.float32),
                "metric_scale": out["metric_scale"].numpy().astype(np.float32),
            })

    np.savez(bridge_dir / "weights.npz", **weights)
    for ri, r in enumerate(refs):
        np.savez(bridge_dir / f"ref_{ri}.npz", **{k: v for k, v in r.items() if k != "name"})

    meta = {
        "model_id": MODEL_ID,
        "embed_dim": int(bb.embed_dim),
        "depth": len(blocks),
        "num_heads": int(first_blk.attn.num_heads),
        "num_register_tokens": int(bb.num_register_tokens),
        "use_swiglu": bool(use_swiglu),
        "has_ls": bool(has_ls),
        "intermediate_layers": inter_layers,
        "norm_eps": float(first_blk.norm1.eps),
        "bb_norm_eps": float(bb.norm.eps),
        "num_scale_layers": len(sh_linears),
        "cs_meta": cs_meta,
        "sample_names": [r["name"] for r in refs],
    }
    (bridge_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[MoGe2-PT] Extracted {len(weights)} weights + {len(refs)} refs in {time.time() - t0:.1f}s", flush=True)


def export_tf_phase(bridge_dir: Path, models_dir: Path, output_dir: Path) -> None:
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

    meta = json.loads((bridge_dir / "meta.json").read_text())
    w_npz = np.load(bridge_dir / "weights.npz")
    depth = meta["depth"]
    dim = meta["embed_dim"]
    heads = meta["num_heads"]
    head_dim = dim // heads
    num_reg = meta["num_register_tokens"]
    has_ls = meta["has_ls"]
    take_set = set(meta["intermediate_layers"])
    eps1 = meta["norm_eps"]
    eps_bb = meta["bb_norm_eps"]
    cs_meta = meta["cs_meta"]

    W_inv_std = tf.Variable(1.0 / w_npz["image_std"], trainable=False, dtype=tf.float32, name="image_inv_std")
    W_l2_ones = tf.Variable(np.ones((1, 1, 3, 1), dtype=np.float32), trainable=False, dtype=tf.float32, name="l2_ones")

    # Keep compact 2-channel UV grids directly instead of precomputing multi-channel neck outputs (~74 MB savings!)
    W = {k: tf.Variable(w_npz[k], trainable=False, dtype=tf.float32, name=k) for k in w_npz.files}
    w_npz.close()
    del w_npz
    gc.collect()

    def tf_replicate_pad1(x):
        top = x[:, :1, :, :]
        bot = x[:, -1:, :, :]
        xh = tf.concat([top, x, bot], axis=1)
        left = xh[:, :, :1, :]
        right = xh[:, :, -1:, :]
        return tf.concat([left, xh, right], axis=2)

    def tf_conv3_rep(x, kern, bias):
        return tf.nn.conv2d(tf_replicate_pad1(x), kern, strides=1, padding="VALID") + bias

    def tf_conv1(x, kern, bias):
        return tf.nn.conv2d(x, kern, strides=1, padding="VALID") + bias

    def tf_run_convstack(in_feats, prefix: str, cs_m: dict, skip_in_conv_levels=()):
        outs = []
        x = None
        for i in range(cs_m["num_levels"]):
            feat = in_feats[i]
            if (i not in skip_in_conv_levels) and (f"{prefix}_in_{i}_w" in W):
                feat = tf_conv1(feat, W[f"{prefix}_in_{i}_w"], W[f"{prefix}_in_{i}_b"])
            x = feat if i == 0 else (x + feat)

            for j, rb_info in enumerate(cs_m["res_blocks"][i]):
                res = x
                h = tf.nn.relu(x)
                h = tf_conv3_rep(h, W[f"{prefix}_rb_{i}_{j}_c0_w"], W[f"{prefix}_rb_{i}_{j}_c0_b"])
                h = tf.nn.relu(h)
                h = tf_conv3_rep(h, W[f"{prefix}_rb_{i}_{j}_c1_w"], W[f"{prefix}_rb_{i}_{j}_c1_b"])
                if rb_info["has_skip_conv"]:
                    res = tf_conv1(res, W[f"{prefix}_rb_{i}_{j}_skip_w"], W[f"{prefix}_rb_{i}_{j}_skip_b"])
                x = res + h

            if f"{prefix}_out_{i}_w" in W:
                outs.append(tf_conv1(x, W[f"{prefix}_out_{i}_w"], W[f"{prefix}_out_{i}_b"]))
            else:
                outs.append(x)

            if i < cs_m["num_levels"] - 1:
                rs_mode = cs_m["resamplers"][i]
                if rs_mode == "conv_transpose":
                    up_1x1 = tf.nn.conv2d(x, W[f"{prefix}_rs_{i}_up_w"], strides=1, padding="VALID")
                    up = tf.nn.depth_to_space(up_1x1, block_size=2) + W[f"{prefix}_rs_{i}_up_b"]
                    x = tf_conv3_rep(up, W[f"{prefix}_rs_{i}_c3_w"], W[f"{prefix}_rs_{i}_c3_b"])
                elif rs_mode == "bilinear":
                    _, cur_h, cur_w, _ = x.shape
                    up = tf.image.resize(x, [int(cur_h) * 2, int(cur_w) * 2], method="bilinear")
                    x = tf_conv3_rep(up, W[f"{prefix}_rs_{i}_c3_w"], W[f"{prefix}_rs_{i}_c3_b"])
        return outs

    def tf_layernorm(x, gamma, beta, eps: float):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + eps) * gamma + beta

    class MoGe2ViTSTFModule(tf.Module):
        def __init__(self):
            super().__init__()
            self._tracked_vars = list(W.values()) + [W_inv_std, W_l2_ones]

        @tf.function(
            input_signature=[tf.TensorSpec(shape=(1, IN_H, IN_W, 3), dtype=tf.float32, name="image")],
            autograph=False,
        )
        def __call__(self, image):
            x = (image - W["image_mean"]) * W_inv_std
            x = tf.nn.conv2d(x, W["patch_proj_w"], strides=[1, 14, 14, 1], padding="VALID") + W["patch_proj_b"]
            x = tf.reshape(x, [1, NUM_TOKENS, dim])
            x = tf.concat([W["cls_token"], x], axis=1)
            x = x + W["pos_embed_fixed"]
            if num_reg > 0:
                x = tf.concat([x[:, :1, :], W["register_tokens"], x[:, 1:, :]], axis=1)

            n_seq = 1 + num_reg + NUM_TOKENS
            inter_outs = []
            scale_qk = float(head_dim ** -0.5)
            for bi in range(depth):
                p = f"b{bi}_"
                h1 = tf_layernorm(x, W[p + "n1_w"], W[p + "n1_b"], eps1)
                q = tf.matmul(h1, W[p + "q_w"]) + W[p + "q_b"]
                k = tf.matmul(h1, W[p + "k_w"]) + W[p + "k_b"]
                v = tf.matmul(h1, W[p + "v_w"]) + W[p + "v_b"]
                q = tf.transpose(tf.reshape(q, [1, n_seq, heads, head_dim]), [0, 2, 1, 3])
                k = tf.transpose(tf.reshape(k, [1, n_seq, heads, head_dim]), [0, 2, 1, 3])
                v = tf.transpose(tf.reshape(v, [1, n_seq, heads, head_dim]), [0, 2, 1, 3])
                attn = tf.matmul(q * scale_qk, k, transpose_b=True)
                attn = tf.nn.softmax(attn, axis=-1)
                aout = tf.matmul(attn, v)
                aout = tf.reshape(tf.transpose(aout, [0, 2, 1, 3]), [1, n_seq, dim])
                aout = tf.matmul(aout, W[p + "proj_w"]) + W[p + "proj_b"]
                if has_ls:
                    aout = aout * W[p + "ls1"]
                x = x + aout

                h2 = tf_layernorm(x, W[p + "n2_w"], W[p + "n2_b"], eps1)
                mout = tf.nn.gelu(tf.matmul(h2, W[p + "fc1_w"]) + W[p + "fc1_b"], approximate=False)
                mout = tf.matmul(mout, W[p + "fc2_w"]) + W[p + "fc2_b"]
                if has_ls:
                    mout = mout * W[p + "ls2"]
                x = x + mout

                if bi in take_set:
                    inter_outs.append(x)

            norm_outs = [tf_layernorm(o, W["bb_norm_w"], W["bb_norm_b"], eps_bb) for o in inter_outs]
            cls_tok = tf.reshape(norm_outs[-1][:, :1, :], [1, dim])
            proj_sum = None
            for oi, no in enumerate(norm_outs):
                pt = tf.reshape(no[:, 1 + num_reg :, :], [1, BASE_H, BASE_W, dim])
                po = tf_conv1(pt, W[f"out_proj_{oi}_w"], W[f"out_proj_{oi}_b"])
                proj_sum = po if proj_sum is None else (proj_sum + po)

            enc_feat = tf.concat([proj_sum, W["uv_0"]], axis=-1)
            neck_feats = tf_run_convstack(
                [enc_feat, W["uv_1"], W["uv_2"], W["uv_3"], W["uv_4"]],
                "neck",
                cs_meta["neck"],
            )
            pts_raw = tf_run_convstack(neck_feats, "pts", cs_meta["points"])[-1]
            # Strict STRIDED_SLICE + EXP + MUL + CONCAT (avoid SPLIT_V)
            pts_xy = pts_raw[..., :2]
            pts_z = tf.exp(pts_raw[..., 2:3])
            points = tf.concat([pts_xy * pts_z, pts_z], axis=-1)

            nrm_raw = tf_run_convstack(neck_feats, "nrm", cs_meta["normal"])[-1]
            nrm_sq = tf.nn.conv2d(nrm_raw * nrm_raw, W_l2_ones, strides=1, padding="VALID")
            normal = nrm_raw * tf.math.rsqrt(nrm_sq + 1e-12)

            msk_raw = tf_run_convstack(neck_feats, "msk", cs_meta["mask"])[-1]
            mask = tf.reshape(tf.nn.sigmoid(msk_raw), [1, OUT_H, OUT_W])

            sc = cls_tok
            n_sc = meta["num_scale_layers"]
            for li in range(n_sc):
                sc = tf.matmul(sc, W[f"scale_{li}_w"]) + W[f"scale_{li}_b"]
                if li < n_sc - 1:
                    sc = tf.nn.relu(sc)
            metric_scale = tf.exp(tf.reshape(sc, [1]))

            return {
                "points": points,
                "normal": normal,
                "mask": mask,
                "metric_scale": metric_scale,
            }

    tf_mod = MoGe2ViTSTFModule()

    # Gate 1: TF Eager vs PyTorch FP32 on ref_0
    rz0 = np.load(bridge_dir / "ref_0.npz")
    r0 = {k: rz0[k] for k in rz0.files}
    rz0.close()
    eager_out = tf_mod(tf.constant(r0["x_nhwc"], dtype=tf.float32))
    eager_metrics = {}
    for key in ("points", "normal", "mask", "metric_scale"):
        got = eager_out[key].numpy()
        ref = r0[key]
        cs = cos_sim(got, ref)
        mae = float(np.mean(np.abs(got - ref)))
        mx = float(np.max(np.abs(got - ref)))
        eager_metrics[key] = {"cos_sim": round(cs, 7), "mae": round(mae, 6), "max_abs": round(mx, 6)}
        print(f"[Gate1 MoGe2 Eager] {key:12s}: cos={cs:.7f}, mae={mae:.6f}, max_abs={mx:.6f}", flush=True)
        assert cs > 0.9999 and mx < 2e-3, f"TF Eager divergence on {key}: cos={cs}, max={mx}"
    del eager_out, r0
    gc.collect()

    sm_dir = bridge_dir / "saved_model"
    shutil.rmtree(sm_dir, ignore_errors=True)
    tf.saved_model.save(tf_mod, str(sm_dir), signatures={"serving_default": tf_mod.__call__.get_concrete_function()})
    pb_mb = round((sm_dir / "saved_model.pb").stat().st_size / 1e6, 3)
    del tf_mod
    tf.keras.backend.clear_session()
    gc.collect()

    # Load all 4 refs for Gate 3
    refs = []
    for ri, fname in enumerate(meta["sample_names"]):
        rz = np.load(bridge_dir / f"ref_{ri}.npz")
        refs.append({"name": fname, **{k: rz[k] for k in rz.files}})
        rz.close()

    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    tiers_report: dict[str, Any] = {}

    for tier in ("int8", "fp16"):
        fname = f"moge2_vits_480x640_{tier}.tflite"
        out_path = models_dir / fname
        t_conv = time.time()
        conv = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir), signature_keys=["serving_default"])
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if tier == "fp16":
            conv.target_spec.supported_types = [tf.float16]
        tfl_bytes = conv.convert()
        out_path.write_bytes(tfl_bytes)
        convert_s = round(time.time() - t_conv, 2)
        del tfl_bytes, conv
        gc.collect()

        # Gate 2: Op Hygiene
        itp = litert_cls(model_path=str(out_path), num_threads=min(8, os.cpu_count() or 4))
        itp.allocate_tensors()
        in_det = itp.get_input_details()[0]
        out_dets = itp.get_output_details()
        ops = sorted({str(d.get("op_name", "UNKNOWN")) for d in itp._get_ops_details()}) if hasattr(itp, "_get_ops_details") else []
        custom_ops = [op for op in ops if op.startswith("Flex") or "Xla" in op or "CUSTOM" in op]
        assert not custom_ops, f"Custom/Flex ops found in {fname}: {custom_ops}"
        assert "L2_NORMALIZATION" not in ops, f"WebGPU-unsupported L2_NORMALIZATION in {fname}: {ops}"
        assert "READ_VARIABLE" not in ops and "VAR_HANDLE" not in ops, f"Unfrozen variable ops in {fname}: {ops}"

        # Gate 3: 4-Frame CPU LiteRT Parity
        per_frame = []
        lats = []
        for r in refs:
            t_i = time.perf_counter()
            itp.set_tensor(in_det["index"], np.ascontiguousarray(r["x_nhwc"], dtype=np.float32))
            itp.invoke()
            lats.append((time.perf_counter() - t_i) * 1000.0)
            raw_outs = [itp.get_tensor(od["index"]).copy() for od in out_dets]
            mask = next(a for a in raw_outs if a.shape == (1, OUT_H, OUT_W))
            scale = next(a for a in raw_outs if a.shape == (1,))
            vec3s = [a for a in raw_outs if a.shape == (1, OUT_H, OUT_W, 3)]
            assert len(vec3s) == 2
            devs = sorted([(unit_norm_dev(a), a) for a in vec3s], key=lambda item: item[0])
            nrm_dev, normal = devs[0]
            pts_dev, points = devs[1]
            assert nrm_dev < 0.05 and pts_dev > 0.05, f"{fname} unit_dev check failed: nrm={nrm_dev}, pts={pts_dev}"

            per_frame.append({
                "name": r["name"],
                "points_cos": round(cos_sim(points, r["points"]), 6),
                "points_mae": round(float(np.mean(np.abs(points - r["points"]))), 5),
                "normal_cos": round(cos_sim(normal, r["normal"]), 6),
                "mask_cos": round(cos_sim(mask, r["mask"]), 6),
                "mask_mae": round(float(np.mean(np.abs(mask - r["mask"]))), 5),
                "scale_abs_err": round(float(abs(scale[0] - r["metric_scale"][0])), 6),
                "normal_unit_dev": round(nrm_dev, 6),
                "points_unit_dev": round(pts_dev, 4),
            })

        min_pts = min(f["points_cos"] for f in per_frame)
        min_nrm = min(f["normal_cos"] for f in per_frame)
        min_msk = min(f["mask_cos"] for f in per_frame)
        max_sc = max(f["scale_abs_err"] for f in per_frame)
        passed_gate3 = (min_pts >= 0.99) and (min_nrm >= 0.99) and (min_msk >= 0.99) and (max_sc < 0.05)

        tiers_report[tier] = {
            "file": fname,
            "mb": round(out_path.stat().st_size / 1e6, 2),
            "mib": round(out_path.stat().st_size / (1024 * 1024), 2),
            "saved_model_pb_mb": pb_mb,
            "convert_s": convert_s,
            "mean_cpu_ms": round(float(np.mean(lats[1:] if len(lats) > 1 else lats)), 1),
            "unique_ops": ops,
            "custom_ops": custom_ops,
            "inputs_io": [{"name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in itp.get_input_details()],
            "outputs_io": [{"name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in out_dets],
            "min_points_cos": min_pts,
            "min_normal_cos": min_nrm,
            "min_mask_cos": min_msk,
            "max_scale_abs_err": max_sc,
            "passed_gate3": passed_gate3,
            "per_frame": per_frame,
        }
        print(
            f"[Gate2/3 MoGe2-{tier.upper()}] {fname} ({tiers_report[tier]['mb']} MB) | "
            f"pts_cos>={min_pts:.5f} | nrm_cos>={min_nrm:.5f} | msk_cos>={min_msk:.5f} | "
            f"sc_err<={max_sc:.5f} | ops={len(ops)} | pass={passed_gate3}",
            flush=True,
        )
        del itp
        gc.collect()

    shutil.rmtree(sm_dir, ignore_errors=True)
    passing = [t for t in ("int8", "fp16") if tiers_report[t]["passed_gate3"]]
    assert passing, "Neither INT8 nor FP16 MoGe-2 LiteRT passed Gate 3!"
    rec_tier = min(passing, key=lambda t: tiers_report[t]["mb"])

    report = {
        "model_id": MODEL_ID,
        "input_hw": [IN_H, IN_W],
        "output_hw": [OUT_H, OUT_W],
        "recommended_tier": rec_tier,
        "recommended_file": tiers_report[rec_tier]["file"],
        "recommended_mb": tiers_report[rec_tier]["mb"],
        "eager_vs_pytorch": eager_metrics,
        "tiers": tiers_report,
    }
    report_path = output_dir / "moge2_litert_export_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[MoGe2-LiteRT] Recommended: {report['recommended_file']} ({report['recommended_mb']} MB) -> {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "extract_pt", "export_tf"], default="all")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--moge-repo", type=Path, default=DEFAULT_MOGE_REPO)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--bridge-dir", type=Path, default=Path("/tmp/moge2_litert_bridge"))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.phase == "extract_pt":
        extract_pt_phase(args.ckpt, args.moge_repo, args.sample_dir, args.bridge_dir)
    elif args.phase == "export_tf":
        export_tf_phase(args.bridge_dir, args.models_dir, args.output_dir)
    else:
        script = str(Path(__file__).resolve())
        subprocess.run(
            [
                sys.executable,
                script,
                "--phase",
                "extract_pt",
                "--ckpt",
                args.ckpt,
                "--moge-repo",
                str(args.moge_repo),
                "--sample-dir",
                str(args.sample_dir),
                "--bridge-dir",
                str(args.bridge_dir),
            ],
            check=True,
        )
        tf_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        subprocess.run(
            [
                sys.executable,
                script,
                "--phase",
                "export_tf",
                "--bridge-dir",
                str(args.bridge_dir),
                "--models-dir",
                str(args.models_dir),
                "--output-dir",
                str(args.output_dir),
            ],
            env=tf_env,
            check=True,
        )


if __name__ == "__main__":
    main()
