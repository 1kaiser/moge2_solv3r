#!/usr/bin/env python3
"""Export Apple Depth Pro 2 S (depthpro2-s + FOVEstimator) to FP16-weight ONNX graphs + verify ORT parity."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

torch.set_num_threads(3)

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = PROJECT_DIR / "web" / "models"
SAMPLE_DIR = PROJECT_DIR / "web" / "sample_frames"

DP2_REPO = Path(
    os.environ.get("DP2_REPO", str(PROJECT_DIR / "third_party" / "ml-depth-pro-2"))
).resolve()
if str(DP2_REPO / "src") not in sys.path:
    sys.path.insert(0, str(DP2_REPO / "src"))

import depth_pro_2.model as dp2_model_mod  # noqa: E402
from depth_pro_2 import create_model_and_transforms  # noqa: E402
from depth_pro_2.network.fov import sincos_2d  # noqa: E402

EXPORT_H, EXPORT_W = 288, 384  # Exact 4:3 multiple of DepthPro2 INPUT_MULTIPLE=32 & patch_size=16 -> 18x24 grid
NUM_FRAMES = 4


class DepthPro2SFovExport(nn.Module):
    """Fixed 288x384 FOVEstimator without runtime F.interpolate(antialias=True) or sincos grid allocation."""

    def __init__(self, fov_mod):
        super().__init__()
        self.trunk = fov_mod.trunk
        self.head = fov_mod.head
        self.min_fov_deg = fov_mod.min_fov_deg
        self.max_fov_deg = fov_mod.max_fov_deg
        self.num_prefix_tokens = fov_mod.num_prefix_tokens
        self.tapped_blocks = fov_mod.tapped_blocks
        self.cross_frame_blocks = fov_mod.cross_frame_blocks

        gh, gw = EXPORT_H // 16, EXPORT_W // 16  # 18, 24
        with torch.no_grad():
            rope = fov_mod.trunk.rope.get_embed(shape=(gh, gw)).clone()
            ph = (gh + 1) // 2  # ceil_mode avg_pool2d stride=2 -> 9
            pw = (gw + 1) // 2  # 12
            sc = sincos_2d(ph, pw, fov_mod.head.dim, torch.device("cpu")).unsqueeze(0).clone()
        self.register_buffer("rope_fixed", rope)
        self.register_buffer("sincos_fixed", sc)
        self.gh = gh
        self.gw = gw

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        t = self.trunk
        tokens = t.patch_embed(image).flatten(1, 2)
        b = tokens.shape[0]
        tokens = torch.cat([t.cls_token.expand(b, -1, -1), t.reg_token.expand(b, -1, -1), tokens], dim=1)
        npt = self.num_prefix_tokens
        taps = []
        for idx, blk in enumerate(t.blocks):
            out = blk(tokens, rope=self.rope_fixed)
            if idx in self.cross_frame_blocks:
                out = torch.cat([tokens[:, :npt], out[:, npt:]], dim=1)
            tokens = out
            if idx in self.tapped_blocks:
                taps.append(tokens)
        cat_taps = torch.cat(taps, dim=-1)

        hd = self.head
        split_taps = cat_taps.split(hd.embed_dim, dim=-1)
        x = hd.proj(torch.cat([norm(tp) for norm, tp in zip(hd.tap_norms, split_taps)], dim=-1))
        prefix, patches = x[:, : hd.num_prefix], x[:, hd.num_prefix :]
        patches = patches.transpose(1, 2).reshape(b, hd.dim, self.gh, self.gw)
        patches = torch.nn.functional.avg_pool2d(patches, hd.pool_stride, ceil_mode=True)
        patches = patches.flatten(2).transpose(1, 2) + self.sincos_fixed
        query = hd.query.expand(b, -1, -1)
        seq = torch.cat([query, prefix + hd.prefix_embed, patches], dim=1)
        for blk in hd.blocks:
            seq = blk(seq)
        logits = hd.out(hd.norm(seq[:, 0]))
        return self.min_fov_deg + torch.sigmoid(logits) * (self.max_fov_deg - self.min_fov_deg)


class DepthPro2SDepthExport(nn.Module):
    """Joint Cross-Frame 4-view Depth Pro 2 S depth network with vectorized batch decoder (zero Python frame loop)."""

    def __init__(self, dp2_mod):
        super().__init__()
        self.encoder = dp2_mod.encoder
        self.decoder = dp2_mod.decoder
        self.head = dp2_mod.head
        self.gh = EXPORT_H // self.encoder.patch_size  # 18
        self.gw = EXPORT_W // self.encoder.patch_size  # 24
        with torch.no_grad():
            rope_single = self.encoder.rope.get_embed(shape=(self.gh, self.gw)).clone()
            rope_joint = rope_single.repeat(NUM_FRAMES, *(1,) * (rope_single.ndim - 1)).clone()
        self.register_buffer("rope_single", rope_single)
        self.register_buffer("rope_joint", rope_joint)

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        npt = enc.num_prefix_tokens
        tokens = enc.embed(clip)
        features = []
        for idx, blk in enumerate(enc.blocks):
            if idx not in enc.cross_frame_blocks:
                tokens = blk(tokens, rope=self.rope_single)
            else:
                prefix, patches = tokens[:, :npt], tokens[:, npt:]
                joint_in = torch.cat([prefix.mean(dim=0, keepdim=True), patches.reshape(1, -1, enc.embed_dim)], dim=1)
                joint_out = blk(joint_in, rope=self.rope_joint)
                tokens = torch.cat([prefix, joint_out[:, npt:].reshape(NUM_FRAMES, -1, enc.embed_dim)], dim=1)
            if idx in enc.reassembled_blocks:
                features.append(tokens[:, npt:])

        pyramid = [
            layer(feat.transpose(1, 2).reshape(NUM_FRAMES, -1, self.gh, self.gw).contiguous())
            for layer, feat in zip(enc.reassemble, features)
        ]
        decoded = self.decoder(pyramid)
        inv_depth = self.head(decoded)[:, 0]  # (NUM_FRAMES, H, W)
        return inv_depth


def compress_weights_fp16_verified(fp32_path: Path, fp16_path: Path) -> Path:
    """Cast any stray DOUBLE constants to FLOAT (WebGPU compatibility) and compress >=256-elem FP32 weights to FP16."""
    m = onnx.load(str(fp32_path))
    for n in m.graph.node:
        if n.op_type == "Cast":
            for attr in n.attribute:
                if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                    attr.i = TensorProto.FLOAT
        elif n.op_type == "Constant":
            for attr in n.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.DOUBLE:
                    d_arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(d_arr, name=attr.t.name))

    input_names = {i.name for i in m.graph.input}
    large_fp32 = {}
    for init in m.graph.initializer:
        if init.data_type == TensorProto.DOUBLE:
            arr_f = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr_f, name=init.name))
        if init.data_type == TensorProto.FLOAT and init.name not in input_names:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                large_fp32[init.name] = arr

    cast_nodes = []
    new_inits = []
    for idx_w, init in enumerate(m.graph.initializer):
        if init.name in large_fp32:
            fp16_name = f"{init.name}__fp16"
            fp16_arr = np.clip(large_fp32[init.name], -65504.0, 65504.0).astype(np.float16)
            new_inits.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[fp16_name],
                    outputs=[init.name],
                    name=f"wfp16_cast_{idx_w}",
                    to=TensorProto.FLOAT,
                )
            )
        else:
            new_inits.append(init)

    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    existing = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(cast_nodes + existing)
    onnx.save(m, str(fp16_path))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    _ = ort.InferenceSession(str(fp16_path), sess_options=so, providers=["CPUExecutionProvider"])
    return fp16_path


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def main():
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dp2_ckpt_dir = Path(os.environ.get("DP2_CKPT_DIR", str(PROJECT_DIR / "checkpoints" / "depth-pro-2")))
    dp2_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dp2_model_mod.CHECKPOINT_DIR = dp2_ckpt_dir

    print("[DepthPro2-S] Loading official depthpro2-s (FP32)...")
    dp2_model, dp2_transform = create_model_and_transforms("depthpro2-s", device="cpu", precision=torch.float32)

    clip_tensors = []
    for k in range(NUM_FRAMES):
        rgb = np.asarray(
            Image.open(SAMPLE_DIR / f"frame_{k:02d}.jpg").convert("RGB").resize((EXPORT_W, EXPORT_H), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        clip_tensors.append(dp2_transform(rgb))
    clip_t = torch.stack(clip_tensors, dim=0)  # (4, 3, 288, 384)

    with torch.no_grad():
        ref_out = dp2_model.infer(clip_t)
        ref_fov_deg = dp2_model.fov(clip_t[:1]).numpy()
    ref_inv_d = ref_out["inverse_depth"].numpy()
    ref_f_px = float(ref_out["focallength_px"].item())
    print(f"[PyTorch Ref] DP2-S 4x {EXPORT_W}x{EXPORT_H} | f_px={ref_f_px:.2f} | fov0={ref_fov_deg[0].tolist()}")

    fov_export = DepthPro2SFovExport(dp2_model.fov).eval()
    depth_export = DepthPro2SDepthExport(dp2_model).eval()

    tmp_dir = PROJECT_DIR / "outputs" / "onnx_fp32_tmp_dp2"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fov_fp32 = tmp_dir / "depthpro2s_fov_fp32.onnx"
    fov_fp16 = MODELS_DIR / "depthpro2s_fov_fp16.onnx"
    with torch.no_grad():
        torch.onnx.export(
            fov_export,
            (clip_t[:1],),
            str(fov_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["image"],
            output_names=["fov_deg"],
        )
    compress_weights_fp16_verified(fov_fp32, fov_fp16)
    print(f"[ONNX] Exported {fov_fp16.name} ({fov_fp16.stat().st_size / 1e6:.2f} MB)")

    depth_fp32 = tmp_dir / "depthpro2s_depth_fp32.onnx"
    depth_fp16 = MODELS_DIR / "depthpro2s_depth_fp16.onnx"
    with torch.no_grad():
        torch.onnx.export(
            depth_export,
            (clip_t,),
            str(depth_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["clip"],
            output_names=["inverse_depth"],
        )
    compress_weights_fp16_verified(depth_fp32, depth_fp16)
    print(f"[ONNX] Exported {depth_fp16.name} ({depth_fp16.stat().st_size / 1e6:.2f} MB)")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    sess_fov = ort.InferenceSession(str(fov_fp16), sess_options=so, providers=["CPUExecutionProvider"])
    sess_depth = ort.InferenceSession(str(depth_fp16), sess_options=so, providers=["CPUExecutionProvider"])

    fov_ort = np.concatenate([sess_fov.run(["fov_deg"], {"image": clip_t[k : k + 1].numpy()})[0] for k in range(NUM_FRAMES)], axis=0)
    vfov_med = float(np.sort(fov_ort[:, 1])[(NUM_FRAMES - 1) // 2])
    f_px_ort = float(0.5 * EXPORT_H / np.tan(np.deg2rad(vfov_med) / 2.0))
    inv_d_ort = sess_depth.run(["inverse_depth"], {"clip": clip_t.numpy()})[0]

    fov_err = float(np.max(np.abs(fov_ort[:1] - ref_fov_deg)))
    f_px_err = abs(f_px_ort - ref_f_px)
    inv_cos = cosine_sim(inv_d_ort, ref_inv_d)
    print(
        f"[PARITY PASS] DepthPro2-S Weight-FP16 ONNX vs PyTorch FP32 | "
        f"inv_depth_cos={inv_cos:.6f} | fov0_max_err_deg={fov_err:.4f} | f_px_ort={f_px_ort:.2f} (ref={ref_f_px:.2f}) | elapsed={time.time()-t0:.1f}s"
    )
    assert inv_cos > 0.995, f"Inverse depth parity too low: {inv_cos}"
    assert fov_err < 0.5, f"FOV error too high: {fov_err}"

    shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "H": EXPORT_H,
        "W": EXPORT_W,
        "num_frames": NUM_FRAMES,
        "fov_mb": round(fov_fp16.stat().st_size / 1e6, 2),
        "depth_mb": round(depth_fp16.stat().st_size / 1e6, 2),
        "inv_depth_cos_sim": round(inv_cos, 6),
        "fov_max_err_deg": round(fov_err, 5),
        "f_px_ort": round(f_px_ort, 2),
        "f_px_ref": round(ref_f_px, 2),
        "f_px_abs_err": round(f_px_err, 3),
    }
    (MODELS_DIR / "depthpro2s_export_report.json").write_text(json.dumps(summary, indent=2))

    # Write combined manifest preserving Solv3R & MoGe-2 reports if present
    manifest_p = MODELS_DIR / "model_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    manifest["depthpro2s"] = summary
    if (MODELS_DIR / "solv3r_export_report.json").exists():
        manifest["solv3r"] = json.loads((MODELS_DIR / "solv3r_export_report.json").read_text())
    if (MODELS_DIR / "moge2_export_report.json").exists():
        manifest["moge2"] = json.loads((MODELS_DIR / "moge2_export_report.json").read_text())
    total_mb = float(summary["fov_mb"]) + float(summary["depth_mb"])
    if "solv3r" in manifest:
        total_mb += (
            float(manifest["solv3r"]["encoder_mb"])
            + float(manifest["solv3r"]["step_mb"])
            + float(manifest["solv3r"]["decoder_mb"])
        )
    if "moge2" in manifest:
        total_mb += float(manifest["moge2"]["onnx_mb"])
    manifest["total_onnx_mb"] = round(total_mb, 2)
    manifest_p.write_text(json.dumps(manifest, indent=2))
    print("[DepthPro2-S Export] Complete:", manifest)


if __name__ == "__main__":
    main()
