#!/usr/bin/env python3
"""Export Official MoGe-2 ViT-S Normal (Ruicheng/moge-2-vits-normal) to a WebGPU-ready FP16-weight ONNX graph + verify ORT parity."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import glob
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
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(3)

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = PROJECT_DIR / "web" / "models"
SAMPLE_DIR = PROJECT_DIR / "web" / "sample_frames"

DEFAULT_MOGE = (
    PROJECT_DIR / "third_party" / "MoGe"
    if (PROJECT_DIR / "third_party" / "MoGe").exists()
    else PROJECT_DIR.parent / "moge_benchmark" / "MoGe"
)
MOGE_REPO = Path(os.environ.get("MOGE_REPO", str(DEFAULT_MOGE))).resolve()
if str(MOGE_REPO) not in sys.path:
    sys.path.insert(0, str(MOGE_REPO))

from moge.model.v2 import MoGeModel  # noqa: E402
from moge.utils.geometry_torch import normalized_view_plane_uv  # noqa: E402

# In-distribution 4:3 export geometry for MoGe-2 ViT-S/14 (num_tokens_range = [1200, 3600]):
# 30 * 40 = 1200 tokens, input = 420x560 (14px patches), native ConvStack stage-4 output = 480x640 (exact 4:3)
BASE_H, BASE_W = 30, 40
NUM_TOKENS = BASE_H * BASE_W
IN_H, IN_W = BASE_H * 14, BASE_W * 14
OUT_H, OUT_W = BASE_H * 16, BASE_W * 16
ASPECT_RATIO = float(OUT_W) / float(OUT_H)
NUM_FRAMES = 4
MODEL_ID = "Ruicheng/moge-2-vits-normal"


class PureGroupNorm2d(nn.Module):
    """WebGPU-native decomposition of nn.GroupNorm into Reshape/Mean/Var ops."""

    def __init__(self, gn: nn.GroupNorm):
        super().__init__()
        self.num_groups = gn.num_groups
        self.num_channels = gn.num_channels
        self.eps = gn.eps
        if gn.affine:
            self.register_buffer("weight", gn.weight.detach().clone().view(1, gn.num_channels, 1, 1))
            self.register_buffer("bias", gn.bias.detach().clone().view(1, gn.num_channels, 1, 1))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xr = x.reshape(b, self.num_groups, c // self.num_groups, h, w)
        mean = xr.mean(dim=4, keepdim=True).mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
        diff = xr - mean
        var = (diff * diff).mean(dim=4, keepdim=True).mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
        xn = (diff / torch.sqrt(var + self.eps)).reshape(b, c, h, w)
        if self.weight is not None:
            xn = xn * self.weight + self.bias
        return xn


def replace_groupnorm_for_webgpu(mod: nn.Module):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(mod, name, PureGroupNorm2d(child))
        else:
            replace_groupnorm_for_webgpu(child)


class MoGe2ViTSExport(nn.Module):
    """Static-shape ONNX/WebGPU wrapper around MoGe-2 ViT-S Normal (420x560 in -> 480x640 points, normal, mask, scale)."""

    def __init__(self, moge_mod: MoGeModel):
        super().__init__()
        self.remap_output = moge_mod.remap_output
        enc = moge_mod.encoder
        self.backbone = enc.backbone
        self.output_projections = enc.output_projections
        self.intermediate_layers = enc.intermediate_layers
        self.embed_dim = enc.dim_features
        self.num_register_tokens = self.backbone.num_register_tokens

        self.neck = moge_mod.neck
        self.points_head = moge_mod.points_head
        self.normal_head = moge_mod.normal_head
        self.mask_head = moge_mod.mask_head
        self.scale_head = moge_mod.scale_head

        self.points_head.fp32_output_projection = False
        self.normal_head.fp32_output_projection = False

        self.register_buffer("image_mean", enc.image_mean.detach().clone())
        self.register_buffer("image_std", enc.image_std.detach().clone())

        with torch.no_grad():
            dummy_patch = torch.zeros(1, 1 + NUM_TOKENS, self.embed_dim, dtype=torch.float32)
            # Match default MoGeModel runtime pos_embed interpolation (scale_factor with interpolate_offset)
            pos_embed_fixed = self.backbone.interpolate_pos_encoding(dummy_patch, IN_H, IN_W).clone()
        self.register_buffer("pos_embed_fixed", pos_embed_fixed)

        for level in range(5):
            uv = normalized_view_plane_uv(
                width=BASE_W * (2 ** level),
                height=BASE_H * (2 ** level),
                aspect_ratio=ASPECT_RATIO,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            self.register_buffer(f"uv_{level}", uv.permute(2, 0, 1).unsqueeze(0).contiguous())

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.remap_output == "linear":
            return points
        if self.remap_output == "sinh":
            return torch.sinh(points)
        if self.remap_output == "exp":
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            return torch.cat([xy * z, z], dim=-1)
        if self.remap_output == "sinh_exp":
            xy, z = points.split([2, 1], dim=-1)
            return torch.cat([torch.sinh(xy), torch.exp(z)], dim=-1)
        raise ValueError(f"Invalid remap output type: {self.remap_output}")

    def forward(self, image: torch.Tensor):
        b = image.shape[0]
        x = (image - self.image_mean) / self.image_std
        x = self.backbone.patch_embed(x)
        x = torch.cat((self.backbone.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self.pos_embed_fixed
        if self.backbone.register_tokens is not None:
            x = torch.cat(
                (x[:, :1], self.backbone.register_tokens.expand(b, -1, -1), x[:, 1:]),
                dim=1,
            )

        total_block_len = len(self.backbone.blocks[-1]) if self.backbone.chunked_blocks else len(self.backbone.blocks)
        blocks_to_take = set(
            range(total_block_len - self.intermediate_layers, total_block_len)
            if isinstance(self.intermediate_layers, int)
            else self.intermediate_layers
        )

        outputs = []
        if self.backbone.chunked_blocks:
            i = 0
            for block_chunk in self.backbone.blocks:
                for blk in block_chunk[i:]:
                    x = blk(x)
                    if i in blocks_to_take:
                        outputs.append(x)
                    i += 1
        else:
            for i, blk in enumerate(self.backbone.blocks):
                x = blk(x)
                if i in blocks_to_take:
                    outputs.append(x)

        outputs = [self.backbone.norm(out) for out in outputs]
        cls_token = outputs[-1][:, 0]
        proj_sum = torch.stack(
            [
                proj(
                    out[:, 1 + self.num_register_tokens :]
                    .permute(0, 2, 1)
                    .reshape(b, self.embed_dim, BASE_H, BASE_W)
                    .contiguous()
                )
                for proj, out in zip(self.output_projections, outputs)
            ],
            dim=1,
        ).sum(dim=1)

        feats = [
            torch.cat([proj_sum, self.uv_0.expand(b, -1, -1, -1)], dim=1),
            self.uv_1.expand(b, -1, -1, -1),
            self.uv_2.expand(b, -1, -1, -1),
            self.uv_3.expand(b, -1, -1, -1),
            self.uv_4.expand(b, -1, -1, -1),
        ]
        neck_feats = self.neck(feats)

        points = self.points_head(neck_feats)[-1]
        normal = self.normal_head(neck_feats)[-1]
        mask = self.mask_head(neck_feats)[-1]
        metric_scale = self.scale_head(cls_token)

        points = self._remap_points(points.permute(0, 2, 3, 1))
        normal = F.normalize(normal.permute(0, 2, 3, 1), dim=-1)
        mask = mask.squeeze(1).sigmoid()
        metric_scale = metric_scale.squeeze(1).exp()
        return points, normal, mask, metric_scale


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


def resolve_ckpt_arg() -> str:
    env_ckpt = os.environ.get("MOGE2_CKPT", "").strip()
    if env_ckpt and Path(env_ckpt).exists():
        return env_ckpt
    cached = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Ruicheng--moge-2-vits-normal/snapshots/*/model.pt")))
    if cached:
        return cached[-1]
    return MODEL_ID


def update_manifest(summary: dict):
    manifest_p = MODELS_DIR / "model_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    manifest["moge2"] = summary
    if (MODELS_DIR / "solv3r_export_report.json").exists() and "solv3r" not in manifest:
        manifest["solv3r"] = json.loads((MODELS_DIR / "solv3r_export_report.json").read_text())
    if (MODELS_DIR / "depthpro2s_export_report.json").exists() and "depthpro2s" not in manifest:
        manifest["depthpro2s"] = json.loads((MODELS_DIR / "depthpro2s_export_report.json").read_text())

    total_mb = float(summary["onnx_mb"])
    if "solv3r" in manifest:
        total_mb += (
            float(manifest["solv3r"]["encoder_mb"])
            + float(manifest["solv3r"]["step_mb"])
            + float(manifest["solv3r"]["decoder_mb"])
        )
    if "depthpro2s" in manifest:
        total_mb += float(manifest["depthpro2s"]["fov_mb"]) + float(manifest["depthpro2s"]["depth_mb"])
    manifest["total_onnx_mb"] = round(total_mb, 2)
    manifest_p.write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_src = resolve_ckpt_arg()
    print(f"[MoGe-2] Loading {MODEL_ID} from {ckpt_src}...")

    moge_ref = MoGeModel.from_pretrained(ckpt_src).float().eval()
    moge_exp_src = MoGeModel.from_pretrained(ckpt_src).float().eval()
    replace_groupnorm_for_webgpu(moge_exp_src)
    moge_exp = MoGe2ViTSExport(moge_exp_src).eval()

    imgs_480_np = []
    imgs_420_np = []
    for k in range(NUM_FRAMES):
        im_orig = Image.open(SAMPLE_DIR / f"frame_{k:02d}.jpg").convert("RGB")
        im_480 = im_orig.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR)
        im_420 = im_orig.resize((IN_W, IN_H), Image.Resampling.BILINEAR)
        imgs_480_np.append(np.transpose(np.asarray(im_480, dtype=np.float32) / 255.0, (2, 0, 1)))
        imgs_420_np.append(np.transpose(np.asarray(im_420, dtype=np.float32) / 255.0, (2, 0, 1)))
    imgs_480_t = torch.from_numpy(np.stack(imgs_480_np, axis=0))
    imgs_420_t = torch.from_numpy(np.stack(imgs_420_np, axis=0))

    with torch.no_grad():
        ref_pts_list, ref_norm_list, ref_mask_list, ref_scale_list = [], [], [], []
        exact_420_list = []
        for k in range(NUM_FRAMES):
            out_k = moge_ref.forward(imgs_480_t[k : k + 1], num_tokens=NUM_TOKENS)
            ref_pts_list.append(out_k["points"][0].numpy())
            ref_norm_list.append(out_k["normal"][0].numpy())
            ref_mask_list.append(out_k["mask"][0].numpy())
            ref_scale_list.append(float(out_k["metric_scale"][0].item()))
            exact_420_list.append(
                F.interpolate(imgs_480_t[k : k + 1], (IN_H, IN_W), mode="bilinear", align_corners=False, antialias=True)
            )
        infer0 = moge_ref.infer(imgs_480_t[0], num_tokens=NUM_TOKENS, use_fp16=False)
        intr0 = infer0["intrinsics"].numpy()
        ref_fov_x_deg = float(np.rad2deg(2.0 * np.arctan(0.5 / intr0[0, 0])))
        ref_fov_y_deg = float(np.rad2deg(2.0 * np.arctan(0.5 / intr0[1, 1])))

    ref_pts = np.stack(ref_pts_list, axis=0)
    ref_norm = np.stack(ref_norm_list, axis=0)
    ref_mask = np.stack(ref_mask_list, axis=0)
    ref_scale = np.asarray(ref_scale_list, dtype=np.float32)
    print(
        f"[PyTorch Ref] MoGe-2 ViT-S 4x ({IN_W}x{IN_H} -> {OUT_W}x{OUT_H}) | "
        f"fov0=({ref_fov_x_deg:.2f}°, {ref_fov_y_deg:.2f}°) | scales={[round(s, 3) for s in ref_scale_list]}"
    )

    tmp_dir = PROJECT_DIR / "outputs" / "onnx_fp32_tmp_moge2"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    moge_fp32 = tmp_dir / "moge2_vits_fp32.onnx"
    moge_fp16 = MODELS_DIR / "moge2_vits_fp16.onnx"

    with torch.no_grad():
        torch.onnx.export(
            moge_exp,
            (imgs_420_t[:1],),
            str(moge_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["image"],
            output_names=["points", "normal", "mask", "metric_scale"],
        )
    compress_weights_fp16_verified(moge_fp32, moge_fp16)
    print(f"[ONNX] Exported {moge_fp16.name} ({moge_fp16.stat().st_size / 1e6:.2f} MB)")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    sess = ort.InferenceSession(str(moge_fp16), sess_options=so, providers=["CPUExecutionProvider"])

    exact_pts, exact_norm, exact_mask, exact_scale = [], [], [], []
    js_pts, js_norm, js_mask, js_scale = [], [], [], []
    for k in range(NUM_FRAMES):
        p_e, n_e, m_e, s_e = sess.run(["points", "normal", "mask", "metric_scale"], {"image": exact_420_list[k].numpy()})
        exact_pts.append(p_e[0])
        exact_norm.append(n_e[0])
        exact_mask.append(m_e[0])
        exact_scale.append(float(s_e[0]))

        p_j, n_j, m_j, s_j = sess.run(["points", "normal", "mask", "metric_scale"], {"image": imgs_420_t[k : k + 1].numpy()})
        js_pts.append(p_j[0])
        js_norm.append(n_j[0])
        js_mask.append(m_j[0])
        js_scale.append(float(s_j[0]))

    exact_pts = np.stack(exact_pts, axis=0)
    exact_norm = np.stack(exact_norm, axis=0)
    exact_mask = np.stack(exact_mask, axis=0)
    exact_scale = np.asarray(exact_scale, dtype=np.float32)

    pts_cos_exact = cosine_sim(exact_pts, ref_pts)
    norm_cos_exact = cosine_sim(exact_norm, ref_norm)
    mask_mae_exact = float(np.mean(np.abs(exact_mask - ref_mask)))
    scale_rel_exact = float(np.max(np.abs(exact_scale - ref_scale) / np.maximum(np.abs(ref_scale), 1e-6)))

    pts_cos_js = cosine_sim(np.stack(js_pts, axis=0), ref_pts)
    norm_cos_js = cosine_sim(np.stack(js_norm, axis=0), ref_norm)
    mask_mae_js = float(np.mean(np.abs(np.stack(js_mask, axis=0) - ref_mask)))
    scale_rel_js = float(np.max(np.abs(np.asarray(js_scale, dtype=np.float32) - ref_scale) / np.maximum(np.abs(ref_scale), 1e-6)))

    print(
        f"[PARITY EXACT] pts_cos={pts_cos_exact:.6f} | normal_cos={norm_cos_exact:.6f} | "
        f"mask_mae={mask_mae_exact:.6f} | scale_rel_err={scale_rel_exact:.6f}"
    )
    print(
        f"[PARITY BILINEAR] pts_cos={pts_cos_js:.6f} | normal_cos={norm_cos_js:.6f} | "
        f"mask_mae={mask_mae_js:.6f} | scale_rel_err={scale_rel_js:.6f} | elapsed={time.time()-t0:.1f}s"
    )

    assert pts_cos_exact > 0.995, f"Exact points parity too low: {pts_cos_exact}"
    assert norm_cos_exact > 0.995, f"Exact normal parity too low: {norm_cos_exact}"
    assert mask_mae_exact < 0.02, f"Exact mask MAE too high: {mask_mae_exact}"
    assert scale_rel_exact < 0.02, f"Exact scale rel err too high: {scale_rel_exact}"
    assert pts_cos_js > 0.99, f"Bilinear points parity too low: {pts_cos_js}"
    assert norm_cos_js > 0.99, f"Bilinear normal parity too low: {norm_cos_js}"

    shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "model_id": MODEL_ID,
        "in_H": IN_H,
        "in_W": IN_W,
        "out_H": OUT_H,
        "out_W": OUT_W,
        "num_tokens": NUM_TOKENS,
        "num_frames": NUM_FRAMES,
        "onnx_mb": round(moge_fp16.stat().st_size / 1e6, 2),
        "points_cos_sim_exact": round(pts_cos_exact, 6),
        "normal_cos_sim_exact": round(norm_cos_exact, 6),
        "mask_mae_exact": round(mask_mae_exact, 6),
        "scale_rel_err_exact": round(scale_rel_exact, 6),
        "points_cos_sim_bilinear": round(pts_cos_js, 6),
        "normal_cos_sim_bilinear": round(norm_cos_js, 6),
        "ref_fov0_x_deg": round(ref_fov_x_deg, 3),
        "ref_fov0_y_deg": round(ref_fov_y_deg, 3),
        "ref_metric_scales": [round(float(s), 4) for s in ref_scale],
        "ort_metric_scales": [round(float(s), 4) for s in js_scale],
    }
    (MODELS_DIR / "moge2_export_report.json").write_text(json.dumps(summary, indent=2))
    manifest = update_manifest(summary)
    print("[MoGe-2 Export] Complete:", manifest)


if __name__ == "__main__":
    main()
