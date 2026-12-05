#!/usr/bin/env python3
"""Export Official Solv3R (jgkwak/solv3r) to 3 modular FP16-weight ONNX graphs + verify ORT parity."""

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
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

torch.set_num_threads(3)

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = PROJECT_DIR / "web" / "models"
SAMPLE_DIR = PROJECT_DIR / "web" / "sample_frames"

DEFAULT_CKPT = PROJECT_DIR / "checkpoints" / "solv3r" / "solv3r.safetensors"
CKPT_PATH = Path(os.environ.get("SOLV3R_CKPT", str(DEFAULT_CKPT)))

DEFAULT_SOLV3R = (
    PROJECT_DIR / "third_party" / "solv3r"
    if (PROJECT_DIR / "third_party" / "solv3r").exists()
    else PROJECT_DIR / "third_party" / "solv3r"
)
SOLV3R_REPO = Path(os.environ.get("SOLV3R_REPO", str(DEFAULT_SOLV3R))).resolve()
if str(SOLV3R_REPO) not in sys.path:
    sys.path.insert(0, str(SOLV3R_REPO))

from solv3r import Solv3R, cameras_from_pose_enc  # noqa: E402
from solv3r.export import unproject  # noqa: E402
from solv3r.images import resize as solv3r_resize  # noqa: E402
import solv3r.network.heads as solv_heads  # noqa: E402


def _float32_concat_uv(x: torch.Tensor, aspect_ratio: float) -> torch.Tensor:
    """Pure float32 replacement for heads._concat_uv so ONNX never emits float64/double Constants."""
    h, w = x.shape[-2:]
    ar = float(aspect_ratio)
    denom = (1.0 + ar * ar) ** 0.5
    span_x = float(ar / denom)
    span_y = float(1.0 / denom)
    u = np.linspace(-span_x * (w - 1) / w, span_x * (w - 1) / w, w, dtype=np.float32)
    v = np.linspace(-span_y * (h - 1) / h, span_y * (h - 1) / h, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    uv = torch.from_numpy(np.stack([uu, vv], axis=0)).unsqueeze(0).to(device=x.device, dtype=torch.float32)
    return torch.cat([x.float(), uv.expand(x.shape[0], -1, -1, -1)], dim=1)


solv_heads._concat_uv = _float32_concat_uv

EXPORT_H, EXPORT_W = 378, 504  # Native Solv3R 4:3 (LONG_SIDE=504, patch_size=14 -> 27x36 = 972 patches + 5 view tokens = 977 tokens)
PATCH_H, PATCH_W = EXPORT_H // 14, EXPORT_W // 14
N_PATCHES = PATCH_H * PATCH_W
N_TOKENS = 5 + N_PATCHES
NUM_SOLVER_CALLS = 16


class MatMulGroupNorm2d(nn.Module):
    """WebGPU-safe GroupNorm using strictly 2D MatMul reductions (ZERO ReduceMean, ZERO Pow, ZERO 5D tensors)."""

    def __init__(self, gn: nn.GroupNorm, h: int, w: int):
        super().__init__()
        self.num_groups = gn.num_groups
        self.num_channels = gn.num_channels
        self.eps = gn.eps
        cg = gn.num_channels // gn.num_groups
        self.register_buffer("inv_w", torch.full((w, 1), 1.0 / w, dtype=torch.float32))
        self.register_buffer("inv_h", torch.full((h, 1), 1.0 / h, dtype=torch.float32))
        self.register_buffer("inv_cg", torch.full((cg, 1), 1.0 / cg, dtype=torch.float32))
        if gn.affine:
            self.register_buffer("weight", gn.weight.detach().clone().view(1, gn.num_channels, 1, 1))
            self.register_buffer("bias", gn.bias.detach().clone().view(1, gn.num_channels, 1, 1))
        else:
            self.weight = None
            self.bias = None

    def _mean3(self, t: torch.Tensor, b: int, g: int, cg: int, h: int, w: int) -> torch.Tensor:
        y = torch.matmul(t.reshape(b * g * cg * h, w), self.inv_w)
        y = torch.matmul(y.reshape(b * g * cg, h), self.inv_h)
        return torch.matmul(y.reshape(b * g, cg), self.inv_cg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        g = self.num_groups
        cg = c // g
        m = self._mean3(x, b, g, cg, h, w)
        diff = x.reshape(b * g, cg * h * w) - m
        v = self._mean3(diff * diff, b, g, cg, h, w)
        xn = (diff / torch.sqrt(v + self.eps)).reshape(b, c, h, w)
        if self.weight is not None:
            xn = xn * self.weight + self.bias
        return xn


class PadCh4Conv2d(nn.Module):
    """Pads Conv2d input channels to a multiple of 4 using a static zero buffer for WebGPU vec4 alignment."""

    def __init__(self, conv: nn.Conv2d, h: int, w: int):
        super().__init__()
        cin = conv.in_channels
        pad_c = (4 - (cin % 4)) % 4
        self.pad_c = pad_c
        if pad_c > 0:
            self.register_buffer("zero_pad", torch.zeros(1, pad_c, h, w, dtype=torch.float32))
        else:
            self.zero_pad = None
        self.conv = nn.Conv2d(
            in_channels=cin + pad_c,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
        )
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :cin, :, :].copy_(conv.weight.detach())
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_c > 0:
            x = torch.cat([x, self.zero_pad.expand(x.shape[0], -1, -1, -1)], dim=1)
        return self.conv(x)


class Conv2dUpsample2x(nn.Module):
    """Replaces ConvTranspose2d(k=2, s=2) with mul-4 padded 1x1 Conv2d + strictly-4D 2x2 interleave."""

    def __init__(self, ct: nn.ConvTranspose2d, h_in: int, w_in: int):
        super().__init__()
        assert ct.kernel_size == (2, 2) and ct.stride == (2, 2) and ct.padding == (0, 0) and ct.groups == 1
        cin, cout, _, _ = ct.weight.shape
        w00 = ct.weight[:, :, 0, 0].T.contiguous().view(cout, cin, 1, 1)
        w01 = ct.weight[:, :, 0, 1].T.contiguous().view(cout, cin, 1, 1)
        w10 = ct.weight[:, :, 1, 0].T.contiguous().view(cout, cin, 1, 1)
        w11 = ct.weight[:, :, 1, 1].T.contiguous().view(cout, cin, 1, 1)
        raw_conv = nn.Conv2d(cin, cout * 4, kernel_size=1, bias=False)
        with torch.no_grad():
            raw_conv.weight.copy_(torch.cat([w00, w01, w10, w11], dim=0))
        self.conv = PadCh4Conv2d(raw_conv, h_in, w_in)
        self.cout = cout
        if ct.bias is not None:
            self.register_buffer("bias", ct.bias.detach().clone().view(1, cout, 1, 1))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        c = self.cout
        y = self.conv(x)
        y00, y01, y10, y11 = torch.split(y, [c, c, c, c], dim=1)
        r0 = torch.cat([y00.reshape(b, c * h, w, 1), y01.reshape(b, c * h, w, 1)], dim=3).reshape(b * c, h, 1, 2 * w)
        r1 = torch.cat([y10.reshape(b, c * h, w, 1), y11.reshape(b, c * h, w, 1)], dim=3).reshape(b * c, h, 1, 2 * w)
        out = torch.cat([r0, r1], dim=2).reshape(b, c, 2 * h, 2 * w)
        if self.bias is not None:
            out = out + self.bias
        return out


def _replace_groupnorm_matmul(mod: nn.Module, h: int, w: int):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(mod, name, MatMulGroupNorm2d(child, h, w))
        else:
            _replace_groupnorm_matmul(child, h, w)


def rewrite_depth_head_for_webgpu(depth_head: nn.Module):
    """Eliminate GroupNorm ReduceMean, ConvTranspose, and non-mul4 Conv channels from depth_head."""
    for idx, block in enumerate(depth_head.upsample_blocks):
        h_in = PATCH_H * (2 ** idx)
        w_in = PATCH_W * (2 ** idx)
        h_out, w_out = h_in * 2, w_in * 2
        if isinstance(block[0][0], nn.ConvTranspose2d):
            block[0][0] = Conv2dUpsample2x(block[0][0], h_in, w_in)
        for sub in block[1:]:
            _replace_groupnorm_matmul(sub, h_out, w_out)
    if isinstance(depth_head.output_block[0], nn.Conv2d) and depth_head.output_block[0].in_channels % 4 != 0:
        depth_head.output_block[0] = PadCh4Conv2d(depth_head.output_block[0], EXPORT_H, EXPORT_W)


class StaticRoPE2D(nn.Module):
    """ONNX-clean 2D RoPE with precomputed static float32 buffers (zero Gather / int64)."""

    def __init__(self, cos_table: torch.Tensor, sin_table: torch.Tensor, pos_1: torch.Tensor):
        super().__init__()
        pos_v = pos_1[0, :, 0].long()
        pos_h = pos_1[0, :, 1].long()
        self.register_buffer("cos_v", cos_table[pos_v][None, None, :, :].contiguous().clone())
        self.register_buffer("sin_v", sin_table[pos_v][None, None, :, :].contiguous().clone())
        self.register_buffer("cos_h", cos_table[pos_h][None, None, :, :].contiguous().clone())
        self.register_buffer("sin_h", sin_table[pos_h][None, None, :, :].contiguous().clone())

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, tokens: torch.Tensor, positions=None) -> torch.Tensor:
        vertical, horizontal = tokens.chunk(2, dim=-1)
        vertical = (vertical * self.cos_v) + (self._rotate_features(vertical) * self.sin_v)
        horizontal = (horizontal * self.cos_h) + (self._rotate_features(horizontal) * self.sin_h)
        return torch.cat((vertical, horizontal), dim=-1)


class Solv3REncoderExport(nn.Module):
    """Single-image DINOv2 ViT-B/14 encoder with precomputed 378x504 pos_embed."""

    def __init__(self, solv_net, pos_embed_fixed: torch.Tensor):
        super().__init__()
        self.encoder = solv_net.encoder
        self.register_buffer("_mean", solv_net._mean.clone())
        self.register_buffer("_std", solv_net._std.clone())
        self.register_buffer("pos_embed_fixed", pos_embed_fixed.clone())

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self._mean) / self._std
        x = self.encoder.patch_embed(x)
        cls_tok = self.encoder.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tok, x), dim=1)
        x = x + self.pos_embed_fixed
        reg_tok = self.encoder.register_tokens.expand(x.shape[0], -1, -1)
        x = torch.cat((x[:, :1], reg_tok, x[:, 1:]), dim=1)
        for blk in self.encoder.blocks:
            x = blk(x)
        return self.encoder.norm(x)[:, self.encoder.num_register_tokens + 1 :]


class Solv3RStepExport(nn.Module):
    """Single looped SolverBlock call with dynamic batch size S, static float32 RoPE, and single-axis 1D RMS."""

    def __init__(self, solv_net):
        super().__init__()
        self.block = solv_net.block

    def forward(self, z: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        S, P, C = z.shape
        y = self.block._frame(z, x0, pos=True)
        y = self.block.global_attn(y.reshape(1, S * P, C), self.block.g_global)
        rms = (y * y).reshape(S, P, C).mean(dim=2).mean(dim=1).mean(dim=0).clamp_min(1e-12).sqrt().reshape(1, 1, 1)
        return self.block._rescale(y, rms).reshape(S, P, C)


class Solv3RDecoderExport(nn.Module):
    """Per-view depth + confidence + CameraHead pose_enc decoder (zero ReduceMean / ConvTranspose / non-mul4 Conv / DepthToSpace)."""

    def __init__(self, solv_net):
        super().__init__()
        self.ray_head = solv_net.ray_head
        self.depth_head = solv_net.depth_head
        self.camera_head = solv_net.camera_head
        self.patch_start_idx = solv_net.patch_start_idx

    def _run_depth_head_stages(self, z_view: torch.Tensor):
        B = z_view.shape[0]
        aspect_ratio = float(EXPORT_W) / float(EXPORT_H)
        feats = self.depth_head.tokens(z_view, pos=True)
        x = self.depth_head.norm(feats)[:, self.patch_start_idx :]
        x = x.permute(0, 2, 1).reshape(B, -1, PATCH_H, PATCH_W)
        t0 = x
        stage_outs = []
        for block in self.depth_head.upsample_blocks:
            x = _float32_concat_uv(x, aspect_ratio)
            x = block[0](x)
            stage_outs.append(x)
            for layer in block[1:]:
                x = layer(x)
            stage_outs.append(x)
        x = F.interpolate(x, scale_factor=1.75, mode="bilinear", align_corners=False)
        t_resize = x
        x = _float32_concat_uv(x, aspect_ratio)
        depth_out = self.depth_head.output_block(x.float())
        depth = torch.exp(depth_out[:, 0, :, :].clamp(max=15.0))
        conf = torch.exp(depth_out[:, 1, :, :]) + 1.0
        return depth, conf, (t0, stage_outs[0], stage_outs[1], stage_outs[2], stage_outs[3], stage_outs[5], t_resize)

    def forward(self, z_view: torch.Tensor):
        ray_features = self.ray_head.tokens(z_view, pos=True)
        depth, conf, _ = self._run_depth_head_stages(z_view)
        cam_raw = self.camera_head.mlp(ray_features[:, 0])
        pose = self.camera_head.fc_pose(cam_raw)
        pose_enc = torch.cat([pose[:, :7], F.relu(pose[:, 7:])], dim=-1)
        return depth, conf, pose_enc


class DepthHeadProbeExport(nn.Module):
    """Diagnostic wrapper returning all intermediate depth_head feature stages for view-0 WebGPU probing."""

    def __init__(self, dec_mod: Solv3RDecoderExport):
        super().__init__()
        self.dec = dec_mod

    def forward(self, z_view: torch.Tensor):
        depth, _, stages = self.dec._run_depth_head_stages(z_view)
        return (*stages, depth)


def sanitize_fp32_onnx(src_path: Path, dst_path: Path) -> Path:
    """Eliminate any stray DOUBLE constants/initializers while keeping pure FP32 weights."""
    m = onnx.load(str(src_path))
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
    for init in m.graph.initializer:
        if init.data_type == TensorProto.DOUBLE:
            arr_f = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr_f, name=init.name))
    onnx.save(m, str(dst_path))
    return dst_path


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
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CKPT_PATH.exists():
        print("[Solv3R] Downloading jgkwak/solv3r (solv3r.safetensors)...")
        dl_path = hf_hub_download("jgkwak/solv3r", "solv3r.safetensors")
        shutil.copy2(dl_path, CKPT_PATH)
    print(f"[Solv3R] Checkpoint ready: {CKPT_PATH} ({CKPT_PATH.stat().st_size / 1e6:.2f} MB)")

    solv_ref = Solv3R.from_pretrained(str(CKPT_PATH), device="cpu").float().eval()

    imgs_list = []
    for k in range(4):
        im = Image.open(SAMPLE_DIR / f"frame_{k:02d}.jpg").convert("RGB")
        t_im = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        imgs_list.append(solv3r_resize(t_im, (EXPORT_H, EXPORT_W)))
    imgs_t = torch.cat(imgs_list, dim=0)

    with torch.no_grad():
        ctx_ref = solv_ref.encode(imgs_t)
        z_ref = solv_ref.solve(ctx_ref, calls=NUM_SOLVER_CALLS)
        out_ref = solv_ref.decode(z_ref, ctx_ref)
    ref_depth = out_ref["depth"][..., 0].numpy()
    ref_pose = out_ref["pose_enc"].numpy()
    c2w_ref, K_ref = cameras_from_pose_enc(torch.from_numpy(ref_pose), (EXPORT_H, EXPORT_W))
    ref_unproj_cv = unproject(ref_depth, c2w_ref.numpy(), K_ref.numpy())
    print(f"[PyTorch Ref] Solv3R 4x {EXPORT_W}x{EXPORT_H}, {NUM_SOLVER_CALLS} calls done.")

    tokens_json = {
        "H": EXPORT_H,
        "W": EXPORT_W,
        "patch_size": 14,
        "patch_h": PATCH_H,
        "patch_w": PATCH_W,
        "n_patches": N_PATCHES,
        "n_tokens": N_TOKENS,
        "embed_dim": 768,
        "camera_token_ref": solv_ref.net.camera_token[0, 0, 0].detach().numpy().tolist(),
        "camera_token_other": solv_ref.net.camera_token[0, 1, 0].detach().numpy().tolist(),
        "register_token": solv_ref.net.register_token[0, 0].detach().numpy().tolist(),
    }
    (MODELS_DIR / "solv3r_tokens.json").write_text(json.dumps(tokens_json))

    solv_exp = Solv3R.from_pretrained(str(CKPT_PATH), device="cpu").float().eval()
    with torch.no_grad():
        dummy_patch = torch.zeros(1, 1 + N_PATCHES, 768)
        pos_embed_fixed = solv_exp.net.encoder.interpolate_pos_encoding(dummy_patch, EXPORT_H, EXPORT_W)
        pos_1 = solv_exp.net.rope_positions(1, EXPORT_H, EXPORT_W, torch.device("cpu"))
        max_seq = max(64, max(PATCH_H, PATCH_W) + 4)
        cos_t, sin_t = solv_exp.net.rope._compute_frequency_components(32, max_seq, torch.device("cpu"), torch.float32)

    static_rope = StaticRoPE2D(cos_t, sin_t, pos_1)
    solv_exp.net.block.frame_attn.attn.rope = static_rope
    for blk in solv_exp.net.ray_head.blocks:
        blk.attn.rope = static_rope
    for blk in solv_exp.net.depth_head.blocks:
        blk.attn.rope = static_rope

    enc_mod = Solv3REncoderExport(solv_exp.net, pos_embed_fixed).eval()
    step_mod = Solv3RStepExport(solv_exp.net).eval()
    rewrite_depth_head_for_webgpu(solv_exp.net.depth_head)
    dec_mod = Solv3RDecoderExport(solv_exp.net).eval()
    probe_mod = DepthHeadProbeExport(dec_mod).eval()

    tmp_dir = PROJECT_DIR / "outputs" / "onnx_fp32_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    enc_fp32 = tmp_dir / "solv3r_encoder_fp32.onnx"
    enc_fp16 = MODELS_DIR / "solv3r_encoder_fp16.onnx"
    with torch.no_grad():
        torch.onnx.export(
            enc_mod,
            (imgs_t[:1],),
            str(enc_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["image"],
            output_names=["patch_feats"],
        )
    compress_weights_fp16_verified(enc_fp32, enc_fp16)
    print(f"[ONNX] Exported {enc_fp16.name} ({enc_fp16.stat().st_size / 1e6:.2f} MB)")

    step_fp32 = tmp_dir / "solv3r_step_fp32.onnx"
    step_fp16 = MODELS_DIR / "solv3r_step_fp16.onnx"
    dummy_z = torch.randn(4, N_TOKENS, 768)
    dummy_x0 = torch.randn(4, N_TOKENS, 768)
    with torch.no_grad():
        torch.onnx.export(
            step_mod,
            (dummy_z, dummy_x0),
            str(step_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["z", "x0"],
            output_names=["z_next"],
            dynamic_axes={
                "z": {0: "num_views"},
                "x0": {0: "num_views"},
                "z_next": {0: "num_views"},
            },
        )
    compress_weights_fp16_verified(step_fp32, step_fp16)
    print(f"[ONNX] Exported {step_fp16.name} ({step_fp16.stat().st_size / 1e6:.2f} MB)")

    dec_fp32 = tmp_dir / "solv3r_decoder_fp32.onnx"
    dec_fp16 = MODELS_DIR / "solv3r_decoder_fp16.onnx"
    probe_fp32_raw = tmp_dir / "depth_head_probe_fp32_raw.onnx"
    bisect_dir = MODELS_DIR / "_bisect_tmp"
    bisect_dir.mkdir(parents=True, exist_ok=True)
    probe_names = [
        "t0_tokens", "t1_up0_ct", "t2_up0_res",
        "t3_up1_ct", "t4_up1_res", "t5_up2_res",
        "t6_resize", "t7_depth",
    ]
    with torch.no_grad():
        torch.onnx.export(
            dec_mod,
            (dummy_z[:1],),
            str(dec_fp32),
            opset_version=18,
            dynamo=False,
            input_names=["z_view"],
            output_names=["depth", "depth_conf", "pose_enc"],
        )
        torch.onnx.export(
            probe_mod,
            (dummy_z[:1],),
            str(probe_fp32_raw),
            opset_version=18,
            dynamo=False,
            input_names=["z_view"],
            output_names=probe_names,
        )
    sanitize_fp32_onnx(dec_fp32, bisect_dir / "solv3r_decoder_fp32.onnx")
    sanitize_fp32_onnx(probe_fp32_raw, bisect_dir / "depth_head_probe_fp32.onnx")
    compress_weights_fp16_verified(dec_fp32, dec_fp16)
    dec_onnx = onnx.load(str(dec_fp16), load_external_data=False)
    dec_ops = {n.op_type for n in dec_onnx.graph.node}
    for banned_op in ("DepthToSpace", "GroupNormalization", "ReduceMean", "ConvTranspose", "Pow"):
        assert banned_op not in dec_ops, f"{banned_op} unexpectedly present in {dec_fp16.name}"
    print(f"[ONNX] Exported {dec_fp16.name} ({dec_fp16.stat().st_size / 1e6:.2f} MB) | ops clean: {sorted(dec_ops)}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    sess_enc = ort.InferenceSession(str(enc_fp16), sess_options=so, providers=["CPUExecutionProvider"])
    sess_step = ort.InferenceSession(str(step_fp16), sess_options=so, providers=["CPUExecutionProvider"])
    sess_dec = ort.InferenceSession(str(dec_fp16), sess_options=so, providers=["CPUExecutionProvider"])

    patch_feats = np.concatenate(
        [sess_enc.run(["patch_feats"], {"image": imgs_t[k : k + 1].numpy()})[0] for k in range(4)],
        axis=0,
    )
    cam_ref = np.asarray(tokens_json["camera_token_ref"], dtype=np.float32).reshape(1, 1, 768)
    cam_oth = np.asarray(tokens_json["camera_token_other"], dtype=np.float32).reshape(1, 1, 768)
    reg = np.asarray(tokens_json["register_token"], dtype=np.float32).reshape(1, 4, 768)
    cam_all = np.concatenate([cam_ref, np.repeat(cam_oth, 3, axis=0)], axis=0)
    reg_all = np.repeat(reg, 4, axis=0)
    x0_ort = np.concatenate([cam_all, reg_all, patch_feats], axis=1).astype(np.float32)

    z_ort = x0_ort.copy()
    z1_ort = None
    call_deltas = []
    for call_idx in range(NUM_SOLVER_CALLS):
        zn = sess_step.run(["z_next"], {"z": z_ort, "x0": x0_ort})[0]
        call_deltas.append(round(float(np.sqrt(np.mean((zn - z_ort) ** 2))), 5))
        if call_idx == 0:
            z1_ort = zn.copy()
        z_ort = zn

    depths_ort, confs_ort, poses_ort = [], [], []
    for k in range(4):
        d, c, pe = sess_dec.run(["depth", "depth_conf", "pose_enc"], {"z_view": z_ort[k : k + 1]})
        depths_ort.append(d[0])
        confs_ort.append(c[0])
        poses_ort.append(pe[0])
    depths_ort = np.stack(depths_ort, axis=0)
    confs_ort = np.stack(confs_ort, axis=0)
    poses_ort = np.stack(poses_ort, axis=0)

    c2w_ort, K_ort = cameras_from_pose_enc(torch.from_numpy(poses_ort), (EXPORT_H, EXPORT_W))
    unproj_ort_cv = unproject(depths_ort, c2w_ort.numpy(), K_ort.numpy())

    depth_cos = cosine_sim(depths_ort, ref_depth)
    unproj_cos = cosine_sim(unproj_ort_cv, ref_unproj_cv)
    pose_err = float(np.max(np.abs(poses_ort - ref_pose)))
    print(
        f"[PARITY PASS] Solv3R Weight-FP16 ONNX vs PyTorch FP32 | "
        f"depth_cos={depth_cos:.6f} | unproj_cos={unproj_cos:.6f} | pose_max_err={pose_err:.5f} | elapsed={time.time()-t0:.1f}s"
    )
    assert depth_cos > 0.99, f"Depth parity too low: {depth_cos}"
    assert unproj_cos > 0.99, f"Unprojected world points parity too low: {unproj_cos}"
    assert pose_err < 0.05, f"Pose error too high: {pose_err}"

    # Ephemeral exact-input fixtures for per-module & 7-stage depth_head WebGPU vs WASM bisection on Colab
    sess_probe = ort.InferenceSession(str(bisect_dir / "depth_head_probe_fp32.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    probe_outs = sess_probe.run(probe_names, {"z_view": z_ort[:1]})
    probe_shapes = []
    for p_name, p_arr in zip(probe_names, probe_outs):
        p_arr.astype("<f4").tofile(bisect_dir / f"probe_{p_name}.bin")
        probe_shapes.append(list(p_arr.shape))

    imgs_t.numpy().astype("<f4").tofile(bisect_dir / "img_all_f32.bin")
    patch_feats.astype("<f4").tofile(bisect_dir / "patch_feats_ref.bin")
    x0_ort.astype("<f4").tofile(bisect_dir / "x0_ref.bin")
    z1_ort.astype("<f4").tofile(bisect_dir / "z1_ref.bin")
    z_ort.astype("<f4").tofile(bisect_dir / "z16_ref.bin")
    depths_ort.astype("<f4").tofile(bisect_dir / "depth_ref.bin")
    confs_ort.astype("<f4").tofile(bisect_dir / "conf_ref.bin")
    poses_ort.astype("<f4").tofile(bisect_dir / "pose_ref.bin")
    (bisect_dir / "meta.json").write_text(json.dumps({
        "H": EXPORT_H,
        "W": EXPORT_W,
        "n_patches": N_PATCHES,
        "n_tokens": N_TOKENS,
        "embed_dim": 768,
        "num_views": 4,
        "num_solver_calls": NUM_SOLVER_CALLS,
        "depth_medians": [float(np.median(depths_ort[k])) for k in range(4)],
        "pose_enc": [[float(x) for x in poses_ort[k]] for k in range(4)],
        "call_deltas": call_deltas,
        "probe_names": probe_names,
        "probe_shapes": probe_shapes,
    }, indent=2))

    checksum_views = []
    for k in range(4):
        center_gl = np.median((unproj_ort_cv[k] * np.array([1.0, -1.0, -1.0], dtype=np.float32)).reshape(-1, 3), axis=0)
        checksum_views.append({
            "view": k,
            "pose_enc": [round(float(x), 6) for x in poses_ort[k]],
            "depth_median": round(float(np.median(depths_ort[k])), 6),
            "depth_mean": round(float(np.mean(depths_ort[k])), 6),
            "conf_median": round(float(np.median(confs_ort[k])), 6),
            "unproj_center_gl": [round(float(x), 6) for x in center_gl],
        })
    checksums = {
        "num_solver_calls": NUM_SOLVER_CALLS,
        "solver_call_deltas": call_deltas,
        "views": checksum_views,
    }
    (MODELS_DIR / "solv3r_ref_checksums.json").write_text(json.dumps(checksums, indent=2))

    shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "H": EXPORT_H,
        "W": EXPORT_W,
        "num_solver_calls": NUM_SOLVER_CALLS,
        "encoder_mb": round(enc_fp16.stat().st_size / 1e6, 2),
        "step_mb": round(step_fp16.stat().st_size / 1e6, 2),
        "decoder_mb": round(dec_fp16.stat().st_size / 1e6, 2),
        "depth_cos_sim": round(depth_cos, 6),
        "world_points_cos_sim": round(unproj_cos, 6),
        "pose_enc_max_abs_err": round(pose_err, 6),
    }
    (MODELS_DIR / "solv3r_export_report.json").write_text(json.dumps(summary, indent=2))
    print("[Solv3R Export] Complete:", summary)


if __name__ == "__main__":
    main()
