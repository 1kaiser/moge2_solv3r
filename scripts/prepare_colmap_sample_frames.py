#!/usr/bin/env python3
"""Prepare 4 overlapping 4:3 center-cropped sample frames + exact COLMAP ground-truth poses/SfM cloud."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_DIR / "web" / "sample_frames"
BENCH_ZIP = Path(os.environ.get("COLMAP_BENCH_ZIP", str(PROJECT_DIR / "benchmarks" / "durga_16views_fullres_benchmark.zip")))
SELECTED_RANKS = [8, 11, 12, 13]
OUT_W, OUT_H = 640, 480
NUM_SFM_SAMPLE = 8000


def main():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BENCH_ZIP, "r") as zf:
        gt = json.loads(zf.read("colmap_gt_16views.json"))
        views_all = gt["views_16"]

        # Load COLMAP sparse SfM cloud (GLB / glTF coordinates)
        sc = trimesh.load(io.BytesIO(zf.read("01_durga_colmap_fullres_sparse_sfm.glb")), file_type="glb")
        geom = list(sc.geometry.values())[0] if isinstance(sc, trimesh.Scene) else sc
        verts = np.asarray(geom.vertices, dtype=np.float64)
        cols = np.asarray(geom.colors, dtype=np.uint8)[:, :3] if getattr(geom, "colors", None) is not None else np.full((len(verts), 3), 180, dtype=np.uint8)

        # Verify GLB scene transform vs node transform if any
        if isinstance(sc, trimesh.Scene) and sc.graph.nodes_geometry:
            for node_name in sc.graph.nodes_geometry:
                mat, geom_name = sc.graph[node_name]
                if geom_name in sc.geometry:
                    g_verts = (verts @ mat[:3, :3].T) + mat[:3, 3]
                    verts = g_verts
                    break

        rng = np.random.default_rng(42)
        if len(verts) > NUM_SFM_SAMPLE:
            sel = np.sort(rng.choice(len(verts), NUM_SFM_SAMPLE, replace=False))
            verts_sub = verts[sel]
            cols_sub = cols[sel]
        else:
            verts_sub = verts
            cols_sub = cols

        views_out = []
        cam_centers_gl = []
        for slot, rank in enumerate(SELECTED_RANKS):
            v = views_all[rank]
            assert v["rank"] == rank
            im_full = Image.open(io.BytesIO(zf.read(v["rel_path"]))).convert("RGB")
            w_full, h_full = im_full.size
            crop_w = int(round(h_full * (OUT_W / OUT_H)))
            x0 = (w_full - crop_w) // 2
            im_crop = im_full.crop((x0, 0, x0 + crop_w, h_full))
            im_640 = im_crop.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)

            out_img = SAMPLE_DIR / f"frame_{slot:02d}.jpg"
            im_640.save(out_img, quality=95)

            scale = OUT_W / float(crop_w)
            fx_640 = float(v["fx"]) * scale
            fy_640 = float(v["fy"]) * scale
            cx_640 = (float(v["cx"]) - x0) * scale
            cy_640 = float(v["cy"]) * scale
            fov_x_deg = math.degrees(2.0 * math.atan(OUT_W / (2.0 * fx_640)))
            fov_y_deg = math.degrees(2.0 * math.atan(OUT_H / (2.0 * fy_640)))

            c2w_gl = np.asarray(v["c2w_gltf"], dtype=np.float64)
            cam_centers_gl.append(c2w_gl[:3, 3])
            views_out.append({
                "slot": slot,
                "rank": rank,
                "global_frame_index": v["global_frame_index"],
                "rel_path": v["rel_path"],
                "width": OUT_W,
                "height": OUT_H,
                "fx_640": round(fx_640, 3),
                "fy_640": round(fy_640, 3),
                "cx_640": round(cx_640, 3),
                "cy_640": round(cy_640, 3),
                "fov_x_deg": round(fov_x_deg, 3),
                "fov_y_deg": round(fov_y_deg, 3),
                "c2w_opencv": v["c2w_opencv"],
                "c2w_gltf": v["c2w_gltf"],
            })

        cams_arr = np.stack(cam_centers_gl, axis=0)
        span_u = float(np.max(np.linalg.norm(cams_arr[:, None] - cams_arr[None, :], axis=-1)))

        print(f"COLMAP cam centers (glTF):\n{np.round(cams_arr, 3)}")
        print(f"COLMAP sparse verts median (glTF): {np.round(np.median(verts_sub, axis=0), 3).tolist()}")

        payload = {
            "dataset": gt["dataset"],
            "selected_ranks": SELECTED_RANKS,
            "colmap_span_units": round(span_u, 4),
            "colmap_sfm_total_points": int(len(verts)),
            "views": views_out,
            "sparse_sfm_points": {
                "count": int(len(verts_sub)),
                "xyz": [round(float(x), 3) for x in verts_sub.reshape(-1)],
                "rgb": [int(c) for c in cols_sub.reshape(-1)],
            },
        }
        gt_path = SAMPLE_DIR / "colmap_gt_4views.json"
        gt_path.write_text(json.dumps(payload))
        print(
            f"[Prepared COLMAP Sample] 4 frames saved to {SAMPLE_DIR} | span={span_u:.4f}u | "
            f"fov=({views_out[0]['fov_x_deg']:.2f}°, {views_out[0]['fov_y_deg']:.2f}°) | "
            f"{gt_path.name}={gt_path.stat().st_size / 1e3:.1f} KB"
        )


if __name__ == "__main__":
    main()
