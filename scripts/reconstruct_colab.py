#!/usr/bin/env python3
"""Colab L4 GPU pipeline: LingBot-Map 2.0 geometry/poses -> gsplat 3D Gaussian Splatting.

Runs inside a CUDA GPU environment (e.g., Google Colab L4 via `colab exec`):
  1. Extracts frames from `/content/walkthrough.mp4` at `--fps` (default 5 fps).
  2. Streams frames through LingBot-Map 2.0 (`robbyant/lingbot-map-v2-base-streaming`)
     to infer camera poses, intrinsics, depth, and confidence maps.
  3. Normalizes coordinates to a right-handed Y-up world aligned to walking scale and
     exports `scene_f32.ply` (normals+RGB), `scene_web.ply`, and `camera_poses.json`.
  4. Trains 3D Gaussian Splatting (`gsplat`) initialized from LingBot-Map's point cloud
     and poses with per-camera SE(3) pose refinement, exporting `scene.splat` and a
     side-by-side validation preview (`gsplat_preview.png`).
"""

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="/content/walkthrough.mp4")
    parser.add_argument("--lingbot-dir", default="/content/lingbot-map-v2")
    parser.add_argument("--frames-dir", default="/content/frames")
    parser.add_argument("--out-dir", default="/content/output")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--traj-length", type=float, default=60.0, help="Target metric trajectory length (m)")
    parser.add_argument("--train-width", type=int, default=640)
    parser.add_argument("--train-height", type=int, default=360)
    parser.add_argument("--steps", type=int, default=14000, help="3DGS optimization iterations")
    parser.add_argument("--max-splats", type=int, default=580000)
    parser.add_argument(
        "--skip-frames",
        default="",
        help="Optional comma-separated start:end frame ranges to exclude (e.g. '12:55' for intro text)",
    )
    parser.add_argument("--bg-rgb", default="0.58,0.61,0.62", help="Background RGB (0..1) during 3DGS training")
    return parser.parse_args()


def parse_skip_set(spec: str, total: int) -> set[int]:
    skip: set[int] = set()
    if not spec.strip():
        return skip
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":", 1)
            skip.update(range(max(0, int(a)), min(total, int(b))))
        else:
            skip.add(int(part))
    return skip


def write_binary_ply_f32(path: Path, pts, cols, norms=None):
    pts = np.asarray(pts, dtype=np.float32)
    cols = np.clip(np.asarray(cols, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    n = len(pts)
    if norms is not None:
        norms = np.asarray(norms, dtype=np.float32)
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        arr = np.empty(n, dtype=dtype)
        arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        arr["nx"], arr["ny"], arr["nz"] = norms[:, 0], norms[:, 1], norms[:, 2]
        arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    else:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        arr = np.empty(n, dtype=dtype)
        arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        arr.tofile(f)
    print(f"Wrote {path}: {n:,} pts ({path.stat().st_size / 1e6:.2f} MB)", flush=True)


def apply_se3_delta(viewmat: torch.Tensor, delta6: torch.Tensor) -> torch.Tensor:
    w, t = delta6[:3], delta6[3:]
    theta = torch.norm(w)
    K = torch.zeros((3, 3), device=w.device, dtype=w.dtype)
    K[0, 1], K[0, 2] = -w[2], w[1]
    K[1, 0], K[1, 2] = w[2], -w[0]
    K[2, 0], K[2, 1] = -w[1], w[0]
    I = torch.eye(3, device=w.device, dtype=w.dtype)
    if theta > 1e-6:
        R = I + (torch.sin(theta) / theta) * K + ((1.0 - torch.cos(theta)) / (theta * theta)) * (K @ K)
    else:
        R = I + K
    T = torch.eye(4, device=w.device, dtype=w.dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T @ viewmat


def make_ssim_fn(device: torch.device):
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5
    g1d = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g1d /= g1d.sum()
    win = (g1d[:, None] @ g1d[None, :])[None, None, :, :].repeat(3, 1, 1, 1)

    def ssim_loss(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        mu1 = F.conv2d(img1, win, padding=5, groups=3)
        mu2 = F.conv2d(img2, win, padding=5, groups=3)
        s1 = F.conv2d(img1 * img1, win, padding=5, groups=3) - mu1 * mu1
        s2 = F.conv2d(img2 * img2, win, padding=5, groups=3) - mu2 * mu2
        s12 = F.conv2d(img1 * img2, win, padding=5, groups=3) - mu1 * mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return 1.0 - (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))).mean()

    return ssim_loss


def main():
    args = parse_args()
    sys.path.insert(0, args.lingbot_dir)

    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from lingbot_map2.models import load_model
    from lingbot_map2.utils.checkpoint import CheckpointConfig, checkpoint_paths
    from lingbot_map2.utils.load_fn import image_paths, uniform_keyframe_ids

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract frames from video
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    print(f"Extracting frames from {args.video} at {args.fps} fps...", flush=True)
    subprocess.run([
        "ffmpeg", "-y", "-i", args.video,
        "-vf", f"fps={args.fps}", "-q:v", "2", str(frames_dir / "%06d.jpg"),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    paths = image_paths(str(frames_dir), None)
    print(f"Found {len(paths)} frames", flush=True)

    # 2. Stream frames through LingBot-Map 2.0
    checkpoint, config = checkpoint_paths(None, None)
    spec = CheckpointConfig.read(config)
    keyframes = uniform_keyframe_ids(len(paths), prefix=spec.scale_frames, interval=1)
    persistent = set(keyframes)

    torch.manual_seed(42)
    model = load_model(
        checkpoint, config=config, device="cuda:0",
        depth=True, width=None, height=None, compile=False, max_frames=None,
    )
    print(f"LingBot-Map 2.0 loaded in {time.time() - t0:.1f}s", flush=True)

    all_poses, all_intrinsics, all_depths, all_confs = [], [], [], []
    t_inf = time.time()
    with model.create_stream() as stream:
        written = 0
        for raw_id, path in enumerate(paths):
            pred = stream.online(path, persistent=raw_id in persistent)
            if pred is None:
                continue
            count = len(pred["poses_c2w"])
            all_poses.append(np.asarray(pred["poses_c2w"], dtype=np.float64))
            all_intrinsics.append(np.asarray(pred["intrinsics"], dtype=np.float64))
            d = np.asarray(pred["depth"], dtype=np.float32)
            all_depths.append(d[..., 0] if d.ndim == 4 and d.shape[-1] == 1 else d)
            c = np.asarray(pred["depth_conf"], dtype=np.float32)
            all_confs.append(c[..., 0] if c.ndim == 4 and c.shape[-1] == 1 else c)
            written += count
            if written % 100 == 0 or written == len(paths):
                print(f"LingBot-Map: {written}/{len(paths)} frames ({time.time() - t_inf:.1f}s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    poses = np.concatenate(all_poses, axis=0)
    intrinsics = np.concatenate(all_intrinsics, axis=0)
    depths = np.concatenate(all_depths, axis=0)
    confs = np.concatenate(all_confs, axis=0)
    N, H_d, W_d = depths.shape

    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (N, 4, 4)).copy()
    c2w[:, :3, :4] = poses[:, :3, :4]

    # 3. Scale & align to right-handed Y-up world coordinates
    cam_centers = c2w[:, :3, 3]
    traj_len = float(np.sum(np.linalg.norm(np.diff(cam_centers, axis=0), axis=1)))
    med_depth = float(np.median(depths[np.isfinite(depths) & (depths > 0)]))
    scale = args.traj_length / max(traj_len, 1e-4)

    mean_up = (-c2w[:, :3, 1]).mean(axis=0)
    mean_up /= np.linalg.norm(mean_up) + 1e-8
    target_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(mean_up, target_up)
    s, c_val = np.linalg.norm(v), float(np.dot(mean_up, target_up))
    if s < 1e-6:
        R_align = np.eye(3) if c_val > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
        R_align = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_val) / (s * s))

    origin_raw = cam_centers[0].copy()

    def transform_points(pts):
        return ((pts - origin_raw) * scale) @ R_align.T + np.array([0.0, 1.6, 0.0])

    c2w_world = np.broadcast_to(np.eye(4, dtype=np.float64), (N, 4, 4)).copy()
    for i in range(N):
        c2w_world[i, :3, :3] = R_align @ c2w[i, :3, :3]
        c2w_world[i, :3, 3] = transform_points(c2w[i, :3, 3][None, :])[0]

    w2c_world = np.linalg.inv(c2w_world)
    cam_positions = c2w_world[:, :3, 3]
    cam_forwards = c2w_world[:, :3, 2]
    cam_forwards /= np.linalg.norm(cam_forwards, axis=1, keepdims=True) + 1e-8

    # 4. Unproject point cloud & export PLYs + camera_poses.json
    skip_set = parse_skip_set(args.skip_frames, N)
    clean_frame_ids = [i for i in range(N) if i not in skip_set]
    print(f"Using {len(clean_frame_ids)}/{N} clean frames", flush=True)

    yy, xx = np.mgrid[0:H_d, 0:W_d]
    pix_h = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3).astype(np.float64)
    d_min, d_max = 0.08 * med_depth, 4.5 * med_depth

    pts_list, cols_list = [], []
    for i in clean_frame_ids:
        d, cf = depths[i], confs[i]
        mask = np.isfinite(d) & (d > d_min) & (d < d_max)
        valid_cf = cf[mask]
        if valid_cf.size > 100:
            mask &= cf >= np.percentile(valid_cf, 35)
        mask[:4, :] = mask[-4:, :] = mask[:, :4] = mask[:, -4:] = False
        if not np.any(mask):
            continue
        rgb = cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)
        rgb_d = cv2.resize(rgb, (W_d, H_d), interpolation=cv2.INTER_AREA)
        rays = pix_h[mask.reshape(-1)] @ np.linalg.inv(intrinsics[i]).T
        wpts = transform_points((rays * d[mask][:, None]) @ c2w[i, :3, :3].T + c2w[i, :3, 3])
        pts_list.append(wpts.astype(np.float32))
        cols_list.append(rgb_d[mask].astype(np.float32) / 255.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.concatenate(pts_list, axis=0).astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.concatenate(cols_list, axis=0).astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=0.07)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.22, max_nn=30))
    pts_np = np.asarray(pcd.points)
    norms_np = np.asarray(pcd.normals)
    _, nearest_cam_idx = cKDTree(cam_positions).query(pts_np, k=1)
    norms_np[np.sum(norms_np * (cam_positions[nearest_cam_idx] - pts_np), axis=1) < 0] *= -1.0
    pcd.normals = o3d.utility.Vector3dVector(norms_np)

    write_binary_ply_f32(out_dir / "scene_f32.ply", pcd.points, pcd.colors, pcd.normals)
    pcd_web = pcd.voxel_down_sample(voxel_size=0.10)
    write_binary_ply_f32(out_dir / "scene_web.ply", pcd_web.points, pcd_web.colors, norms=None)

    (out_dir / "camera_poses.json").write_text(json.dumps({
        "num_frames": int(N),
        "scale_factor": float(scale),
        "raw_traj_length": float(traj_len),
        "target_traj_length": float(args.traj_length),
        "coordinate_system": "Y_UP_RIGHT_HANDED",
        "positions": np.round(cam_positions, 4).tolist(),
        "forwards": np.round(cam_forwards, 4).tolist(),
        "bounds_min": np.round(pts_np.min(axis=0), 4).tolist(),
        "bounds_max": np.round(pts_np.max(axis=0), 4).tolist(),
    }, indent=2))

    # 5. Train 3D Gaussian Splatting (gsplat) with SE(3) pose refinement
    sx_k, sy_k = args.train_width / float(W_d), args.train_height / float(H_d)
    train_imgs, train_viewmats, train_Ks = [], [], []
    for i in clean_frame_ids:
        rgb = cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (args.train_width, args.train_height), interpolation=cv2.INTER_AREA)
        train_imgs.append(rgb.astype(np.float32) / 255.0)
        train_viewmats.append(w2c_world[i].astype(np.float32))
        K = intrinsics[i].copy().astype(np.float32)
        K[0, :] *= sx_k
        K[1, :] *= sy_k
        train_Ks.append(K)

    device = torch.device("cuda:0")
    train_imgs_t = torch.from_numpy(np.stack(train_imgs, axis=0)).to(device)
    train_viewmats_t = torch.from_numpy(np.stack(train_viewmats, axis=0)).to(device)
    train_Ks_t = torch.from_numpy(np.stack(train_Ks, axis=0)).to(device)
    M = len(train_imgs)

    pcd_init = pcd.voxel_down_sample(voxel_size=0.16)
    init_pts = np.asarray(pcd_init.points, dtype=np.float32)
    init_cols = np.asarray(pcd_init.colors, dtype=np.float32)
    if len(init_pts) > 240000:
        idx = np.random.default_rng(42).choice(len(init_pts), 240000, replace=False)
        init_pts, init_cols = init_pts[idx], init_cols[idx]

    knn_dists, _ = cKDTree(init_pts).query(init_pts, k=4)
    avg_dist = np.clip(knn_dists[:, 1:].mean(axis=1), 0.02, 0.28).astype(np.float32)

    C0 = 0.28209479177387814
    params = nn.ParameterDict({
        "means": nn.Parameter(torch.from_numpy(init_pts).to(device)),
        "scales": nn.Parameter(torch.log(torch.from_numpy(avg_dist)[:, None].repeat(1, 3)).to(device)),
        "quats": nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(len(init_pts), 1)),
        "opacities": nn.Parameter(torch.logit(torch.full((len(init_pts),), 0.35, device=device))),
        "sh0": nn.Parameter(torch.from_numpy(((init_cols - 0.5) / C0)[:, None, :]).to(device)),
    })

    scene_scale = max(15.0, args.traj_length * 0.45)
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.4e-4 * scene_scale, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
    }
    pose_deltas = nn.Parameter(torch.zeros((M, 6), device=device))
    pose_opt = torch.optim.Adam([pose_deltas], lr=2.5e-4)
    ssim_loss = make_ssim_fn(device)

    strategy = DefaultStrategy(
        prune_opa=0.015,
        grow_grad2d=0.00015,
        grow_scale3d=0.009,
        prune_scale3d=0.05,
        refine_start_iter=500,
        refine_stop_iter=int(args.steps * 0.75),
        reset_every=3500,
        refine_every=150,
        verbose=False,
    )
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    bg_vals = [float(x) for x in args.bg_rgb.split(",")]
    bg_color = torch.tensor(bg_vals, device=device, dtype=torch.float32)
    t_train = time.time()
    rng = np.random.default_rng(123)

    for step in range(1, args.steps + 1):
        cam_idx = int(rng.integers(0, M))
        gt = train_imgs_t[cam_idx]
        vm = apply_se3_delta(train_viewmats_t[cam_idx], pose_deltas[cam_idx])[None, :, :]
        K = train_Ks_t[cam_idx][None, :, :]

        act_scales = torch.exp(params["scales"].clamp(-7.5, -0.7))
        act_quats = F.normalize(params["quats"], dim=-1)
        act_opacities = torch.sigmoid(params["opacities"])

        renders, _, info = rasterization(
            means=params["means"], quats=act_quats, scales=act_scales,
            opacities=act_opacities, colors=params["sh0"],
            viewmats=vm, Ks=K, width=args.train_width, height=args.train_height,
            sh_degree=0, backgrounds=bg_color[None, :], packed=False,
        )
        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        pred_img = renders[0].clamp(0.0, 1.0)
        l1 = F.l1_loss(pred_img, gt)
        ssim_val = ssim_loss(pred_img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        scale_reg = 0.01 * F.relu(act_scales.max(dim=-1).values - 0.20).mean()
        loss = 0.8 * l1 + 0.2 * ssim_val + scale_reg

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step <= int(args.steps * 0.72):
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)

        optimizers["means"].param_groups[0]["lr"] = (1.4e-4 * scene_scale) * (0.04 ** (step / args.steps))
        if len(params["means"]) < args.max_splats:
            strategy.step_post_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        if step % 2000 == 0 or step == 1:
            with torch.no_grad():
                psnr = -10.0 * math.log10(max(F.mse_loss(pred_img, gt).item(), 1e-8))
            print(
                f"Step {step:5d}/{args.steps} | loss={loss.item():.4f} | PSNR={psnr:.2f} dB | "
                f"splats={len(params['means']):,} | {time.time() - t_train:.1f}s",
                flush=True,
            )

    # 6. Save validation preview & compact standard 32-byte .splat
    with torch.no_grad():
        act_scales = torch.exp(params["scales"].clamp(-7.5, -0.7))
        act_quats = F.normalize(params["quats"], dim=-1)
        act_opacities = torch.sigmoid(params["opacities"])
        rows = []
        for idx_v in [min(25, M - 1), M // 2, max(0, M - 25)]:
            vm = apply_se3_delta(train_viewmats_t[idx_v], pose_deltas[idx_v])[None, :, :]
            K = train_Ks_t[idx_v][None, :, :]
            r, _, _ = rasterization(
                means=params["means"], quats=act_quats, scales=act_scales,
                opacities=act_opacities, colors=params["sh0"],
                viewmats=vm, Ks=K, width=args.train_width, height=args.train_height,
                sh_degree=0, backgrounds=bg_color[None, :], packed=False,
            )
            gt_np = (train_imgs_t[idx_v].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            pr_np = (r[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            rows.append(np.hstack([gt_np, pr_np]))
        Image.fromarray(np.vstack(rows)).save(out_dir / "gsplat_preview.png")

        m_np = params["means"].detach().cpu().numpy().astype(np.float32)
        s_np = torch.exp(params["scales"].clamp(-7.5, -0.7)).detach().cpu().numpy().astype(np.float32)
        q_np = F.normalize(params["quats"], dim=-1).detach().cpu().numpy().astype(np.float32)
        o_np = torch.sigmoid(params["opacities"]).detach().cpu().numpy().astype(np.float32)
        c_np = (params["sh0"][:, 0, :].detach().cpu().numpy() * C0 + 0.5).clip(0.0, 1.0).astype(np.float32)

        keep = (
            np.all(np.isfinite(m_np), axis=1)
            & np.all(np.isfinite(s_np), axis=1)
            & np.all(np.isfinite(q_np), axis=1)
            & (o_np > 0.03)
            & (s_np.max(axis=1) < 0.52)
        )
        m_np, s_np, q_np, o_np, c_np = m_np[keep], s_np[keep], q_np[keep], o_np[keep], c_np[keep]
        order = np.argsort(-(s_np[:, 0] * s_np[:, 1] * s_np[:, 2] * o_np))
        m_np, s_np, q_np, o_np, c_np = m_np[order], s_np[order], q_np[order], o_np[order], c_np[order]

        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("sx", "<f4"), ("sy", "<f4"), ("sz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
            ("rw", "u1"), ("rx", "u1"), ("ry", "u1"), ("rz", "u1"),
        ])
        buf = np.empty(len(m_np), dtype=dtype)
        buf["x"], buf["y"], buf["z"] = m_np[:, 0], m_np[:, 1], m_np[:, 2]
        buf["sx"], buf["sy"], buf["sz"] = s_np[:, 0], s_np[:, 1], s_np[:, 2]
        buf["r"] = np.clip(np.round(c_np[:, 0] * 255.0), 0, 255).astype(np.uint8)
        buf["g"] = np.clip(np.round(c_np[:, 1] * 255.0), 0, 255).astype(np.uint8)
        buf["b"] = np.clip(np.round(c_np[:, 2] * 255.0), 0, 255).astype(np.uint8)
        buf["a"] = np.clip(np.round(o_np * 255.0), 0, 255).astype(np.uint8)
        q_u8 = np.clip(np.round(q_np * 128.0 + 128.0), 0, 255).astype(np.uint8)
        buf["rw"], buf["rx"], buf["ry"], buf["rz"] = q_u8[:, 0], q_u8[:, 1], q_u8[:, 2], q_u8[:, 3]

        splat_path = out_dir / "scene.splat"
        buf.tofile(str(splat_path))
        print(f"Exported {splat_path}: {len(m_np):,} splats ({splat_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        print(f"TOTAL PIPELINE TIME: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
