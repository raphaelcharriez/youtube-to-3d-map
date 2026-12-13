#!/usr/bin/env python3
"""Convert a LingBot-Map 2.0 point cloud to a corridor-carved walkable GLB mesh + 2D minimap."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image, ImageFilter
from scipy.spatial import cKDTree


def generate_minimap(pts: np.ndarray, cols: np.ndarray, cam_pos: np.ndarray, out_dir: Path):
    all_xz = np.vstack([pts[:, [0, 2]], cam_pos[:, [0, 2]]]) if cam_pos is not None else pts[:, [0, 2]]
    mn = np.percentile(all_xz, 0.5, axis=0) - 2.5
    mx = np.percentile(all_xz, 99.5, axis=0) + 2.5
    center = 0.5 * (mn + mx)
    half = 0.5 * float(np.max(mx - mn))
    x_min, x_max = float(center[0] - half), float(center[0] + half)
    z_min, z_max = float(center[1] - half), float(center[1] + half)

    size = 384
    u = ((pts[:, 0] - x_min) / (x_max - x_min) * (size - 1)).astype(int)
    v = ((pts[:, 2] - z_min) / (z_max - z_min) * (size - 1)).astype(int)
    valid = (u >= 0) & (u < size) & (v >= 0) & (v < size)

    u, v, y, c = u[valid], v[valid], pts[valid, 1], cols[valid]
    order = np.argsort(y)
    img = np.full((size, size, 3), [22, 26, 30], dtype=np.uint8)
    rgb = np.clip(c[order] * 1.35 * 255.0, 0, 255).astype(np.uint8)
    img[v[order], u[order]] = rgb
    Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=0.6)).save(out_dir / "minimap.png")
    (out_dir / "minimap_meta.json").write_text(
        json.dumps({"x_min": x_min, "x_max": x_max, "z_min": z_min, "z_max": z_max, "size": size}, indent=2)
    )
    print(f"Saved {out_dir / 'minimap.png'} & minimap_meta.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/scene.ply")
    parser.add_argument("--poses", default="output/camera_poses.json")
    parser.add_argument("--output", default="mesh/playable_map.glb")
    parser.add_argument("--minimap-dir", default=None)
    parser.add_argument("--poisson-depth", type=int, default=9)
    parser.add_argument("--target-tris", type=int, default=140000)
    parser.add_argument("--density-quantile", type=float, default=0.14)
    parser.add_argument("--strip-blue", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cam_pos = None
    if Path(args.poses).exists():
        cam_pos = np.asarray(json.load(open(args.poses))["positions"], dtype=np.float64)

    print(f"Loading point cloud: {in_path}")
    pcd = o3d.io.read_point_cloud(str(in_path))
    print(f"Loaded {len(pcd.points):,} points (has_colors={pcd.has_colors()}, has_normals={pcd.has_normals()})")

    if args.strip_blue and pcd.has_colors():
        cols = np.asarray(pcd.colors)
        is_blue = (cols[:, 2] > cols[:, 0] + 0.06) & (cols[:, 2] > cols[:, 1] + 0.03) & (cols[:, 2] > 0.15)
        if np.any(is_blue):
            print(f"Removing {int(np.sum(is_blue)):,} blue artifact points")
            pcd = pcd.select_by_index(np.where(~is_blue)[0])

    if args.minimap_dir:
        generate_minimap(np.asarray(pcd.points), np.asarray(pcd.colors), cam_pos, Path(args.minimap_dir))

    # Voxel smoothing + outlier cleanup
    pcd = pcd.voxel_down_sample(voxel_size=0.09)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # Sanitize finite points and non-zero unit normals AFTER voxel averaging
    pts = np.asarray(pcd.points)
    valid = np.all(np.isfinite(pts), axis=1)
    if pcd.has_normals():
        norms = np.asarray(pcd.normals)
        n_len = np.linalg.norm(norms, axis=1)
        valid &= np.all(np.isfinite(norms), axis=1) & (n_len > 0.05)
    if not np.all(valid):
        print(f"Removing {int(np.sum(~valid)):,} points with bad/cancelled normals")
        pcd = pcd.select_by_index(np.where(valid)[0])

    print(f"After cleanup: {len(pcd.points):,} points")

    norms = np.asarray(pcd.normals)
    pcd.normals = o3d.utility.Vector3dVector(norms / np.linalg.norm(norms, axis=1, keepdims=True))

    print(f"Running Screened Poisson reconstruction (depth={args.poisson_depth})...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=args.poisson_depth, width=0, scale=1.15, linear_fit=False, n_threads=1
    )
    densities = np.asarray(densities)
    print(f"Raw Poisson mesh: {len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris")

    dens_thr = np.quantile(densities, args.density_quantile)
    mesh.remove_vertices_by_mask(densities < dens_thr)
    mesh.remove_unreferenced_vertices()

    pcd_pts = np.asarray(pcd.points)
    pcd_cols = np.asarray(pcd.colors)
    tree = cKDTree(pcd_pts)
    mesh_verts = np.asarray(mesh.vertices)
    dists, _ = tree.query(mesh_verts, k=1, workers=-1)
    mesh.remove_vertices_by_mask(dists > 0.35)
    mesh.remove_unreferenced_vertices()

    # Carve clear walking corridor around hiker eye height (preserve ground below!)
    if cam_pos is not None:
        cam_tree = cKDTree(cam_pos)
        mesh_verts = np.asarray(mesh.vertices)
        cdists, cidx = cam_tree.query(mesh_verts, k=1, workers=-1)
        in_corridor = (cdists < 0.70) & (mesh_verts[:, 1] > cam_pos[cidx, 1] - 0.85)
        n_carved = int(np.sum(in_corridor))
        if n_carved > 0:
            mesh.remove_vertices_by_mask(in_corridor)
            mesh.remove_unreferenced_vertices()
            print(f"Carved {n_carved:,} blocking corridor verts along path")

    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        small_tris = cluster_n_tris[tri_clusters] < 150
        if np.sum(~small_tris) > 0.5 * len(tri_clusters):
            mesh.remove_triangles_by_mask(small_tris)
            mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > args.target_tris:
        print(f"Decimating to {args.target_tris:,} triangles...")
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=args.target_tris)
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()

    mesh_verts = np.asarray(mesh.vertices)
    _, idx3 = tree.query(mesh_verts, k=3, workers=-1)
    vert_cols = np.clip(pcd_cols[idx3].mean(axis=1) * 255.0, 0, 255).astype(np.uint8)
    vert_rgba = np.concatenate([vert_cols, np.full((len(vert_cols), 1), 255, dtype=np.uint8)], axis=1)

    mesh.compute_vertex_normals()

    t_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.triangles, dtype=np.int64),
        vertex_normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
        vertex_colors=vert_rgba,
        process=False,
    )
    t_mesh.visual = trimesh.visual.ColorVisuals(mesh=t_mesh, vertex_colors=vert_rgba)
    out_path.write_bytes(trimesh.Scene(t_mesh).export(file_type="glb"))
    print(
        f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"{len(t_mesh.vertices):,} verts, {len(t_mesh.faces):,} tris in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
