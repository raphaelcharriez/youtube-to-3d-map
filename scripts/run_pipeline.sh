#!/usr/bin/env bash
# End-to-end helper: YouTube segment -> Colab L4 (LingBot-Map 2.0 + gsplat) -> Local walkable GLB + minimap.
# Usage:
#   ./scripts/run_pipeline.sh <scene_name> <youtube_url> <start_time> <end_time>
# Example:
#   ./scripts/run_pipeline.sh kyoto "https://www.youtube.com/watch?v=XSaF_sDxLdo" 01:26 02:26

set -euo pipefail

SCENE="${1:?Usage: $0 <scene_name> <youtube_url> <start_MM:SS> <end_MM:SS>}"
URL="${2:?Missing YouTube URL}"
START="${3:?Missing start timestamp (e.g. 01:26)}"
END="${4:?Missing end timestamp (e.g. 02:26)}"

BASE="scenes/${SCENE}"
mkdir -p "${BASE}/input" "${BASE}/output" "${BASE}/mesh"

echo "==> [1/5] Downloading video & ambient audio (${START}-${END})..."
yt-dlp -f "bv*[height<=720][ext=mp4]/bv*[height<=720]" \
  --download-sections "*${START}-${END}" --force-keyframes-at-cuts \
  -o "${BASE}/input/walkthrough.mp4" "${URL}"

yt-dlp -f "ba[ext=m4a]/ba" \
  --download-sections "*${START}-${END}" -x --audio-format mp3 --audio-quality 4 \
  -o "${BASE}/input/ambient.%(ext)s" "${URL}"

echo "==> [2/5] Provisioning Colab L4 GPU session '${SCENE}'..."
colab new -s "${SCENE}" --gpu L4
trap 'echo "==> Stopping Colab session ${SCENE}..."; colab stop -s "${SCENE}" || true' EXIT

colab upload -s "${SCENE}" "${BASE}/input/walkthrough.mp4" /content/walkthrough.mp4
colab upload -s "${SCENE}" scripts/reconstruct_colab.py /content/reconstruct_colab.py

echo "==> [3/5] Installing LingBot-Map 2.0 + gsplat and running reconstruction on L4..."
echo '
import subprocess, sys, os
if not os.path.exists("/content/lingbot-map-v2"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Robbyant/lingbot-map-v2.git", "/content/lingbot-map-v2"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/lingbot-map-v2", "gsplat", "open3d"], check=True)
subprocess.run([sys.executable, "/content/reconstruct_colab.py"], check=True)
' | colab exec -s "${SCENE}" --timeout 1200

echo "==> [4/5] Downloading 3D Gaussian Splat, point cloud, and camera poses..."
colab download -s "${SCENE}" /content/output/scene.splat "${BASE}/output/scene.splat"
colab download -s "${SCENE}" /content/output/scene_f32.ply "${BASE}/output/scene.ply"
colab download -s "${SCENE}" /content/output/scene_web.ply "${BASE}/output/scene_web.ply"
colab download -s "${SCENE}" /content/output/camera_poses.json "${BASE}/output/camera_poses.json"

colab stop -s "${SCENE}"
trap - EXIT

echo "==> [5/5] Building walkable GLB collision mesh and 2D minimap locally..."
uv run --python 3.12 --with open3d --with trimesh --with scipy --with pillow \
  python scripts/ply_to_mesh.py \
  --input "${BASE}/output/scene.ply" \
  --poses "${BASE}/output/camera_poses.json" \
  --output "${BASE}/mesh/playable_map.glb" \
  --minimap-dir "${BASE}/output"

echo "Done! Add '${SCENE}' to SCENES in index.html and run: python3 -m http.server 8765"
