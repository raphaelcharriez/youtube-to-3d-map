# YouTube to 3D Playable Map

Turn any uncut 60-second YouTube walking tour into a **photorealistic, walkable 3D Gaussian Splat world** you can explore in first-person right in your browser (or drop into Godot 4).

Built with **LingBot-Map 2.0** (streaming camera pose & dense geometry inference), **gsplat** (3D Gaussian Splatting with per-camera pose refinement on a Google Colab L4 GPU), **Open3D** (Screened Poisson collision mesh), and **Three.js + Spark (`@sparkjsdev/spark`)**.

---

## Included Playable Maps

| Kyoto Morning Walk (`01:26–02:26`) | Yakushima Forest Trail (`45:27–46:27`) |
| :---: | :---: |
| ![Kyoto Morning Walk 3D Explorer](docs/screenshots/kyoto_explorer.png) | ![Yakushima Forest Trail 3D Explorer](docs/screenshots/forest_explorer.png) |
| **476k 3D Gaussians · 25.1 dB PSNR · 140k-tri collider** | **477k 3D Gaussians · 23.8 dB PSNR · 140k-tri collider** |

### Ground Truth (YouTube) vs. Reconstructed 3D Gaussian Splat

<details open>
<summary><strong>Kyoto Morning Walk — Side-by-Side Comparison</strong></summary>

![Kyoto Ground Truth vs 3D Gaussian Splat](docs/screenshots/kyoto_comparison.png)

</details>

<details>
<summary><strong>Yakushima Forest Trail — Side-by-Side Comparison</strong></summary>

![Forest Ground Truth vs 3D Gaussian Splat](docs/screenshots/forest_comparison.png)

</details>

---

## Features

- **Real-Time Photorealistic 3D Gaussian Splatting** rendered at 60 FPS in WebGL2 via Spark (`@sparkjsdev/spark`), with instant switching between **3D Splat**, **Points (with Eye-Dome Lighting depth shading)**, **Solid Mesh**, and **Hybrid** modes.
- **Walk Mode + Solid Ground Collisions:** Uses a corridor-carved Screened Poisson `.glb` mesh underneath the splat for gravity, jumping, subtle walking head-bob, and ground raycasting (toggle freely with Fly Mode).
- **Scene Switcher:** Switch between reconstructed worlds directly from the top-left HUD (`?scene=kyoto`, `?scene=forest`).
- **Live Click-to-Teleport 2D Minimap:** Top-down route overview with your live position & FOV cone—click anywhere on the map to teleport.
- **Spatial Ambient Audio & Auto-Walk Tour:** Loops the real ambient street/forest audio from the YouTube segment and includes a cinematic **Auto-Walk** tour mode along the reconstructed camera path.

---

## Quick Start: Explore Locally

Clone the repository and start any static HTTP server:

```bash
git clone https://github.com/raphaelcharriez/youtube-to-3d-map.git
cd youtube-to-3d-map
python3 -m http.server 8765 --bind 127.0.0.1
```

Open **http://127.0.0.1:8765/** in your browser!

### Explorer Controls

| Input | Action |
| :--- | :--- |
| **Drag Mouse** / **FPS Lock** | Look around (works both unlocked and pointer-locked) |
| `W` `A` `S` `D` / Arrow Keys | Move |
| `Space` / `Shift` | Jump / Sprint in Walk mode · Fly Up / Down in Fly mode |
| `G` | Toggle **Walk Mode** (gravity + mesh ground collisions) vs **Fly Mode** |
| `M` | Cycle view mode (**3D Splat → Points (EDL) → Mesh → Hybrid**) |
| `T` | Toggle **Auto-Walk** along the original camera trajectory |
| `P` | Toggle 3D trajectory path overlay |
| `B` | Toggle ambient YouTube audio |
| `R` | Reset to spawn point |
| **Click Minimap** | Teleport to any spot along the route |

---

## Architecture

```mermaid
flowchart LR
    YT["YouTube Walking Tour<br/>(60s uncut clip via yt-dlp)"] --> LB["Colab L4 GPU<br/>LingBot-Map 2.0<br/>Poses, Intrinsics & Depth"]
    LB --> GS["Colab L4 GPU<br/>gsplat 3DGS Training<br/>+ SE(3) Pose Refinement"]
    GS --> SPLAT["scene.splat<br/>(~15 MB, ~480k Gaussians)"]
    LB --> PLY["scene.ply<br/>(Camera-oriented Normals)"]
    PLY --> MESH["Local Machine<br/>Open3D Screened Poisson<br/>+ Corridor Carving"]
    MESH --> GLB["playable_map.glb<br/>(~3.6 MB, 140k tris)"]
    SPLAT --> WEB["index.html<br/>Three.js + SparkJS + EDL<br/>Walk/Fly · Audio · Minimap"]
    GLB --> WEB
    GLB --> GODOT["Godot 4<br/>Trimesh Static Body"]
```

### Open-Source Stack

| Stage | Tool / Model | License |
| :--- | :--- | :--- |
| Video & Audio Acquisition | `yt-dlp` + `ffmpeg` | Unlicense / GPL |
| Camera Poses & Dense Geometry | [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) (`robbyant/lingbot-map-v2-base-streaming`) | CC BY-NC 4.0 |
| 3D Gaussian Splatting | [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.5.3) | Apache-2.0 |
| Surface Meshing & Minimap | [Open3D](https://github.com/isl-org/Open3D) + [Trimesh](https://github.com/mikedh/trimesh) | MIT |
| Browser 3D Engine & Splat Renderer | [Three.js](https://threejs.org/) + [Spark (`@sparkjsdev/spark`)](https://sparkjs.dev/) | MIT |
| Remote GPU Orchestration | [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) | Apache-2.0 |

---

## Reconstruct Your Own YouTube Video

### Prerequisites (macOS)

```bash
brew install yt-dlp ffmpeg uv libusb
uv tool install google-colab-cli
```

### One-Command Pipeline

Pick a **60-second continuous uncut segment** (no jump cuts or title montages; verify with `ffmpeg -i clip.mp4 -vf "select='gt(scene,0.25)',showinfo" -f null -`), then run:

```bash
./scripts/run_pipeline.sh my_scene "https://www.youtube.com/watch?v=VIDEO_ID" 01:26 02:26
```

This script automatically:
1. Downloads the 60s <=720p video and ambient `.mp3` audio via `yt-dlp`.
2. Provisions a **Google Colab L4 GPU** (`~0.4–0.6` compute units total per 60s scene).
3. Runs `scripts/reconstruct_colab.py` (LingBot-Map 2.0 streaming inference + 14,000-step `gsplat` 3DGS with per-camera pose refinement).
4. Downloads `scene.splat`, `scene.ply`, `scene_web.ply`, and `camera_poses.json`, then **immediately terminates the Colab VM**.
5. Runs `scripts/ply_to_mesh.py` locally to build the corridor-carved walkable `playable_map.glb` and top-down `minimap.png`.

Finally, register `my_scene` in the `SCENES` object inside `index.html` and reload!

> **Tip:** If your clip has a brief intro text fade or foreground obstruction (like an umbrella), pass `--skip-frames 12:55` to `scripts/reconstruct_colab.py` so those frames are excluded from point unprojection and 3DGS training.

### Using the Mesh in Godot 4

1. Drag `scenes/kyoto/mesh/playable_map.glb` (or `scenes/forest/mesh/playable_map.glb`) into your Godot 4 project.
2. Select the imported mesh → **Mesh** menu → **Create Trimesh Static Body** for instant floor and wall collisions.
3. Drop in a first-person `CharacterBody3D` + `Camera3D` and press Play.

---

## Project Structure

```text
.
├── index.html                      # Self-contained Three.js + SparkJS 3D explorer
├── scripts/
│   ├── reconstruct_colab.py        # Colab L4 pipeline: LingBot-Map 2.0 -> gsplat 3DGS
│   ├── ply_to_mesh.py              # Local Open3D Screened Poisson -> walkable GLB + minimap
│   └── run_pipeline.sh             # End-to-end CLI orchestrator
├── docs/
│   └── screenshots/                # Live explorer captures & GT-vs-3DGS comparisons
└── scenes/
    ├── kyoto/                      # Kyoto Morning Walk (splat, web cloud, GLB, minimap, audio)
    └── forest/                     # Yakushima Forest Trail (splat, web cloud, GLB, minimap, audio)
```

---

## License

Code in this repository (`index.html`, `scripts/`) is released under the [MIT License](LICENSE).
Upstream model weights and libraries retain their respective licenses—notably **LingBot-Map 2.0** weights (`robbyant/lingbot-map-v2-base-streaming`) are licensed under **CC BY-NC 4.0** (non-commercial research/personal use).
