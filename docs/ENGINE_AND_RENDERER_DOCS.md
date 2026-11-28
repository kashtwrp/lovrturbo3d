# LÖVR Custom Engine Documentation — Box3D, Tile-PBR + TurboGI Renderer, Tiny C17 ECS & C Scripting

## 1. Engine Architecture Overview

This engine is a self-contained, zero-GPU-dependency C17 3D game engine and native Windows dark-mode editor built on four core pillars:

| Subsystem | Source Files | Role |
| :--- | :--- | :--- |
| **Tiny C17 ECS** | `src/core/lovr_ecs.h` | Single-header sparse-set + 64-bit bitmask ECS with generational entity IDs (`O(1)` add/remove/get/has) |
| **Box3D Physics** | `src/modules/physics/physics.c`, `deps/box3d/` | Rigid-body simulation (AVX2 8-wide SIMD solver, shapes, joints, raycasts, spatial queries) |
| **Tile-Based PBR + TurboGI Renderer** | `src/core/turbogi.h`, `src/core/turbogi.c`, `src/core/gpu_turbogi.c` | 32×32 tile-binned OpenMP PBR rasterizer + decoupled 1/4-res TurboGI SSGI/GTAO + XenonBloom + ACES tonemapping |
| **Hot-Reloadable C Scripting** | `src/core/engine_api.h`, `src/core/cscript.h`, `src/core/cscript.c` | Runtime C17 `.dll`/`.so` script compiler & dynamic loader + built-in fallback scripts |
| **Editor & Play Mode Runtime** | `editor/editor_core.h`, `editor/editor_core.c`, `editor/main_win32.c` | Native Windows 10/11 dark-mode Win32 editor with Edit Mode default, 3D gizmos, Play Mode, Undo/Redo, and `.lscn` v3 scenes |

---

## 2. Rewritten Renderer Architecture (`turbogi.h` / `turbogi.c`)

The renderer separates **native-resolution geometry & direct PBR shading** from **low-resolution indirect global illumination**, giving crisp 720p/1080p edges while keeping CPU frame times low.

### 2.1 Frame Pipeline Stages
1. **Clear & Procedural Skybox (`tgi_clear`)**:
   - Parallel OpenMP pass clears the native-resolution `depth_tex` and paints a vertical atmospheric sky gradient (`sky_zenith` -> `sky_horizon`), or a solid color when `enable_skybox` is false.
   - Only clears `gbuf_normal` and `gbuf_albedo` when `enable_gi` is enabled, saving memory bandwidth in Edit Mode.
2. **Retained Triangle Submission (`tgi_rasterize_triangles`, `tgi_draw_box_pbr`, `tgi_draw_sphere_pbr`)**:
   - Transforms vertices into view & clip space, performs near-plane rejection (`w <= 0.08`) and backface culling, computes screen-space bounding boxes and incremental edge-function slopes (`dx0, dy0, dx1, dy1`), and appends compact `tgi_tri_cmd` structs to a retained queue (zero per-frame heap churn).
3. **32×32 Screen-Space Tile-Binned Rasterizer (`tgi_flush_tiles`)**:
   - Partitions the native viewport into `32×32` pixel tiles (`TURBOGI_TILE_SIZE = 32`) and dispatches tiles dynamically across all CPU cores with OpenMP (`#pragma omp parallel for schedule(dynamic, 4)`).
   - Because each thread owns exclusive 32×32 pixel tiles, depth tests and framebuffer writes are **100% lock-free with zero false sharing**, and working sets fit cleanly in L1 cache.
4. **Cook-Torrance GGX PBR Direct Shading (`shade_pbr_direct`)**:
   - Evaluates directional sun lights (`tgi_add_directional_light`) and up to 8 view-space point lights (`tgi_add_light`) with:
     - **GGX Normal Distribution Function (`D`)** parameterized by `roughness` (`[0.06..1.0]`).
     - **Schlick Fresnel (`F`)** with metallic workflow (`F0 = lerp(0.04, albedo, metallic)`).
     - **Smith Visibility Approximation** + hemisphere sky/ground ambient fill.
   - Outputs **ACES Filmic** tonemapped color in Edit Lit mode, or **ReinJ** reversible HDR encoding when TurboGI is active.
5. **Decoupled Low-Resolution TurboGI Indirect Lighting (`pass_turbo_gi`)**:
   - Runs **only** when `enable_gi` is true (`TurboGI` or `GI Debug` mode).
   - Computes indirect SSGI + GTAO at `1/gi_div` resolution (default `1/4` res — e.g., `240×160` on a `960×640` viewport):
     - `NormalTex` downsample -> `DepDivTex / NorDivTex / LumDivTex` 1/8-res multi-bounce feedback pyramid -> 4-ray × 8-step interleaved-gradient-noise (`IGN`) ray march -> temporal accumulation (`CurTex` / `PreGITex`) -> 3×3 depth-aware bilateral denoise -> bilinear composite onto the crisp native-resolution `backbuffer`.
6. **Half-Res SIMD XenonBloom + ZenSharpen**:
   - `pass_xenon_bloom` runs a 5-level 13-tap `DUSample` downsample/upsample pyramid at **half resolution** using SSE/AVX2 4-channel vector intrinsics.
   - `pass_zen_sharpen` applies a direct-indexed 4-tap dehaloed Laplacian sharpen pass.
7. **3D Editor Overlays (`tgi_draw_line_3d`, `tgi_draw_box_wireframe`)**:
   - Rendered only in **Edit Mode** (automatically hidden in Play Mode): depth-tested 3D world grid, optional Box3D collider wireframes, blue selection bounding box, and thick RGB X/Y/Z transform gizmos.

### 2.2 Renderer Configuration (`tgi_config`)
| Field | Default | Description |
| :--- | :--- | :--- |
| `gi_div` | `4` | Indirect lighting downscale divisor (`2..8`). Geometry stays native resolution. |
| `gi_rays` / `gi_steps` | `4` / `8` | Ray count and march steps per low-res GI pixel. |
| `gi_intensity` / `ao_intensity` | `1.4` / `0.85` | Indirect bounce strength and GTAO occlusion weight. |
| `exposure` | `1.15` | PBR linear exposure multiplier before ACES/ReinJ tonemapping. |
| `enable_gi` | `false` | Disabled in Edit Mode by default for high FPS; toggle with `F5` or **TurboGI** button. |
| `enable_skybox` | `true` | Enables procedural zenith-to-horizon sky gradient. |

---

## 3. Native C17 Scripting System (`engine_api.h` & `cscript.c`)

Gameplay logic is written in standard C17 and compiled at runtime into a native shared library (`.dll` on Windows, `.so` on Linux) for full native speed and instant hot-reloading.

### 3.1 Lifecycle Hooks
Include `"engine_api.h"` and export any combination of the four lifecycle functions with `LOVR_SCRIPT_EXPORT`:

```c
#include "engine_api.h"

LOVR_SCRIPT_EXPORT void on_start(EngineAPI* api, uint32_t self) {
  api->log_info(api, "Entity started!");
}

LOVR_SCRIPT_EXPORT void on_fixed_update(EngineAPI* api, uint32_t self, float fixed_dt) {
  // Runs at fixed 60 Hz right before Box3D physics step
}

LOVR_SCRIPT_EXPORT void on_update(EngineAPI* api, uint32_t self, float dt) {
  // Runs every Play Mode frame after Box3D pose sync
}

LOVR_SCRIPT_EXPORT void on_stop(EngineAPI* api, uint32_t self) {
  // Called when exiting Play Mode
}
```

### 3.2 `EngineAPI` Reference
- **Time**: `get_time(api)`, `get_dt(api)`
- **Input**: `is_key_down(api, key)`, `was_key_pressed(api, key)`, `get_mouse_delta(api, &dx, &dy)` (`EKEY_W/A/S/D/Q/E/R/F/SPACE/SHIFT/CTRL/UP/DOWN/LEFT/RIGHT/1/2/3`)
- **Transform**: `get_position`, `set_position`, `get_rotation_euler`, `set_rotation_euler`
- **Box3D Physics**: `apply_force`, `apply_impulse`, `set_velocity`, `get_velocity`, `raycast`
- **ECS & Scene**: `find_entity`, `spawn_box`, `spawn_sphere`, `destroy_entity`, `set_color` (entities spawned during Play Mode are flagged `runtimeSpawned` and automatically cleaned up on Stop)
- **Play Camera**: `set_camera_follow(api, target, yaw, pitch, distance)`
- **Logging**: `log_info(api, msg)`

### 3.3 Hot-Reload Workflow
1. Place `.c` scripts in `scripts/` (e.g., `scripts/player_controller.c`).
2. Select an entity in the Editor, type `player_controller` (or `scripts/player_controller.c`) in the **C Script** Inspector field, and click **Apply Inspector**.
3. Edit your `.c` file in any editor and press **`F6`** (or click **Reload C**) to recompile and hot-reload the versioned `.dll`/`.so` without restarting the engine.
4. Built-in fallback scripts (`player_controller`, `spinner_platform`, `bobbing_light`) are compiled directly into the engine so Play Mode works even on machines without `gcc` in `PATH`.

---

## 4. Play Mode vs. Edit Mode & Editor Controls

- **Edit Mode (Default on Launch)**:
  - Physics and C scripts are paused; dirty-frame gating keeps idle CPU near **0%**.
  - `LMB`: Click-drag RGB 3D Gizmo arrows (Move/Rotate/Scale) or click any object to select via Box3D raycast.
  - `RMB + Drag`: Orbit camera (`WASD + Q/E` while holding `RMB` = Free-Fly camera).
  - `MMB` or `Shift + RMB`: Pan camera | `Scroll Wheel`: Zoom | `F`: Frame selected entity.
  - `W / E / R`: Switch Gizmo to Move / Rotate / Scale | `G`: Toggle 0.25m Grid Snap.
  - `Ctrl+Z` / `Ctrl+Y`: 32-level Undo / Redo | `Ctrl+D`: Duplicate | `Del`: Delete.
  - `F5`: Toggle TurboGI indirect lighting | `F6`: Compile & Hot-Reload C scripts.
- **Play Mode (`Play` button or `Space` in Edit Mode)**:
  - Snapshots all entity poses, invokes `on_start()`, hides editor grid & gizmos, forwards `WASD`, `Space` (jump), and `E` (shoot) to C scripts, and switches to the script-driven follow camera.
  - Press **`Esc`** or click **Stop** to call `on_stop()`, destroy runtime-spawned objects, and restore the exact Edit Mode scene.

---

## 5. Building for Windows

### GitHub Actions (Automated Single-Job Windows Build)
Push the repository with `.github/workflows/build-windows.yml` — it installs MSYS2 `mingw-w64-x86_64-gcc`, `mingw-w64-x86_64-libgomp`, and `mingw-w64-x86_64-make`, compiles `lovr_editor.exe` with `-O3 -mavx2 -mfma -fopenmp`, and uploads `lovr_editor.exe` with its runtime DLLs.

### Local Windows Build (MSYS2 MinGW64)
```bash
pacman -S --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-libgomp mingw-w64-x86_64-make
mingw32-make -f Makefile.win -j$(nproc)
```
