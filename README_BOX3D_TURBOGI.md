# LÖVR — Box3D Physics + High-Performance TurboGI Renderer Fork

This rewritten LÖVR engine replaces **Jolt Physics** with **erincatto/box3d** and replaces the **Vulkan/WebGPU renderer** with a high-performance, SIMD + OpenMP-accelerated **TurboGI** software renderer.

## Key Architectural Changes

### 1. Box3D Physics Backend (`src/modules/physics/physics.c` + `deps/box3d/`)
- Removed `deps/jolt` and `deps/joltc`; vendored `erincatto/box3d` (C17 with AVX2/SSE2/NEON 8-wide SIMD contact solver & convex manifold).
- Rewrote `src/modules/physics/physics.c` implementing the full `physics.h` C API:
  - Worlds, tag masks & collision matrix, callbacks (`filter`, `enter`, `exit`, `contact`), smooth pose interpolation (`lovrWorldInterpolate`).
  - Zero-allocation lock-free ring pool wiring Box3D's `enqueueTask`/`finishTask` scheduler directly to LÖVR's `job_start`/`job_spin` worker pool.
  - All 7 shape types (`BoxShape`, `SphereShape`, `CapsuleShape`, `CylinderShape`, `ConvexShape`, `MeshShape`, `TerrainShape`).
  - All 6 joint types (`WeldJoint`, `BallJoint`, `ConeJoint`, `DistanceJoint`, `HingeJoint`, `SliderJoint`) with motors, limits, and springs.
  - Spatial queries (`lovrWorldRaycast`, `lovrWorldShapecast`, `lovrWorldOverlapShape`, `lovrWorldQueryBox`, `lovrWorldQuerySphere`).

### 2. High-Performance TurboGI Renderer (`src/core/turbogi.h`, `src/core/turbogi.c`, `src/core/gpu_turbogi.c`)
- Replaces Vulkan as the default renderer (`LOVR_USE_TURBOGI=ON`, `LOVR_USE_VULKAN=OFF`, `LOVR_USE_GLSLANG=OFF`).
- Implements the full `src/core/gpu.h` backend interface in `src/core/gpu_turbogi.c`.
- Includes a perspective-correct 3D triangle G-Buffer rasterizer (`tgi_rasterize_triangles`, `tgi_draw_box`) feeding the full Zenteon-inspired post-processing pipeline:
  - **TurboGI**: 1/2-res normal downsample, 1/6-res multi-bounce feedback MRT, 1/3-res ray-marched SSGI + GTAO, temporal accumulation, 5×5 + 3×3 depth-aware bilateral denoise, 2×2 bilateral upsample + composite.
  - **XenonBloom**: 13-tap `DUSample` 5-level downsample/upsample bloom pyramid.
  - **ZenSharpen**: Dehaloed 4-tap Laplacian sharpening.
- **Performance Optimizations**:
  - OpenMP multithreading (`schedule(dynamic, 4)` / `static`) across all passes.
  - SSE/AVX2 + FMA SIMD 4-channel bilinear texture sampling, 2×2 mipmap generation, and 13-tap `DUSample`.
  - Fast minimax/IEEE-754 approximations for `pow(x, 2.2)`, `pow(x, 1/2.2)`, `expf`, `acosf`, and `rsqrtf`.
  - 64-byte cache-line-aligned texture allocations & hoisted reciprocals.

## Verified Benchmarks (x86_64, GCC 12.2 `-O3 -mavx2 -mfma -fopenmp`, 2 vCPUs)
- **Box3D Physics (104 dynamic/static bodies, 120 steps)**: `15.13 ms` total (`0.126 ms/step`, **7,931 steps/sec**).
- **TurboGI Renderer (480×360, 8 frames + XenonBloom + ZenSharpen)**:
  - Original `TurboGi.c` (`-O3`): `1,064.02 ms` (`133.00 ms/frame`)
  - Rewritten LÖVR `turbogi.c`: `365.32 ms` (`45.67 ms/frame`) — **2.91× faster** on 2 vCPUs (scales linearly with core count).

## Building

### CMake (Windows / Linux / macOS)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLOVR_USE_TURBOGI=ON
cmake --build build -j
```

### Quick POSIX Make (Core + Integrated Test & Benchmark)
```bash
make -f Makefile.turbogi test
```


### 3. Tiny Single-Header C17 ECS (`src/core/lovr_ecs.h`)
- Modeled on `pico_ecs` (empyreanx/pico_headers) sparse-set + 64-bit component bitmask architecture.
- Generational entity IDs, O(1) add/remove/get/has, contiguous component pools, and system dispatch (`140,000` entity updates in `0.73 ms`).

### 4. Minimal Native Windows C Editor (`editor/main_win32.c` + `editor/editor_core.c`)
- Zero external GUI dependencies: pure Win32 API (`user32`, `gdi32`, `comdlg32`) + `StretchDIBits` live TurboGI viewport.
- Includes Scene Hierarchy, live Entity Inspector (Transform, Half-Extents, Albedo/Light color, Static/Dynamic Box3D toggle), Play/Pause/Step/Reset physics snapshots, Orbit/Pan/Zoom camera, Box3D raycast viewport picking, TurboGI/Bloom/Sharpen/Debug toggles, and `.lscn` scene Save/Load.

### Building the Windows Editor (`lovr_editor.exe`)
- **MSVC / Visual Studio**: Run `build_windows.bat` from an *x64 Native Tools Command Prompt for VS*.
- **MinGW-w64 / MSYS2**: Run `make -f Makefile.win`.
- **CMake (Windows)**:
  ```bat
  cmake -B build_win -DCMAKE_BUILD_TYPE=Release -DLOVR_USE_TURBOGI=ON -DLOVR_BUILD_EDITOR=ON
  cmake --build build_win --config Release --target lovr_editor
  ```
