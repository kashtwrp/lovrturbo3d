// turbogi.h — Rewritten Tile-Based PBR + Decoupled TurboGI Software/SIMD Renderer
// Architecture:
//   1. 32x32 Screen-Space Tile Binning + Lock-Free OpenMP Parallel Tile Rasterization
//   2. Full PBR Direct Shading (GGX Specular + Metallic/Roughness + Fresnel + Directional & Point Lights + Skybox)
//   3. Decoupled Low-Resolution Indirect Lighting (1/4-res TurboGI SSGI + GTAO + Temporal + Bilateral Denoise)
//   4. Half-Res SIMD 13-Tap XenonBloom + ACES Filmic Tonemapping + ZenSharpen
//   5. 3D Depth-Tested Editor Overlays (Grid, Selection Wireframe, Transform Gizmo)

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TURBOGI_MAX_MIPS   8
#define TURBOGI_MAX_LIGHTS 8
#define TURBOGI_TILE_SIZE  32

typedef union {
  struct { float x, y; };
  struct { float r, g; };
  float v[2];
} tgi_float2;

typedef union {
  struct { float x, y, z; };
  struct { float r, g, b; };
  struct { tgi_float2 xy; float _z; };
  float v[3];
} tgi_float3;

typedef union {
  struct { float x, y, z, w; };
  struct { float r, g, b, a; };
  struct { tgi_float3 xyz; float _w0; };
  struct { tgi_float3 rgb; float _w1; };
  struct { tgi_float2 xy; tgi_float2 zw; };
  float v[4];
} tgi_float4;

typedef enum {
  TGI_WRAP_CLAMP = 0,
  TGI_WRAP_BORDER = 1
} tgi_wrap_mode;

typedef struct {
  int width;
  int height;
  int mip_count;
  tgi_wrap_mode wrap;
  int mip_w[TURBOGI_MAX_MIPS];
  int mip_h[TURBOGI_MAX_MIPS];
  tgi_float4* mips[TURBOGI_MAX_MIPS];
} tgi_texture;

typedef struct {
  tgi_float3 albedo;
  tgi_float3 emissive;
  float metallic;   // [0..1]
  float roughness;  // [0.05..1]
} tgi_material;

typedef struct {
  float gi_intensity;       // default 1.4
  float ao_intensity;       // default 0.85
  float ray_length;         // default 1.0
  float fadeout;            // default 0.85
  float bloom_intensity;    // default 0.30
  float sharpen_intensity;  // default 0.45
  float sharpen_dehalo;     // default 0.80
  float exposure;           // default 1.05
  float fov_deg;            // default 70.0
  float far_plane;          // default 50.0
  int   gi_rays;            // default 4
  int   gi_steps;           // default 8
  int   gi_div;             // default 4 (1/4-res indirect lighting on native-res geometry)
  bool  enable_gi;
  bool  enable_bloom;
  bool  enable_sharpen;
  bool  enable_skybox;
  bool  debug_gi_view;
  bool  wireframe_mode;
} tgi_config;

typedef struct {
  tgi_float3 position;      // view-space position (for point light) or direction (if directional)
  tgi_float3 color;         // linear HDR intensity
  float radius;
  bool  directional;
} tgi_light;

typedef struct {
  tgi_float3 pos;
  tgi_float3 normal;
  tgi_float3 albedo;
  tgi_float3 emissive;
  float      metallic;
  float      roughness;
} tgi_vertex;

// Internal tile-binned triangle command list (zero per-frame heap churn)
typedef struct tgi_tri_cmd tgi_tri_cmd;

typedef struct {
  int width;
  int height;
  tgi_float2 res;
  tgi_float2 inv_res;
  tgi_float2 iaspect;
  float fl;
  float far_plane;
  int frame_count;
  tgi_config cfg;

  // Scene lighting & sky
  tgi_light  lights[TURBOGI_MAX_LIGHTS];
  int        light_count;
  tgi_float3 ambient_color;
  tgi_float3 sky_zenith;
  tgi_float3 sky_horizon;

  // Native-resolution G-Buffer
  tgi_texture backbuffer;
  tgi_texture depth_tex;
  tgi_texture gbuf_normal;
  tgi_texture gbuf_albedo;
  tgi_texture motion_tex;

  // Decoupled low-resolution TurboGI lighting targets
  tgi_texture NormalTex;
  tgi_texture DepDivTex, NorDivTex, LumDivTex;
  tgi_texture GITex, CurTex, PreGITex, PreDepTex;
  tgi_texture DenTex0, DenTex1;

  // Half-resolution XenonBloom pyramid
  tgi_texture BloomLight;
  tgi_texture BloomDown[5];
  tgi_texture BloomUp[5];

  // ZenSharpen luminance + final output
  tgi_texture SharpLum;
  tgi_texture post_buf;
  tgi_texture debug_gi;

  // Retained triangle list for single-pass 32x32 tile-binned rasterization
  tgi_tri_cmd* tri_queue;
  uint32_t     tri_count;
  uint32_t     tri_capacity;
  uint32_t     last_drawn_tris;
} tgi_renderer;

// Lifecycle
tgi_config tgi_default_config(void);
tgi_material tgi_default_material(tgi_float3 albedo);
bool tgi_init(tgi_renderer* r, int width, int height, const tgi_config* cfg);
void tgi_destroy(tgi_renderer* r);
bool tgi_resize(tgi_renderer* r, int width, int height);

// Frame & Lighting Control
void tgi_clear(tgi_renderer* r, float cr, float cg, float cb, float ca);
void tgi_set_camera(tgi_renderer* r, float fov_deg, float far_plane);
void tgi_clear_lights(tgi_renderer* r);
void tgi_add_light(tgi_renderer* r, tgi_float3 pos, tgi_float3 color, float radius);
void tgi_add_directional_light(tgi_renderer* r, tgi_float3 view_dir, tgi_float3 color);

// Geometry Submission -> Queued for 32x32 Tile-Binned Parallel Rasterization
void tgi_rasterize_triangles(
  tgi_renderer* r,
  const tgi_vertex* vertices,
  const uint32_t* indices,
  uint32_t index_count,
  const float mv[16],
  const float proj[16],
  bool cull_backface
);

void tgi_draw_box_pbr(
  tgi_renderer* r,
  const float model[16],
  const float view[16],
  const float proj[16],
  tgi_float3 half_extents,
  tgi_material mat
);

void tgi_draw_sphere_pbr(
  tgi_renderer* r,
  const float model[16],
  const float view[16],
  const float proj[16],
  float radius,
  tgi_material mat
);

// Convenience wrappers (backward compatible)
void tgi_draw_box(
  tgi_renderer* r,
  const float model[16],
  const float view[16],
  const float proj[16],
  tgi_float3 half_extents,
  tgi_float3 albedo,
  tgi_float3 emissive
);

void tgi_draw_sphere(
  tgi_renderer* r,
  const float model[16],
  const float view[16],
  const float proj[16],
  float radius,
  tgi_float3 albedo,
  tgi_float3 emissive
);

// Flush 32x32 tile-binned rasterizer + execute post-processing pipeline
void tgi_flush_tiles(tgi_renderer* r);
void tgi_execute_post_pipeline(tgi_renderer* r);

// 3D Editor Overlay Primitives
void tgi_draw_line_3d(
  tgi_renderer* r,
  tgi_float3 a,
  tgi_float3 b,
  const float view[16],
  const float proj[16],
  tgi_float3 color,
  bool depth_test,
  bool thick
);

void tgi_draw_box_wireframe(
  tgi_renderer* r,
  const float model[16],
  const float view[16],
  const float proj[16],
  tgi_float3 half_extents,
  tgi_float3 color,
  bool depth_test
);

// Analytical Cornell Box (for benchmarking & parity)
void tgi_render_cornell_box(tgi_renderer* r);

// Fast OpenMP Output Export
void tgi_copy_to_rgba8(const tgi_renderer* r, uint8_t* dst_rgba8, bool debug_gi);
void tgi_copy_to_bgra8(const tgi_renderer* r, uint8_t* dst_bgra8, bool debug_gi);
bool tgi_save_ppm(const char* path, const tgi_texture* t);
