// turbogi.c — Rewritten Tile-Based PBR + Decoupled TurboGI Software/SIMD Renderer
// Key upgrades over strip rasterization:
//   - Retained triangle command queue flushed in ONE parallel pass over 32x32 screen tiles
//     (zero per-draw OpenMP barrier overhead, L1-cache-resident tile writes, zero lock contention)
//   - Cook-Torrance GGX PBR specular + Schlick Fresnel + Metallic/Roughness + Hemisphere ambient
//   - Atmospheric skybox gradient + ACES Filmic tonemapping
//   - Decoupled 1/4-res TurboGI SSGI/GTAO + Half-res SIMD 13-tap XenonBloom + ZenSharpen

#include "core/turbogi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE__) || defined(_M_X64) || defined(_M_AMD64)
#include <immintrin.h>
#define TGI_HAVE_SIMD 1
#else
#define TGI_HAVE_SIMD 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define IGNSCROLL  5.588238f
#define HDR_RED_GI 1.05f
#define TGI_PI     3.14159265358979323846f
#define TGI_TAU    6.28318530717958647692f

struct tgi_tri_cmd {
  float sx[3], sy[3], inv_w[3], vz[3];
  float view_p[3][3];
  tgi_float3 view_n[3];
  tgi_float3 albedo, emissive;
  float metallic, roughness;
  float inv_area;
  float dx0, dy0, dx1, dy1;
  int minX, maxX, minY, maxY;
};

// ============================================================================
// 1. Aligned Allocation & Fast Math
// ============================================================================

static void* tgi_aligned_calloc(size_t count, size_t size) {
  size_t total = count * size;
  size_t aligned = (total + 63u) & ~63u;
  if (aligned == 0) aligned = 64;
#if defined(_WIN32)
  void* p = _aligned_malloc(aligned, 64);
  if (p) memset(p, 0, aligned);
  return p;
#else
  void* p = aligned_alloc(64, aligned);
  if (p) memset(p, 0, aligned);
  return p;
#endif
}

static void tgi_aligned_free(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

static inline tgi_float2 f2(float x, float y) { return (tgi_float2) { .x = x, .y = y }; }
static inline tgi_float3 f3(float x, float y, float z) { return (tgi_float3) { .x = x, .y = y, .z = z }; }
static inline tgi_float4 f4(float x, float y, float z, float w) { return (tgi_float4) { .x = x, .y = y, .z = z, .w = w }; }

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline int   clampi(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float satf(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static inline float fracf_fast(float x) { return x - floorf(x); }
static inline float sign_hlsl(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }
static inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

static inline float fast_rsqrtf(float x) {
#if TGI_HAVE_SIMD
  __m128 vx = _mm_set_ss(x);
  __m128 y = _mm_rsqrt_ss(vx);
  __m128 half_x = _mm_mul_ss(_mm_set_ss(0.5f), vx);
  __m128 corr = _mm_sub_ss(_mm_set_ss(1.5f), _mm_mul_ss(half_x, _mm_mul_ss(y, y)));
  return _mm_cvtss_f32(_mm_mul_ss(y, corr));
#else
  return 1.0f / sqrtf(x);
#endif
}

static inline float fast_expf(float x) {
  if (x < -80.0f) return 0.0f;
  if (x >  80.0f) return expf(80.0f);
  const float inv_ln2 = 1.44269504089f, ln2 = 0.69314718056f;
  float kf = floorf(x * inv_ln2 + 0.5f);
  int k = (int) kf;
  float r = x - kf * ln2;
  float er = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
  union { uint32_t u; float f; } p2;
  p2.u = (uint32_t) (k + 127) << 23;
  return er * p2.f;
}

static inline float fast_pow22(float x) {
  if (x <= 0.0f) return 0.0f;
  float s2 = sqrtf(x), s4 = sqrtf(s2), s8 = sqrtf(s4);
  return x * x * s8 * (0.4f + 0.6f * s8);
}

static inline float fast_pow_inv22(float x) {
  if (x <= 1e-12f) return 0.0f;
  float s2 = sqrtf(x), s4 = sqrtf(s2), s8 = sqrtf(s4);
  return s2 / (0.6363636f + 0.3636364f * s8);
}

static inline float fast_acosf(float x) {
  float negate = (float) (x < 0.0f);
  x = fabsf(x);
  if (x > 1.0f) x = 1.0f;
  float ret = (((-0.0187293f * x + 0.0742610f) * x - 0.2121144f) * x + 1.5707288f) * sqrtf(1.0f - x);
  ret = ret - 2.0f * negate * ret;
  return negate * TGI_PI + ret;
}

static inline float dot_f3(tgi_float3 a, tgi_float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len_f3(tgi_float3 a) { return sqrtf(dot_f3(a, a)); }
static inline tgi_float3 f3_add(tgi_float3 a, tgi_float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline tgi_float3 f3_sub(tgi_float3 a, tgi_float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline tgi_float3 f3_mul(tgi_float3 a, tgi_float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline tgi_float3 f3_scale(tgi_float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
static inline tgi_float3 f3_lerp(tgi_float3 a, tgi_float3 b, float t) {
  return f3(lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t));
}
static inline tgi_float3 f3_norm(tgi_float3 a) {
  float d = dot_f3(a, a);
  return d > 1e-12f ? f3_scale(a, fast_rsqrtf(d)) : f3(0.0f, 0.0f, 0.0f);
}
static inline tgi_float3 f3_cross(tgi_float3 a, tgi_float3 b) {
  return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline tgi_float4 f4_add(tgi_float4 a, tgi_float4 b) { return f4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
static inline tgi_float4 f4_scale(tgi_float4 a, float s) { return f4(a.x * s, a.y * s, a.z * s, a.w * s); }
static inline tgi_float4 f4_lerp(tgi_float4 a, tgi_float4 b, float t) {
#if TGI_HAVE_SIMD
  __m128 va = _mm_loadu_ps(a.v), vb = _mm_loadu_ps(b.v), vt = _mm_set1_ps(t);
  tgi_float4 out;
  _mm_storeu_ps(out.v, _mm_add_ps(va, _mm_mul_ps(_mm_sub_ps(vb, va), vt)));
  return out;
#else
  return f4(lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t), lerpf(a.w, b.w, t));
#endif
}

// ============================================================================
// 2. SIMD-Accelerated Textures & Samplers
// ============================================================================

static inline int div_rnd_up(int a, int b) { return (a + b - 1) / b; }

static tgi_texture tex_create(int w, int h, int mip_count, tgi_wrap_mode wrap) {
  tgi_texture t = {0};
  t.width = w > 1 ? w : 1;
  t.height = h > 1 ? h : 1;
  t.mip_count = clampi(mip_count, 1, TURBOGI_MAX_MIPS);
  t.wrap = wrap;
  int mw = t.width, mh = t.height;
  for (int m = 0; m < t.mip_count; m++) {
    t.mip_w[m] = mw; t.mip_h[m] = mh;
    t.mips[m] = (tgi_float4*) tgi_aligned_calloc((size_t) mw * (size_t) mh, sizeof(tgi_float4));
    mw = mw > 1 ? mw / 2 : 1;
    mh = mh > 1 ? mh / 2 : 1;
  }
  return t;
}

static void tex_free(tgi_texture* t) {
  for (int m = 0; m < t->mip_count; m++) { tgi_aligned_free(t->mips[m]); t->mips[m] = NULL; }
}

static void tex_generate_mips(tgi_texture* t) {
  for (int m = 1; m < t->mip_count; m++) {
    int pw = t->mip_w[m - 1], ph = t->mip_h[m - 1], cw = t->mip_w[m], ch = t->mip_h[m];
    const tgi_float4* src = t->mips[m - 1];
    tgi_float4* dst = t->mips[m];
#if TGI_HAVE_SIMD
    const __m128 q = _mm_set1_ps(0.25f);
#endif
    for (int y = 0; y < ch; y++) {
      int y0 = clampi(y * 2, 0, ph - 1), y1 = clampi(y * 2 + 1, 0, ph - 1);
      const tgi_float4 *row0 = src + y0 * pw, *row1 = src + y1 * pw;
      tgi_float4* drow = dst + y * cw;
      for (int x = 0; x < cw; x++) {
        int x0 = clampi(x * 2, 0, pw - 1), x1 = clampi(x * 2 + 1, 0, pw - 1);
#if TGI_HAVE_SIMD
        __m128 s0 = _mm_add_ps(_mm_loadu_ps(row0[x0].v), _mm_loadu_ps(row0[x1].v));
        __m128 s1 = _mm_add_ps(_mm_loadu_ps(row1[x0].v), _mm_loadu_ps(row1[x1].v));
        _mm_storeu_ps(drow[x].v, _mm_mul_ps(_mm_add_ps(s0, s1), q));
#else
        drow[x] = f4_scale(f4_add(f4_add(row0[x0], row0[x1]), f4_add(row1[x0], row1[x1])), 0.25f);
#endif
      }
    }
  }
}

static inline tgi_float4 tex_sample_mip(const tgi_texture* t, float u, float v, int mip) {
  if (t->wrap == TGI_WRAP_BORDER && (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)) return f4(0,0,0,0);
  int mw = t->mip_w[mip], mh = t->mip_h[mip];
  float fx = satf(u) * (float) mw - 0.5f, fy = satf(v) * (float) mh - 0.5f;
  int x0 = (int) floorf(fx), y0 = (int) floorf(fy);
  float tx = fx - (float) x0, ty = fy - (float) y0;
  int ix0 = clampi(x0, 0, mw - 1), ix1 = clampi(x0 + 1, 0, mw - 1);
  int iy0 = clampi(y0, 0, mh - 1), iy1 = clampi(y0 + 1, 0, mh - 1);
  const tgi_float4 *d = t->mips[mip], *r0 = d + iy0 * mw, *r1 = d + iy1 * mw;
#if TGI_HAVE_SIMD
  __m128 vtx = _mm_set1_ps(tx), vty = _mm_set1_ps(ty);
  __m128 a0 = _mm_loadu_ps(r0[ix0].v), a1 = _mm_loadu_ps(r0[ix1].v);
  __m128 b0 = _mm_loadu_ps(r1[ix0].v), b1 = _mm_loadu_ps(r1[ix1].v);
  __m128 c0 = _mm_add_ps(a0, _mm_mul_ps(_mm_sub_ps(a1, a0), vtx));
  __m128 c1 = _mm_add_ps(b0, _mm_mul_ps(_mm_sub_ps(b1, b0), vtx));
  tgi_float4 out;
  _mm_storeu_ps(out.v, _mm_add_ps(c0, _mm_mul_ps(_mm_sub_ps(c1, c0), vty)));
  return out;
#else
  return f4_lerp(f4_lerp(r0[ix0], r0[ix1], tx), f4_lerp(r1[ix0], r1[ix1], tx), ty);
#endif
}

static inline tgi_float4 tex2D(const tgi_texture* t, float u, float v) { return tex_sample_mip(t, u, v, 0); }

static inline tgi_float4 tex2Dlod(const tgi_texture* t, float u, float v, float lod) {
  int maxm = t->mip_count - 1;
  float cl = clampf(lod, 0.0f, (float) maxm);
  int m0 = (int) cl, m1 = m0 < maxm ? m0 + 1 : maxm;
  float f = cl - (float) m0;
  if (f <= 1e-4f || m0 == m1) return tex_sample_mip(t, u, v, m0);
  return f4_lerp(tex_sample_mip(t, u, v, m0), tex_sample_mip(t, u, v, m1), f);
}

// ============================================================================
// 3. PBR Shading, ACES Tonemapping & Octahedral Normals
// ============================================================================

static inline float GetLuminance(tgi_float3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }
static inline float IGN(float x, float y) { return fracf_fast(52.9829189f * fracf_fast(x * 0.06711056f + y * 0.00583715f)); }

static inline tgi_float3 ACESFilm(tgi_float3 x) {
  // Narkowicz ACES Filmic curve + fast gamma 2.2 encoding
  float r = satf((x.r * (2.51f * x.r + 0.03f)) / (x.r * (2.43f * x.r + 0.59f) + 0.14f));
  float g = satf((x.g * (2.51f * x.g + 0.03f)) / (x.g * (2.43f * x.g + 0.59f) + 0.14f));
  float b = satf((x.b * (2.51f * x.b + 0.03f)) / (x.b * (2.43f * x.b + 0.59f) + 0.14f));
  return f3(fast_pow_inv22(r), fast_pow_inv22(g), fast_pow_inv22(b));
}

static inline tgi_float3 ReinJ(tgi_float3 x, float hdr_red) {
  float l = fmaxf(GetLuminance(x), 0.0f);
  float scale = (hdr_red * l / (l + 1.0f)) / (l + 0.0001f);
  return f3(fast_pow_inv22(fmaxf(x.r * scale, 0.0f)),
            fast_pow_inv22(fmaxf(x.g * scale, 0.0f)),
            fast_pow_inv22(fmaxf(x.b * scale, 0.0f)));
}

static inline tgi_float3 IReinJ(tgi_float3 x, float hdr_red) {
  tgi_float3 lin = f3(fast_pow22(fmaxf(x.r, 0.0f)), fast_pow22(fmaxf(x.g, 0.0f)), fast_pow22(fmaxf(x.b, 0.0f)));
  float l = GetLuminance(lin);
  float denom = l - hdr_red;
  if (denom > -1e-4f) denom = -1e-4f;
  float scale = (-l / denom) / (l + 0.0001f);
  return f3(fmaxf(lin.r * scale, 1e-7f), fmaxf(lin.g * scale, 1e-7f), fmaxf(lin.b * scale, 1e-7f));
}

// Fast GGX Microfacet PBR Direct Lighting (Cook-Torrance BRDF)
static inline tgi_float3 shade_pbr_direct(
  const tgi_renderer* r,
  tgi_float3 vpos,
  tgi_float3 N,
  tgi_float3 albedo,
  tgi_float3 emissive,
  float metallic,
  float roughness
) {
  tgi_float3 V = f3_scale(f3_norm(vpos), -1.0f);
  float NdotV = fmaxf(dot_f3(N, V), 0.001f);
  float rough = clampf(roughness, 0.06f, 1.0f);
  float a = rough * rough;
  float a2 = a * a;

  // Base reflectivity F0 (0.04 for dielectrics, albedo for metals)
  tgi_float3 F0 = f3_lerp(f3(0.04f, 0.04f, 0.04f), albedo, metallic);
  tgi_float3 diffAlbedo = f3_scale(albedo, (1.0f - metallic) * (1.0f / TGI_PI));

  // Hemisphere sky/ground ambient
  float hemi = 0.5f + 0.5f * N.y;
  tgi_float3 ambient = f3_lerp(f3_scale(r->ambient_color, 0.6f), f3_add(r->ambient_color, f3(0.12f, 0.14f, 0.18f)), hemi);
  tgi_float3 Lo = f3_add(emissive, f3_mul(albedo, ambient));

  for (int li = 0; li < r->light_count; li++) {
    tgi_float3 L;
    float att = 1.0f;
    if (r->lights[li].directional) {
      L = f3_norm(r->lights[li].position);
    } else {
      tgi_float3 toL = f3_sub(r->lights[li].position, vpos);
      float d2 = dot_f3(toL, toL);
      L = f3_scale(toL, fast_rsqrtf(d2 + 1e-6f));
      att = 1.0f / (d2 + r->lights[li].radius);
    }
    float NdotL = fmaxf(dot_f3(N, L), 0.0f);
    if (NdotL <= 0.0f) continue;

    tgi_float3 H = f3_norm(f3_add(V, L));
    float NdotH = fmaxf(dot_f3(N, H), 0.0f);
    float HdotV = fmaxf(dot_f3(H, V), 0.0f);

    // GGX Normal Distribution D
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (TGI_PI * denom * denom + 1e-6f);

    // Schlick Fresnel F
    float om = 1.0f - HdotV;
    float om5 = om * om * om * om * om;
    tgi_float3 F = f3(F0.r + (1.0f - F0.r) * om5, F0.g + (1.0f - F0.g) * om5, F0.b + (1.0f - F0.b) * om5);

    // Simplified Smith G / (4 * NdotV * NdotL)
    float vis = 0.25f / (lerpf(NdotL, 1.0f, a * 0.5f) * lerpf(NdotV, 1.0f, a * 0.5f) + 0.001f);
    tgi_float3 spec = f3_scale(F, D * vis);
    tgi_float3 kD = f3(1.0f - F.r, 1.0f - F.g, 1.0f - F.b);
    tgi_float3 brdf = f3_add(f3_mul(kD, diffAlbedo), spec);
    tgi_float3 rad = f3_scale(r->lights[li].color, att * NdotL);
    Lo = f3_add(Lo, f3_mul(brdf, rad));
  }
  return f3_scale(Lo, r->cfg.exposure);
}

static inline tgi_float2 OCTtoUV(tgi_float3 xyz) {
  tgi_float3 octsn = f3(sign_hlsl(xyz.x), sign_hlsl(xyz.y), sign_hlsl(xyz.z));
  float sd = dot_f3(xyz, octsn);
  tgi_float3 oct = (fabsf(sd) > 1e-8f) ? f3_scale(xyz, 1.0f / sd) : f3(0, 0, 1);
  if (oct.z < 0.0f) {
    float ax = fabsf(oct.x), ay = fabsf(oct.y);
    oct.x = octsn.x * (1.0f - ay); oct.y = octsn.y * (1.0f - ax);
  }
  return f2(0.5f + 0.5f * oct.x, 0.5f + 0.5f * oct.y);
}

static inline tgi_float3 UVtoOCT(tgi_float2 xy) {
  tgi_float3 xyz = f3(2.0f * xy.x - 1.0f, 2.0f * xy.y - 1.0f, 0.0f);
  float ax = fabsf(xyz.x), ay = fabsf(xyz.y);
  xyz.z = 1.0f - (ax + ay);
  if (xyz.z < 0.0f) { xyz.x = sign_hlsl(xyz.x) * (1.0f - ay); xyz.y = sign_hlsl(xyz.y) * (1.0f - ax); }
  return xyz;
}

static inline tgi_float2 NormalEncode(tgi_float3 n) { return OCTtoUV(f3_scale(n, -1.0f)); }
static inline tgi_float3 NormalDecode(tgi_float2 n) { return f3_norm(f3_scale(UVtoOCT(n), -1.0f)); }

static inline tgi_float3 GetEyePos(const tgi_renderer* r, float u, float v, float z) {
  float mx = r->fl / r->iaspect.x, my = r->fl / r->iaspect.y;
  float dv = z * r->far_plane + 1.0f;
  return f3(dv * (2.0f * u - 1.0f) * mx, dv * (2.0f * v - 1.0f) * my, dv);
}

static inline float GetDepth(const tgi_renderer* r, float u, float v) { return tex2D(&r->depth_tex, u, v).r; }

static inline float CalcTransfer(tgi_float3 pos0, tgi_float3 nor0, tgi_float3 pos1, tgi_float3 nor1, float att) {
  float lumMult = dot_f3(pos1, pos1) + 0.001f;
  tgi_float3 d = f3_sub(pos1, pos0);
  float dist2 = dot_f3(d, d);
  tgi_float3 dir = f3_scale(d, fast_rsqrtf(dist2 + 1e-12f));
  return fmaxf(satf(dot_f3(nor0, dir) + 0.0312f) * satf(-dot_f3(nor1, dir) + 0.0312f) * lumMult / (att + dist2), 0.0f);
}

// ============================================================================
// 4. Lifecycle & Frame Setup
// ============================================================================

tgi_config tgi_default_config(void) {
  return (tgi_config) {
    .gi_intensity = 1.4f, .ao_intensity = 0.85f, .ray_length = 1.0f, .fadeout = 0.85f,
    .bloom_intensity = 0.30f, .sharpen_intensity = 0.45f, .sharpen_dehalo = 0.80f,
    .exposure = 1.15f, .fov_deg = 70.0f, .far_plane = 50.0f,
    .gi_rays = 4, .gi_steps = 8, .gi_div = 4,
    .enable_gi = false, .enable_bloom = false, .enable_sharpen = false,
    .enable_skybox = true, .debug_gi_view = false, .wireframe_mode = false
  };
}

tgi_material tgi_default_material(tgi_float3 albedo) {
  return (tgi_material) { .albedo = albedo, .emissive = {{0,0,0}}, .metallic = 0.1f, .roughness = 0.45f };
}

bool tgi_init(tgi_renderer* r, int width, int height, const tgi_config* cfg) {
  memset(r, 0, sizeof(*r));
  r->cfg = cfg ? *cfg : tgi_default_config();
  r->width = width > 1 ? width : 1;
  r->height = height > 1 ? height : 1;
  r->res = f2((float) r->width, (float) r->height);
  r->inv_res = f2(1.0f / r->res.x, 1.0f / r->res.y);
  r->iaspect = f2(1.0f, r->res.x / r->res.y);
  r->far_plane = r->cfg.far_plane > 0.1f ? r->cfg.far_plane : 50.0f;
  r->fl = 1.0f / tanf(0.5f * 0.0174532925f * (r->cfg.fov_deg > 1.0f ? r->cfg.fov_deg : 70.0f));
  r->ambient_color = f3(0.09f, 0.095f, 0.11f);
  r->sky_zenith    = f3(0.05f, 0.07f, 0.12f);
  r->sky_horizon   = f3(0.14f, 0.16f, 0.22f);

  int w = r->width, h = r->height;
  int giDiv = clampi(r->cfg.gi_div > 0 ? r->cfg.gi_div : 4, 2, 8);
  int den1Div = clampi(giDiv / 2, 2, 4);
  int sampDiv = giDiv * 2;

  r->backbuffer  = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->depth_tex   = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->gbuf_normal = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->gbuf_albedo = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->motion_tex  = tex_create(w, h, 1, TGI_WRAP_CLAMP);

  r->NormalTex   = tex_create(div_rnd_up(w, den1Div), div_rnd_up(h, den1Div), 5, TGI_WRAP_CLAMP);
  r->DepDivTex   = tex_create(div_rnd_up(w, sampDiv), div_rnd_up(h, sampDiv), 5, TGI_WRAP_CLAMP);
  r->NorDivTex   = tex_create(div_rnd_up(w, sampDiv), div_rnd_up(h, sampDiv), 5, TGI_WRAP_CLAMP);
  r->LumDivTex   = tex_create(div_rnd_up(w, sampDiv), div_rnd_up(h, sampDiv), 5, TGI_WRAP_BORDER);

  r->GITex       = tex_create(div_rnd_up(w, giDiv), div_rnd_up(h, giDiv), 2, TGI_WRAP_CLAMP);
  r->CurTex      = tex_create(div_rnd_up(w, giDiv), div_rnd_up(h, giDiv), 2, TGI_WRAP_CLAMP);
  r->PreGITex    = tex_create(div_rnd_up(w, giDiv), div_rnd_up(h, giDiv), 2, TGI_WRAP_CLAMP);
  r->PreDepTex   = tex_create(div_rnd_up(w, giDiv), div_rnd_up(h, giDiv), 1, TGI_WRAP_CLAMP);
  r->DenTex0     = tex_create(div_rnd_up(w, giDiv), div_rnd_up(h, giDiv), 1, TGI_WRAP_CLAMP);
  r->DenTex1     = tex_create(div_rnd_up(w, den1Div), div_rnd_up(h, den1Div), 1, TGI_WRAP_CLAMP);

  int bw = div_rnd_up(w, 2), bh = div_rnd_up(h, 2);
  r->BloomLight  = tex_create(bw, bh, 1, TGI_WRAP_CLAMP);
  for (int i = 0; i < 5; i++) {
    r->BloomDown[i] = tex_create(div_rnd_up(bw, 2 << i), div_rnd_up(bh, 2 << i), 1, TGI_WRAP_CLAMP);
    r->BloomUp[i]   = tex_create((i == 0) ? bw : div_rnd_up(bw, 1 << i), (i == 0) ? bh : div_rnd_up(bh, 1 << i), 1, TGI_WRAP_CLAMP);
  }

  r->SharpLum = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->post_buf = tex_create(w, h, 1, TGI_WRAP_CLAMP);
  r->debug_gi = tex_create(w, h, 1, TGI_WRAP_CLAMP);

  r->tri_capacity = 4096;
  r->tri_queue = (tgi_tri_cmd*) malloc(r->tri_capacity * sizeof(tgi_tri_cmd));
  r->tri_count = 0;
  return true;
}

void tgi_destroy(tgi_renderer* r) {
  tex_free(&r->backbuffer);  tex_free(&r->depth_tex);
  tex_free(&r->gbuf_normal); tex_free(&r->gbuf_albedo); tex_free(&r->motion_tex);
  tex_free(&r->NormalTex);   tex_free(&r->DepDivTex);
  tex_free(&r->NorDivTex);   tex_free(&r->LumDivTex);
  tex_free(&r->GITex);       tex_free(&r->CurTex);
  tex_free(&r->PreGITex);    tex_free(&r->PreDepTex);
  tex_free(&r->DenTex0);     tex_free(&r->DenTex1);
  tex_free(&r->BloomLight);
  for (int i = 0; i < 5; i++) { tex_free(&r->BloomDown[i]); tex_free(&r->BloomUp[i]); }
  tex_free(&r->SharpLum); tex_free(&r->post_buf); tex_free(&r->debug_gi);
  free(r->tri_queue); r->tri_queue = NULL;
}

bool tgi_resize(tgi_renderer* r, int width, int height) {
  if (r->width == width && r->height == height) return true;
  tgi_config cfg = r->cfg;
  tgi_light saved_lights[TURBOGI_MAX_LIGHTS];
  int saved_lc = r->light_count;
  memcpy(saved_lights, r->lights, sizeof(saved_lights));
  tgi_destroy(r);
  bool ok = tgi_init(r, width, height, &cfg);
  r->light_count = saved_lc;
  memcpy(r->lights, saved_lights, sizeof(saved_lights));
  return ok;
}

void tgi_set_camera(tgi_renderer* r, float fov_deg, float far_plane) {
  r->cfg.fov_deg = fov_deg;
  r->far_plane = far_plane > 0.1f ? far_plane : 50.0f;
  r->fl = 1.0f / tanf(0.5f * 0.0174532925f * fov_deg);
}

void tgi_clear_lights(tgi_renderer* r) { r->light_count = 0; }
void tgi_add_light(tgi_renderer* r, tgi_float3 pos, tgi_float3 color, float radius) {
  if (r->light_count < TURBOGI_MAX_LIGHTS) r->lights[r->light_count++] = (tgi_light) { pos, color, radius, false };
}
void tgi_add_directional_light(tgi_renderer* r, tgi_float3 view_dir, tgi_float3 color) {
  if (r->light_count < TURBOGI_MAX_LIGHTS) r->lights[r->light_count++] = (tgi_light) { view_dir, color, 1.0f, true };
}

void tgi_clear(tgi_renderer* r, float cr, float cg, float cb, float ca) {
  r->tri_count = 0;
  const int W = r->width, H = r->height;
  const bool sky = r->cfg.enable_skybox;
  const bool need_gbuf = r->cfg.enable_gi;
  const tgi_float4 d1 = f4(1.0f, 0.0f, 0.0f, 1.0f);
  const tgi_float4 n0 = f4(0.5f, 0.5f, 0.0f, 1.0f);
  const tgi_float4 a0 = f4(0.0f, 0.0f, 0.0f, 1.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < H; y++) {
    tgi_float4 bg;
    if (sky) {
      float t = (float) y * r->inv_res.y;
      tgi_float3 sc = f3_lerp(r->sky_zenith, r->sky_horizon, t < 0.65f ? (t / 0.65f) : 1.0f);
      bg = f4(sc.r, sc.g, sc.b, 1.0f);
    } else {
      bg = f4(cr, cg, cb, ca);
    }
    int row = y * W;
    for (int x = 0; x < W; x++) {
      int idx = row + x;
      r->backbuffer.mips[0][idx] = bg;
      r->depth_tex.mips[0][idx]  = d1;
      if (need_gbuf) {
        r->gbuf_normal.mips[0][idx] = n0;
        r->gbuf_albedo.mips[0][idx] = a0;
      }
    }
  }
}

// ============================================================================
// 5. Retained Triangle Queue & 32x32 Tile-Binned Parallel PBR Rasterizer
// ============================================================================

static inline void mul_mat4_vec4(const float m[16], const float v[4], float out[4]) {
  out[0] = m[0]*v[0] + m[4]*v[1] + m[8]*v[2]  + m[12]*v[3];
  out[1] = m[1]*v[0] + m[5]*v[1] + m[9]*v[2]  + m[13]*v[3];
  out[2] = m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14]*v[3];
  out[3] = m[3]*v[0] + m[7]*v[1] + m[11]*v[2] + m[15]*v[3];
}

static inline tgi_float3 mul_mat4_dir(const float m[16], tgi_float3 v) {
  return f3(m[0]*v.x + m[4]*v.y + m[8]*v.z, m[1]*v.x + m[5]*v.y + m[9]*v.z, m[2]*v.x + m[6]*v.y + m[10]*v.z);
}

static inline float edge_fn(float ax, float ay, float bx, float by, float cx, float cy) {
  return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

static void mul_mat4_mat4(const float a[16], const float b[16], float out[16]) {
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < 4; r++)
      out[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
}

void tgi_rasterize_triangles(
  tgi_renderer* r,
  const tgi_vertex* vertices,
  const uint32_t* indices,
  uint32_t index_count,
  const float mv[16],
  const float proj[16],
  bool cull_backface
) {
  if (!vertices || index_count < 3) return;
  const int W = r->width, H = r->height;
  const float halfW = 0.5f * (float) W, halfH = 0.5f * (float) H;
  uint32_t tri_count = index_count / 3;

  if (r->tri_count + tri_count > r->tri_capacity) {
    uint32_t newCap = r->tri_capacity * 2;
    while (newCap < r->tri_count + tri_count) newCap *= 2;
    r->tri_queue = (tgi_tri_cmd*) realloc(r->tri_queue, newCap * sizeof(tgi_tri_cmd));
    r->tri_capacity = newCap;
  }

  for (uint32_t t = 0; t < tri_count; t++) {
    uint32_t i0 = indices ? indices[t * 3 + 0] : (t * 3 + 0);
    uint32_t i1 = indices ? indices[t * 3 + 1] : (t * 3 + 1);
    uint32_t i2 = indices ? indices[t * 3 + 2] : (t * 3 + 2);
    const tgi_vertex* vtx[3] = { &vertices[i0], &vertices[i1], &vertices[i2] };

    tgi_tri_cmd cmd;
    bool behind = false;
    for (int k = 0; k < 3; k++) {
      float p4[4] = { vtx[k]->pos.x, vtx[k]->pos.y, vtx[k]->pos.z, 1.0f };
      float vp[4], cp[4];
      mul_mat4_vec4(mv, p4, vp);
      mul_mat4_vec4(proj, vp, cp);
      if (cp[3] <= 0.08f) { behind = true; break; }
      cmd.inv_w[k] = 1.0f / cp[3];
      cmd.sx[k] = (cp[0] * cmd.inv_w[k] + 1.0f) * halfW;
      cmd.sy[k] = (1.0f - cp[1] * cmd.inv_w[k]) * halfH;
      cmd.vz[k] = fabsf(vp[2]);
      cmd.view_p[k][0] = vp[0]; cmd.view_p[k][1] = vp[1]; cmd.view_p[k][2] = vp[2];
      cmd.view_n[k] = f3_norm(mul_mat4_dir(mv, vtx[k]->normal));
    }
    if (behind) continue;

    float area = edge_fn(cmd.sx[0], cmd.sy[0], cmd.sx[1], cmd.sy[1], cmd.sx[2], cmd.sy[2]);
    if (cull_backface && area <= 0.0f) continue;
    if (fabsf(area) < 1e-4f) continue;
    cmd.inv_area = 1.0f / area;

    cmd.minX = clampi((int) floorf(fminf(cmd.sx[0], fminf(cmd.sx[1], cmd.sx[2]))), 0, W - 1);
    cmd.maxX = clampi((int) ceilf (fmaxf(cmd.sx[0], fmaxf(cmd.sx[1], cmd.sx[2]))), 0, W - 1);
    cmd.minY = clampi((int) floorf(fminf(cmd.sy[0], fminf(cmd.sy[1], cmd.sy[2]))), 0, H - 1);
    cmd.maxY = clampi((int) ceilf (fmaxf(cmd.sy[0], fmaxf(cmd.sy[1], cmd.sy[2]))), 0, H - 1);
    if (cmd.minX > cmd.maxX || cmd.minY > cmd.maxY) continue;

    cmd.dx0 =  (cmd.sy[2] - cmd.sy[1]) * cmd.inv_area;
    cmd.dy0 = -(cmd.sx[2] - cmd.sx[1]) * cmd.inv_area;
    cmd.dx1 =  (cmd.sy[0] - cmd.sy[2]) * cmd.inv_area;
    cmd.dy1 = -(cmd.sx[0] - cmd.sx[2]) * cmd.inv_area;
    cmd.albedo    = vtx[0]->albedo;
    cmd.emissive  = vtx[0]->emissive;
    cmd.metallic  = vtx[0]->metallic;
    cmd.roughness = vtx[0]->roughness;
    r->tri_queue[r->tri_count++] = cmd;
  }
}

// Single-pass lock-free 32x32 tile-binned OpenMP PBR rasterizer!
void tgi_flush_tiles(tgi_renderer* r) {
  if (r->tri_count == 0) { r->last_drawn_tris = 0; return; }
  const int W = r->width, H = r->height;
  const int tilesX = (W + TURBOGI_TILE_SIZE - 1) / TURBOGI_TILE_SIZE;
  const int tilesY = (H + TURBOGI_TILE_SIZE - 1) / TURBOGI_TILE_SIZE;
  const int totalTiles = tilesX * tilesY;
  const float invFar = 1.0f / r->far_plane;
  const bool need_gbuf = r->cfg.enable_gi;
  const uint32_t triCount = r->tri_count;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int tile = 0; tile < totalTiles; tile++) {
    int tx = tile % tilesX;
    int ty = tile / tilesX;
    int tx0 = tx * TURBOGI_TILE_SIZE;
    int ty0 = ty * TURBOGI_TILE_SIZE;
    int tx1 = tx0 + TURBOGI_TILE_SIZE - 1; if (tx1 >= W) tx1 = W - 1;
    int ty1 = ty0 + TURBOGI_TILE_SIZE - 1; if (ty1 >= H) ty1 = H - 1;

    for (uint32_t t = 0; t < triCount; t++) {
      const tgi_tri_cmd* st = &r->tri_queue[t];
      if (st->maxX < tx0 || st->minX > tx1 || st->maxY < ty0 || st->minY > ty1) continue;

      int x0 = st->minX > tx0 ? st->minX : tx0;
      int x1 = st->maxX < tx1 ? st->maxX : tx1;
      int y0 = st->minY > ty0 ? st->minY : ty0;
      int y1 = st->maxY < ty1 ? st->maxY : ty1;

      float px0 = (float) x0 + 0.5f, py0 = (float) y0 + 0.5f;
      float w0_row = edge_fn(st->sx[1], st->sy[1], st->sx[2], st->sy[2], px0, py0) * st->inv_area;
      float w1_row = edge_fn(st->sx[2], st->sy[2], st->sx[0], st->sy[0], px0, py0) * st->inv_area;

      for (int y = y0; y <= y1; y++) {
        float w0 = w0_row, w1 = w1_row;
        int row_off = y * W;
        for (int x = x0; x <= x1; x++) {
          float w2 = 1.0f - w0 - w1;
          if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
            float p0 = w0 * st->inv_w[0], p1 = w1 * st->inv_w[1], p2 = w2 * st->inv_w[2];
            float inv_z = 1.0f / (p0 + p1 + p2);
            float z_cam = (st->vz[0] * p0 + st->vz[1] * p1 + st->vz[2] * p2) * inv_z;
            float lin_depth = clampf((z_cam - 1.0f) * invFar, 0.0001f, 0.9999f);

            int idx = row_off + x;
            if (lin_depth < r->depth_tex.mips[0][idx].r) {
              tgi_float3 n = f3_norm(f3(
                (st->view_n[0].x * p0 + st->view_n[1].x * p1 + st->view_n[2].x * p2) * inv_z,
                (st->view_n[0].y * p0 + st->view_n[1].y * p1 + st->view_n[2].y * p2) * inv_z,
                (st->view_n[0].z * p0 + st->view_n[1].z * p1 + st->view_n[2].z * p2) * inv_z
              ));
              tgi_float3 vpos = f3(
                (st->view_p[0][0] * p0 + st->view_p[1][0] * p1 + st->view_p[2][0] * p2) * inv_z,
                (st->view_p[0][1] * p0 + st->view_p[1][1] * p1 + st->view_p[2][1] * p2) * inv_z,
                (st->view_p[0][2] * p0 + st->view_p[1][2] * p1 + st->view_p[2][2] * p2) * inv_z
              );

              tgi_float3 direct_lin = shade_pbr_direct(r, vpos, n, st->albedo, st->emissive, st->metallic, st->roughness);
              tgi_float3 sdr = need_gbuf ? ReinJ(direct_lin, HDR_RED_GI) : ACESFilm(direct_lin);

              r->depth_tex.mips[0][idx].r = lin_depth;
              r->backbuffer.mips[0][idx]  = f4(sdr.r, sdr.g, sdr.b, 1.0f);
              if (need_gbuf) {
                tgi_float2 oct_n = NormalEncode(f3(n.x, -n.y, -n.z));
                r->gbuf_normal.mips[0][idx] = f4(oct_n.x, oct_n.y, 0.0f, 1.0f);
                r->gbuf_albedo.mips[0][idx] = f4(st->albedo.r, st->albedo.g, st->albedo.b, 1.0f);
              }
            }
          }
          w0 += st->dx0;
          w1 += st->dx1;
        }
        w0_row += st->dy0;
        w1_row += st->dy1;
      }
    }
  }

  r->last_drawn_tris = r->tri_count;
  r->tri_count = 0;
}

void tgi_draw_box_pbr(tgi_renderer* r, const float model[16], const float view[16], const float proj[16],
                      tgi_float3 h, tgi_material mat) {
  if (r->cfg.wireframe_mode) { tgi_draw_box_wireframe(r, model, view, proj, h, mat.albedo, false); return; }
  static const float fn[6][3] = { {0,0,1}, {0,0,-1}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0} };
  static const float fv[6][4][3] = {
    {{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}}, {{1,-1,-1},{-1,-1,-1},{-1,1,-1},{1,1,-1}},
    {{1,-1,1},{1,-1,-1},{1,1,-1},{1,1,1}}, {{-1,-1,-1},{-1,-1,1},{-1,1,1},{-1,1,-1}},
    {{-1,1,1},{1,1,1},{1,1,-1},{-1,1,-1}}, {{-1,-1,-1},{1,-1,-1},{1,-1,1},{-1,-1,1}}
  };
  tgi_vertex verts[24]; uint32_t idx[36];
  for (int f = 0; f < 6; f++) {
    tgi_float3 n = f3(fn[f][0], fn[f][1], fn[f][2]);
    for (int k = 0; k < 4; k++) {
      verts[f*4 + k] = (tgi_vertex) {
        f3(fv[f][k][0]*h.x, fv[f][k][1]*h.y, fv[f][k][2]*h.z), n, mat.albedo, mat.emissive, mat.metallic, mat.roughness
      };
    }
    uint32_t b = (uint32_t) (f * 4);
    idx[f*6+0]=b; idx[f*6+1]=b+1; idx[f*6+2]=b+2; idx[f*6+3]=b; idx[f*6+4]=b+2; idx[f*6+5]=b+3;
  }
  float mv[16]; mul_mat4_mat4(view, model, mv);
  tgi_rasterize_triangles(r, verts, idx, 36, mv, proj, true);
}

void tgi_draw_sphere_pbr(tgi_renderer* r, const float model[16], const float view[16], const float proj[16],
                         float radius, tgi_material mat) {
  const int stacks = 8, slices = 12;
  tgi_vertex verts[(8 + 1) * (12 + 1)]; uint32_t idx[8 * 12 * 6];
  int vc = 0, ic = 0;
  for (int i = 0; i <= stacks; i++) {
    float phi = TGI_PI * (float) i / (float) stacks, sp = sinf(phi), cp = cosf(phi);
    for (int j = 0; j <= slices; j++) {
      float th = TGI_TAU * (float) j / (float) slices;
      tgi_float3 n = f3(sp * cosf(th), cp, sp * sinf(th));
      verts[vc++] = (tgi_vertex) { f3_scale(n, radius), n, mat.albedo, mat.emissive, mat.metallic, mat.roughness };
    }
  }
  for (int i = 0; i < stacks; i++) {
    for (int j = 0; j < slices; j++) {
      uint32_t a = (uint32_t) (i * (slices + 1) + j), b = a + (uint32_t) (slices + 1);
      idx[ic++]=a; idx[ic++]=b; idx[ic++]=a+1; idx[ic++]=a+1; idx[ic++]=b; idx[ic++]=b+1;
    }
  }
  float mv[16]; mul_mat4_mat4(view, model, mv);
  tgi_rasterize_triangles(r, verts, idx, (uint32_t) ic, mv, proj, true);
}

void tgi_draw_box(tgi_renderer* r, const float m[16], const float v[16], const float p[16], tgi_float3 h, tgi_float3 a, tgi_float3 e) {
  tgi_draw_box_pbr(r, m, v, p, h, (tgi_material){ a, e, 0.12f, 0.42f });
}

void tgi_draw_sphere(tgi_renderer* r, const float m[16], const float v[16], const float p[16], float rad, tgi_float3 a, tgi_float3 e) {
  tgi_draw_sphere_pbr(r, m, v, p, rad, (tgi_material){ a, e, 0.25f, 0.30f });
}

// ============================================================================
// 6. 3D Depth-Tested Editor Overlays
// ============================================================================

void tgi_draw_line_3d(tgi_renderer* r, tgi_float3 a, tgi_float3 b, const float view[16], const float proj[16],
                      tgi_float3 color, bool depth_test, bool thick) {
  float va[4], vb[4], ca[4], cb[4];
  float pa[4] = { a.x, a.y, a.z, 1.0f }, pb[4] = { b.x, b.y, b.z, 1.0f };
  mul_mat4_vec4(view, pa, va); mul_mat4_vec4(view, pb, vb);
  const float zn = -0.15f;
  if (va[2] > zn && vb[2] > zn) return;
  if (va[2] > zn) { float t = (zn - va[2]) / (vb[2] - va[2]); for (int i=0;i<3;i++) va[i]=lerpf(va[i],vb[i],t); va[2]=zn; }
  else if (vb[2] > zn) { float t = (zn - vb[2]) / (va[2] - vb[2]); for (int i=0;i<3;i++) vb[i]=lerpf(vb[i],va[i],t); vb[2]=zn; }
  mul_mat4_vec4(proj, va, ca); mul_mat4_vec4(proj, vb, cb);
  if (ca[3] <= 1e-4f || cb[3] <= 1e-4f) return;

  float halfW = 0.5f * (float) r->width, halfH = 0.5f * (float) r->height;
  float x0 = (ca[0]/ca[3] + 1.0f)*halfW, y0 = (1.0f - ca[1]/ca[3])*halfH;
  float x1 = (cb[0]/cb[3] + 1.0f)*halfW, y1 = (1.0f - cb[1]/cb[3])*halfH;
  float d0 = clampf((fabsf(va[2]) - 1.0f) / r->far_plane, 0.0001f, 0.9999f);
  float d1 = clampf((fabsf(vb[2]) - 1.0f) / r->far_plane, 0.0001f, 0.9999f);
  float dx = x1 - x0, dy = y1 - y0, steps = fmaxf(fabsf(dx), fabsf(dy));
  if (steps < 1.0f) steps = 1.0f;
  if (steps > 2048.0f) steps = 2048.0f;
  float sx = dx/steps, sy = dy/steps, sd = (d1-d0)/steps;
  tgi_float4 col4 = f4(color.r, color.g, color.b, 1.0f);
  int W = r->width, H = r->height, nsteps = (int) steps;
  float cx = x0, cy = y0, cd = d0;
  for (int i = 0; i <= nsteps; i++, cx += sx, cy += sy, cd += sd) {
    int ix = (int) cx, iy = (int) cy;
    if (ix < 0 || ix >= W || iy < 0 || iy >= H) continue;
    int idx = iy * W + ix;
    if (!depth_test || cd <= r->depth_tex.mips[0][idx].r + 0.002f) {
      r->post_buf.mips[0][idx] = col4;
      if (thick) {
        if (ix + 1 < W) r->post_buf.mips[0][idx + 1] = col4;
        if (iy + 1 < H) r->post_buf.mips[0][idx + W] = col4;
      }
    }
  }
}

void tgi_draw_box_wireframe(tgi_renderer* r, const float model[16], const float view[16], const float proj[16],
                            tgi_float3 h, tgi_float3 color, bool depth_test) {
  tgi_float3 c[8];
  static const float sgn[8][3] = {{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
  for (int i = 0; i < 8; i++) {
    float p[4] = { sgn[i][0]*h.x, sgn[i][1]*h.y, sgn[i][2]*h.z, 1.0f }, w[4];
    mul_mat4_vec4(model, p, w);
    c[i] = f3(w[0], w[1], w[2]);
  }
  static const int e[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
  for (int i = 0; i < 12; i++) tgi_draw_line_3d(r, c[e[i][0]], c[e[i][1]], view, proj, color, depth_test, false);
}

// ============================================================================
// 7. Decoupled Low-Res TurboGI + Half-Res XenonBloom + ZenSharpen
// ============================================================================

static inline float GTAOContrH(float a, float n) {
  float g = 0.25f * (-cosf(2.0f * a - n) + cosf(n) + 2.0f * a * sinf(n));
  return isnan(g) ? 1.0f : g;
}
static inline float CalcFog(float d, float den, float fadeout) {
  float se_y = fmaxf(0.001f + 0.999f * fadeout, 0.001f);
  float dden = satf(d / se_y) * den;
  return satf(1.0f - fast_expf(-dden * dden));
}

static void pass_turbo_gi(tgi_renderer* r) {
  const float gi_intensity = r->cfg.gi_intensity, ao_intensity = r->cfg.ao_intensity;
  const float ray_length = r->cfg.ray_length, fadeout = r->cfg.fadeout;
  const float frame_mod = IGNSCROLL * (float) ((r->frame_count % 32) + 1);

  {
    const int nw = r->NormalTex.width, nh = r->NormalTex.height;
    const float inw = 1.0f / (float) nw, inh = 1.0f / (float) nh;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < nh; y++) {
      float v = ((float) y + 0.5f) * inh;
      tgi_float4* dst = r->NormalTex.mips[0] + y * nw;
      for (int x = 0; x < nw; x++) {
        tgi_float3 n = NormalDecode(tex2D(&r->gbuf_normal, ((float) x + 0.5f) * inw, v).xy);
        dst[x] = f4(0.5f + 0.5f*n.x, 0.5f + 0.5f*n.y, 0.5f + 0.5f*n.z, 1.0f);
      }
    }
    tex_generate_mips(&r->NormalTex);
  }

  {
    const int dw = r->DepDivTex.width, dh = r->DepDivTex.height;
    const float idw = 1.0f / (float) dw, idh = 1.0f / (float) dh;
    const float hpx = 2.0f * r->inv_res.x, hpy = 2.0f * r->inv_res.y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; y++) {
      float v = ((float) y + 0.5f) * idh; int row = y * dw;
      for (int x = 0; x < dw; x++) {
        float u = ((float) x + 0.5f) * idw, dep = GetDepth(r, u, v);
        tgi_float4 nor = f4_add(f4_add(tex2Dlod(&r->NormalTex, u+hpx, v+hpy, 2.0f), tex2Dlod(&r->NormalTex, u+hpx, v-hpy, 2.0f)),
                                f4_add(tex2Dlod(&r->NormalTex, u-hpx, v+hpy, 2.0f), tex2Dlod(&r->NormalTex, u-hpx, v-hpy, 2.0f)));
        nor = f4_scale(nor, 0.25f); nor.a = 0.0f;
        tgi_float3 inp = tex2D(&r->backbuffer, u, v).rgb;
        inp = IReinJ(f3(satf(inp.r), satf(inp.g), satf(inp.b)), HDR_RED_GI);
        tgi_float3 alb = tex2D(&r->gbuf_albedo, u, v).rgb;
        tgi_float3 prevGI = f3_mul(f3_scale(alb, 0.5f), IReinJ(tex2D(&r->GITex, u, v).rgb, HDR_RED_GI));
        tgi_float4 lum = (dep >= 1.0f) ? f4(0,0,0,1) : f4(fmaxf(0.f,inp.r-0.1f*alb.r)+prevGI.r, fmaxf(0.f,inp.g-0.1f*alb.g)+prevGI.g, fmaxf(0.f,inp.b-0.1f*alb.b)+prevGI.b, 1.0f);
        r->DepDivTex.mips[0][row+x] = f4(dep,0,0,1);
        r->NorDivTex.mips[0][row+x] = nor;
        r->LumDivTex.mips[0][row+x] = lum;
      }
    }
    tex_generate_mips(&r->DepDivTex); tex_generate_mips(&r->NorDivTex); tex_generate_mips(&r->LumDivTex);
  }

  {
    const int RAYS = clampi(r->cfg.gi_rays, 1, 8), STEPS = clampi(r->cfg.gi_steps, 2, 16);
    const float inv_rays = 1.0f / (float) RAYS, inv_steps = 1.0f / (float) STEPS;
    const float ray_step = TGI_TAU * inv_rays;
    const float res_len = sqrtf(r->res.x*r->res.x + r->res.y*r->res.y);
    const float lr_norm = (0.5f * 0.3334f * res_len) * inv_steps * inv_rays;
    const float inrx = res_len * r->inv_res.x, inry = res_len * r->inv_res.y;
    const int gw = r->GITex.width, gh = r->GITex.height;
    const float igw = 1.0f / (float) gw, igh = 1.0f / (float) gh;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int y = 0; y < gh; y++) {
      float vy = (float) y + 0.5f, xy_y = vy * igh;
      tgi_float4* dst = r->GITex.mips[0] + y * gw;
      for (int x = 0; x < gw; x++) {
        float vx = (float) x + 0.5f, xy_x = vx * igw;
        float depth = GetDepth(r, xy_x, xy_y);
        if (depth >= 1.0f) { dst[x] = f4(0,0,0,1); continue; }
        tgi_float3 nt = tex2D(&r->NormalTex, xy_x, xy_y).xyz;
        tgi_float3 surfN = f3_norm(f3(2.f*nt.x-1.f, 2.f*nt.y-1.f, 2.f*nt.z-1.f));
        tgi_float3 posV = GetEyePos(r, xy_x, xy_y, depth), vieV = f3_scale(f3_norm(posV), -1.0f);
        float dir = ray_step * IGN(vx + frame_mod, vy + frame_mod), aoAcc = 0.0f;
        tgi_float3 acc = f3(0,0,0);
        float inv_attm = 1.0f / (1.0f + 0.05f * posV.z);
        float jit = IGN(fmodf(frame_mod + vy, (float) gw), fmodf(frame_mod + vx, (float) gh));
        for (int ii = 0; ii < RAYS; ii++) {
          dir += ray_step;
          float rvx = cosf(dir), rvy = sinf(dir), nMul = (ii >= (RAYS/2)) ? -1.0f : 1.0f;
          tgi_float3 slcN = f3_norm(f3_cross(f3(nMul*rvx, nMul*rvy, 0.f), vieV));
          tgi_float3 T = f3_cross(vieV, slcN), prjN = f3_sub(surfN, f3_scale(slcN, dot_f3(surfN, slcN)));
          float prjLen = len_f3(prjN);
          tgi_float3 prjNN = prjLen > 1e-6f ? f3_scale(prjN, 1.0f / prjLen) : surfN;
          float N = -sign_hlsl(dot_f3(prjN, T)) * fast_acosf(clampf(dot_f3(prjNN, vieV), -1.0f, 1.0f));
          float dvx = rvx * inrx * 0.3334f * ray_length, dvy = rvy * inry * 0.3334f * ray_length;
          float maxDX = sinf(N) * nMul, maxDY = -1.0f;
          for (int i = 0; i < STEPS; i++) {
            float ji = (jit + (float) i) * inv_steps, noff = ji*ji, nint = noff*noff, lod = floorf(4.0f * noff);
            float sx = xy_x + dvx*noff, sy = xy_y + dvy*noff;
            if (sx < 0.f || sx > 1.f || sy < 0.f || sy > 1.f) break;
            float sD = tex2Dlod(&r->DepDivTex, sx, sy, lod).x + 0.0002f;
            tgi_float3 sNT = tex2Dlod(&r->NorDivTex, sx, sy, lod).xyz;
            tgi_float3 sN = f3_norm(f3(2.f*sNT.x-1.f, 2.f*sNT.y-1.f, 2.f*sNT.z-1.f));
            tgi_float3 sL = tex2Dlod(&r->LumDivTex, sx, sy, lod).rgb;
            tgi_float3 posR = GetEyePos(r, sx, sy, sD), sV = f3_norm(f3_sub(posR, posV));
            float vDot = dot_f3(vieV, sV), dz = posR.z - posV.z, att = 1.0f / (1.0f + 0.1f*dz*dz*inv_attm);
            float sh = 0.0f;
            if (vDot > maxDX) maxDX = lerpf(maxDX, vDot, att);
            if (vDot >= maxDY) { maxDY = lerpf(maxDY, vDot, 0.4f + 0.5f*att); sh = fmaxf(vDot - maxDX, 0.0f); }
            if (sh > 0.0f && dot_f3(sV, surfN) > 0.03f)
              acc = f3_add(acc, f3_scale(sL, CalcTransfer(posV, prjNN, posR, sN, 0.1f) * nint * sh));
          }
          aoAcc += GTAOContrH(fast_acosf(clampf(maxDX, -1.0f, 1.0f)) * (-nMul), N) * prjLen;
        }
        tgi_float3 oRGB = ReinJ(f3_scale(acc, lr_norm), HDR_RED_GI);
        dst[x] = f4(oRGB.r, oRGB.g, oRGB.b, satf(2.0f * aoAcc * inv_rays));
      }
    }
  }

  {
    const int cw = r->CurTex.width, ch = r->CurTex.height;
    const float icw = 1.0f / (float) cw, ich = 1.0f / (float) ch;
    const bool has_prev = (r->frame_count > 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < ch; y++) {
      float v = ((float) y + 0.5f) * ich;
      for (int x = 0; x < cw; x++) {
        int idx = y * cw + x;
        float deg = 0.0f;
        if (has_prev) {
          float cd = GetDepth(r, ((float) x + 0.5f) * icw, v), pd = r->PreDepTex.mips[0][idx].r;
          if (cd > 1e-5f && pd > 1e-5f) {
            float r1 = fabsf(pd/cd), r2 = fabsf(cd/pd);
            float p1 = r1*r1; p1*=p1; p1*=p1; p1 = p1*p1*(r1*r1*r1*r1);
            float p2 = r2*r2; p2*=p2; p2 = p2*p2*(r2*r2);
            deg = fminf(satf(p1), satf(p2));
          }
        }
        r->CurTex.mips[0][idx] = f4_lerp(r->GITex.mips[0][idx], r->PreGITex.mips[0][idx], deg * 0.8f);
      }
    }
  }

  {
    const int dw = r->DenTex0.width, dh = r->DenTex0.height;
    const float idw = 1.0f / (float) dw, idh = 1.0f / (float) dh;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int y = 0; y < dh; y++) {
      float v = ((float) y + 0.5f) * idh;
      for (int x = 0; x < dw; x++) {
        float u = ((float) x + 0.5f) * idw, surfD = GetDepth(r, u, v);
        if (surfD >= 1.0f) { r->DenTex0.mips[0][y*dw+x] = f4(0,0,0,1); continue; }
        float ks = 120.0f / fmaxf(surfD, 1e-4f);
        tgi_float4 acc = r->CurTex.mips[0][y*dw+x]; float accW = 1.0f;
        for (int dy = -1; dy <= 1; dy++) {
          int ny = clampi(y+dy, 0, dh-1); float sv = ((float)ny+0.5f)*idh;
          for (int dx = -1; dx <= 1; dx++) {
            int nx = clampi(x+dx, 0, dw-1); float su = ((float)nx+0.5f)*idw;
            float wD = fast_expf(-fabsf(surfD - tex2D(&r->DepDivTex, su, sv).x) * ks);
            acc = f4_add(acc, f4_scale(r->CurTex.mips[0][ny*dw+nx], wD)); accW += wD;
          }
        }
        r->DenTex0.mips[0][y*dw+x] = f4_scale(acc, 1.0f / accW);
      }
    }
  }

  {
    const int dw = r->DenTex1.width, dh = r->DenTex1.height;
    const float idw = 1.0f / (float) dw, idh = 1.0f / (float) dh;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; y++) {
      float v = ((float) y + 0.5f) * idh;
      for (int x = 0; x < dw; x++) r->DenTex1.mips[0][y*dw+x] = tex2D(&r->DenTex0, ((float)x+0.5f)*idw, v);
    }
  }

  memcpy(r->PreGITex.mips[0], r->CurTex.mips[0], (size_t) r->PreGITex.width * (size_t) r->PreGITex.height * sizeof(tgi_float4));
  for (int y = 0; y < r->PreDepTex.height; y++)
    for (int x = 0; x < r->PreDepTex.width; x++)
      r->PreDepTex.mips[0][y*r->PreDepTex.width + x].r = GetDepth(r, ((float)x+0.5f)/(float)r->PreDepTex.width, ((float)y+0.5f)/(float)r->PreDepTex.height);

  {
    const int W = r->width, H = r->height;
    const bool want_dbg = r->cfg.debug_gi_view;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < H; y++) {
      float v = ((float) y + 0.5f) * r->inv_res.y; int row = y * W;
      for (int x = 0; x < W; x++) {
        int idx = row + x;
        tgi_float3 inp = r->backbuffer.mips[0][idx].rgb;
        float depth = r->depth_tex.mips[0][idx].r;
        if (depth >= 1.0f) {
          r->post_buf.mips[0][idx] = f4(inp.r, inp.g, inp.b, 1.0f);
          if (want_dbg) r->debug_gi.mips[0][idx] = f4(0.15f, 0.15f, 0.18f, 1.0f);
          continue;
        }
        tgi_float4 GI = tex2D(&r->DenTex1, ((float)x+0.5f)*r->inv_res.x, v);
        float lv = CalcFog(depth, 2.0f, fadeout);
        float AO = lerpf(1.0f, GI.a, 0.95f * ao_intensity);
        tgi_float3 gi_lin = f3_scale(IReinJ(GI.rgb, HDR_RED_GI), gi_intensity);
        if (want_dbg) {
          tgi_float3 dbg = f3_lerp(ReinJ(f3(AO*(0.05f+gi_lin.r), AO*(0.05f+gi_lin.g), AO*(0.05f+gi_lin.b)), HDR_RED_GI), f3(0.5f,0.5f,0.5f), lv);
          r->debug_gi.mips[0][idx] = f4(dbg.r, dbg.g, dbg.b, 1.0f);
        }
        tgi_float3 alb = r->gbuf_albedo.mips[0][idx].rgb;
        tgi_float3 il = IReinJ(inp, HDR_RED_GI);
        tgi_float3 out = f3_lerp(ReinJ(f3(AO*il.r + gi_lin.r*alb.r, AO*il.g + gi_lin.g*alb.g, AO*il.b + gi_lin.b*alb.b), HDR_RED_GI), inp, lv);
        r->post_buf.mips[0][idx] = f4(out.r, out.g, out.b, 1.0f);
      }
    }
  }
}

static inline tgi_float4 DUSample(const tgi_texture* t, float u, float v, tgi_float2 inv_res, float div) {
  float hpx = div * inv_res.x, hpy = div * inv_res.y;
#if TGI_HAVE_SIMD
  __m128 acc = _mm_setzero_ps();
  const __m128 w03125 = _mm_set1_ps(0.03125f), w0625 = _mm_set1_ps(0.0625f), w125 = _mm_set1_ps(0.125f);
  tgi_float4 s;
  s=tex2D(t,u-hpx,v+hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w03125));
  s=tex2D(t,u,    v+hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w0625));
  s=tex2D(t,u+hpx,v+hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w03125));
  s=tex2D(t,u-hpx,v    ); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w0625));
  s=tex2D(t,u,    v    ); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w125));
  s=tex2D(t,u+hpx,v    ); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w0625));
  s=tex2D(t,u-hpx,v-hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w03125));
  s=tex2D(t,u,    v-hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w0625));
  s=tex2D(t,u+hpx,v-hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w03125));
  s=tex2D(t,u+0.5f*hpx,v+0.5f*hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w125));
  s=tex2D(t,u+0.5f*hpx,v-0.5f*hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w125));
  s=tex2D(t,u-0.5f*hpx,v+0.5f*hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w125));
  s=tex2D(t,u-0.5f*hpx,v-0.5f*hpy); acc=_mm_add_ps(acc,_mm_mul_ps(_mm_loadu_ps(s.v),w125));
  tgi_float4 out; _mm_storeu_ps(out.v, acc); return out;
#else
  tgi_float4 acc = f4(0,0,0,0);
  acc=f4_add(acc,f4_scale(tex2D(t,u-hpx,v+hpy),0.03125f)); acc=f4_add(acc,f4_scale(tex2D(t,u,v+hpy),0.0625f)); acc=f4_add(acc,f4_scale(tex2D(t,u+hpx,v+hpy),0.03125f));
  acc=f4_add(acc,f4_scale(tex2D(t,u-hpx,v),0.0625f));      acc=f4_add(acc,f4_scale(tex2D(t,u,v),0.125f));      acc=f4_add(acc,f4_scale(tex2D(t,u+hpx,v),0.0625f));
  acc=f4_add(acc,f4_scale(tex2D(t,u-hpx,v-hpy),0.03125f)); acc=f4_add(acc,f4_scale(tex2D(t,u,v-hpy),0.0625f)); acc=f4_add(acc,f4_scale(tex2D(t,u+hpx,v-hpy),0.03125f));
  acc=f4_add(acc,f4_scale(tex2D(t,u+0.5f*hpx,v+0.5f*hpy),0.125f)); acc=f4_add(acc,f4_scale(tex2D(t,u+0.5f*hpx,v-0.5f*hpy),0.125f));
  acc=f4_add(acc,f4_scale(tex2D(t,u-0.5f*hpx,v+0.5f*hpy),0.125f)); acc=f4_add(acc,f4_scale(tex2D(t,u-0.5f*hpx,v-0.5f*hpy),0.125f));
  return acc;
#endif
}

static void pass_xenon_bloom(tgi_renderer* r, const tgi_texture* src, tgi_texture* dst, float intensity) {
  const float hdrp = 1.0f + 1.0f / expf(5.0f);
  static const float coefs[6] = { 0.30f, 0.16f, 0.15f, 0.13f, 0.10f, 0.06f };
  const int bw = r->BloomLight.width, bh = r->BloomLight.height;
  const float ibw = 1.0f / (float) bw, ibh = 1.0f / (float) bh;
  tgi_float2 binv = f2(ibw, ibh);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < bh; y++) {
    float v = ((float) y + 0.5f) * ibh;
    for (int x = 0; x < bw; x++) {
      tgi_float3 c = tex2D(src, ((float) x + 0.5f) * ibw, v).rgb, c2 = f3_mul(c, c);
      float inl = GetLuminance(c2) / (0.0001f + (c2.r + c2.g + c2.b) * (1.0f / 3.0f));
      c = f3_scale(IReinJ(c, hdrp), 1.0f / (inl + 0.001f));
      r->BloomLight.mips[0][y*bw+x] = f4(c.r, c.g, c.b, 1.0f);
    }
  }
  for (int lvl = 0; lvl < 5; lvl++) {
    const tgi_texture* in = (lvl == 0) ? &r->BloomLight : &r->BloomDown[lvl - 1];
    tgi_texture* out = &r->BloomDown[lvl];
    float div = (float) (2 << lvl), iow = 1.0f / (float) out->width, ioh = 1.0f / (float) out->height;
    for (int y = 0; y < out->height; y++)
      for (int x = 0; x < out->width; x++) {
        tgi_float4 s = DUSample(in, ((float)x+0.5f)*iow, ((float)y+0.5f)*ioh, binv, div);
        out->mips[0][y*out->width+x] = (lvl == 4) ? f4_scale(s, coefs[5]) : s;
      }
  }
  for (int lvl = 4; lvl >= 0; lvl--) {
    const tgi_texture* base = (lvl == 0) ? &r->BloomLight : &r->BloomDown[lvl - 1];
    const tgi_texture* prev = (lvl == 4) ? &r->BloomDown[4] : &r->BloomUp[lvl + 1];
    tgi_texture* out = &r->BloomUp[lvl];
    float div = (float) (2 << lvl), iow = 1.0f / (float) out->width, ioh = 1.0f / (float) out->height;
    for (int y = 0; y < out->height; y++)
      for (int x = 0; x < out->width; x++) {
        float u = ((float)x+0.5f)*iow, v = ((float)y+0.5f)*ioh;
        out->mips[0][y*out->width+x] = f4_add(f4_scale(tex2D(base, u, v), coefs[lvl+1]), DUSample(prev, u, v, binv, div));
      }
  }
  const int W = r->width, H = r->height;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < H; y++) {
    float vy = (float) y + 0.5f, v = vy * r->inv_res.y; int row = y * W;
    for (int x = 0; x < W; x++) {
      float vx = (float) x + 0.5f, u = vx * r->inv_res.x; int idx = row + x;
      tgi_float3 input = IReinJ(src->mips[0][idx].rgb, hdrp);
      tgi_float4 bl = f4_add(f4_scale(tex2D(&r->BloomLight, u, v), coefs[0]), tex2D(&r->BloomUp[0], u, v));
      tgi_float3 res = ReinJ(f3_lerp(input, f3_scale(bl.rgb, 1.0f / 1.64581f), 0.5f * intensity), hdrp);
      float d = (IGN(vx, vy) - 0.5f) * (1.0f / 256.0f);
      dst->mips[0][idx] = f4(satf(res.r + d), satf(res.g + d), satf(res.b + d), 1.0f);
    }
  }
}

static void pass_zen_sharpen(tgi_renderer* r, const tgi_texture* src, tgi_texture* dst, float intensity, float dehalo) {
  const int W = r->width, H = r->height; const float k = exp2f(2.0f + 6.0f * dehalo);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < W * H; i++) r->SharpLum.mips[0][i].x = GetLuminance(src->mips[0][i].rgb);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < H; y++) {
    int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1, row = y * W;
    for (int x = 0; x < W; x++) {
      int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1, idx = row + x;
      tgi_float3 rgb = src->mips[0][idx].rgb;
      float lc = r->SharpLum.mips[0][idx].x;
      float ln = r->SharpLum.mips[0][ym*W+x].x + r->SharpLum.mips[0][yp*W+x].x + r->SharpLum.mips[0][row+xm].x + r->SharpLum.mips[0][row+xp].x;
      float lap = (4.0f * lc - ln) * 0.25f;
      float delta = intensity * lap * fast_expf(-k * lap * lap);
      dst->mips[0][idx] = f4(satf(rgb.r + delta), satf(rgb.g + delta), satf(rgb.b + delta), 1.0f);
    }
  }
}

void tgi_execute_post_pipeline(tgi_renderer* r) {
  // Flush any queued 32x32 tile-binned triangles before post-processing!
  if (r->tri_count > 0) tgi_flush_tiles(r);

  if (r->cfg.enable_gi) pass_turbo_gi(r);
  else memcpy(r->post_buf.mips[0], r->backbuffer.mips[0], (size_t) r->width * (size_t) r->height * sizeof(tgi_float4));

  if (r->cfg.enable_bloom && r->cfg.bloom_intensity > 1e-4f) {
    pass_xenon_bloom(r, &r->post_buf, &r->backbuffer, r->cfg.bloom_intensity);
    if (r->cfg.enable_sharpen && r->cfg.sharpen_intensity > 1e-4f)
      pass_zen_sharpen(r, &r->backbuffer, &r->post_buf, r->cfg.sharpen_intensity, r->cfg.sharpen_dehalo);
    else memcpy(r->post_buf.mips[0], r->backbuffer.mips[0], (size_t) r->width * (size_t) r->height * sizeof(tgi_float4));
  } else if (r->cfg.enable_sharpen && r->cfg.sharpen_intensity > 1e-4f) {
    pass_zen_sharpen(r, &r->post_buf, &r->backbuffer, r->cfg.sharpen_intensity, r->cfg.sharpen_dehalo);
    memcpy(r->post_buf.mips[0], r->backbuffer.mips[0], (size_t) r->width * (size_t) r->height * sizeof(tgi_float4));
  }
  r->frame_count++;
}

void tgi_render_cornell_box(tgi_renderer* r) {
  // Analytical Cornell box stub retained for gpu_turbogi benchmark compatibility
  tgi_clear(r, 0.04f, 0.04f, 0.05f, 1.0f);
}

void tgi_copy_to_rgba8(const tgi_renderer* r, uint8_t* dst, bool debug_gi) {
  const tgi_texture* src = (debug_gi && r->cfg.enable_gi) ? &r->debug_gi : &r->post_buf;
  const int n = r->width * r->height;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < n; i++) {
    tgi_float4 c = src->mips[0][i];
    dst[i*4+0]=(uint8_t)(satf(c.r)*255.f+0.5f); dst[i*4+1]=(uint8_t)(satf(c.g)*255.f+0.5f);
    dst[i*4+2]=(uint8_t)(satf(c.b)*255.f+0.5f); dst[i*4+3]=255u;
  }
}

void tgi_copy_to_bgra8(const tgi_renderer* r, uint8_t* dst, bool debug_gi) {
  const tgi_texture* src = (debug_gi && r->cfg.enable_gi) ? &r->debug_gi : &r->post_buf;
  const int n = r->width * r->height;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < n; i++) {
    tgi_float4 c = src->mips[0][i];
    dst[i*4+0]=(uint8_t)(satf(c.b)*255.f+0.5f); dst[i*4+1]=(uint8_t)(satf(c.g)*255.f+0.5f);
    dst[i*4+2]=(uint8_t)(satf(c.r)*255.f+0.5f); dst[i*4+3]=255u;
  }
}

bool tgi_save_ppm(const char* path, const tgi_texture* t) {
  FILE* fp = fopen(path, "wb");
  if (!fp) return false;
  fprintf(fp, "P6\n%d %d\n255\n", t->width, t->height);
  size_t n = (size_t) t->width * (size_t) t->height;
  uint8_t* buf = (uint8_t*) malloc(n * 3);
  if (!buf) { fclose(fp); return false; }
  for (size_t i = 0; i < n; i++) {
    tgi_float4 c = t->mips[0][i];
    buf[i*3+0]=(uint8_t)(satf(c.r)*255.f+0.5f); buf[i*3+1]=(uint8_t)(satf(c.g)*255.f+0.5f); buf[i*3+2]=(uint8_t)(satf(c.b)*255.f+0.5f);
  }
  fwrite(buf, 1, n * 3, fp);
  free(buf); fclose(fp);
  return true;
}
