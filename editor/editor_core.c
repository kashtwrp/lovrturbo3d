// editor_core.c — Full Game Engine Core (Tiny ECS + Box3D + Tile-PBR/TurboGI + Hot-Reload C Scripting + Play Mode)
#define LOVR_ECS_IMPLEMENTATION
#include "editor_core.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double editor_now_ms(void) {
  static LARGE_INTEGER freq = {0};
  if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (double) now.QuadPart * 1000.0 / (double) freq.QuadPart;
}
#else
#include <time.h>
static double editor_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}
#endif

#define DEG2RAD 0.017453292519943295f
#define RAD2DEG 57.29577951308232f

// ============================================================================
// Math & Quaternion Helpers
// ============================================================================

static void vec3_norm(float v[3]) {
  float l = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  if (l > 1e-8f) { v[0] /= l; v[1] /= l; v[2] /= l; }
}
static void vec3_cross(const float a[3], const float b[3], float out[3]) {
  out[0] = a[1]*b[2] - a[2]*b[1]; out[1] = a[2]*b[0] - a[0]*b[2]; out[2] = a[0]*b[1] - a[1]*b[0];
}
static float vec3_dot(const float a[3], const float b[3]) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

void editor_euler_to_quat(const float e[3], float q[4]) {
  float cx = cosf(e[0]*DEG2RAD*0.5f), sx = sinf(e[0]*DEG2RAD*0.5f);
  float cy = cosf(e[1]*DEG2RAD*0.5f), sy = sinf(e[1]*DEG2RAD*0.5f);
  float cz = cosf(e[2]*DEG2RAD*0.5f), sz = sinf(e[2]*DEG2RAD*0.5f);
  q[0] = sx*cy*cz - cx*sy*sz; q[1] = cx*sy*cz + sx*cy*sz;
  q[2] = cx*cy*sz - sx*sy*cz; q[3] = cx*cy*cz + sx*sy*sz;
}

void editor_quat_to_euler(const float q[4], float e[3]) {
  float x = q[0], y = q[1], z = q[2], w = q[3];
  e[0] = atan2f(2.f*(w*x + y*z), 1.f - 2.f*(x*x + y*y)) * RAD2DEG;
  float sp = 2.f*(w*y - z*x);
  e[1] = (fabsf(sp) >= 1.f) ? copysignf(90.f, sp) : (asinf(sp) * RAD2DEG);
  e[2] = atan2f(2.f*(w*z + x*y), 1.f - 2.f*(y*y + z*z)) * RAD2DEG;
}

static void mat4_from_pose(const float pos[3], const float q[4], float m[16]) {
  float x=q[0], y=q[1], z=q[2], w=q[3];
  float xx=x*x, yy=y*y, zz=z*z, xy=x*y, xz=x*z, yz=y*z, wx=w*x, wy=w*y, wz=w*z;
  m[0]=1-2*(yy+zz); m[1]=2*(xy+wz);   m[2]=2*(xz-wy);   m[3]=0;
  m[4]=2*(xy-wz);   m[5]=1-2*(xx+zz); m[6]=2*(yz+wx);   m[7]=0;
  m[8]=2*(xz+wy);   m[9]=2*(yz-wx);   m[10]=1-2*(xx+yy);m[11]=0;
  m[12]=pos[0];     m[13]=pos[1];     m[14]=pos[2];     m[15]=1;
}

static void mat4_perspective(float fov_deg, float aspect, float zn, float zf, float m[16]) {
  memset(m, 0, 16 * sizeof(float));
  float f = 1.0f / tanf(0.5f * DEG2RAD * fov_deg);
  m[0] = f / (aspect > 0.01f ? aspect : 1.0f); m[5] = f;
  m[10] = (zf + zn) / (zn - zf); m[11] = -1.0f; m[14] = (2.0f * zf * zn) / (zn - zf);
}

static void camera_get_eye(const EditorCamera* cam, float eye[3]) {
  float cp = cosf(cam->pitch), sp = sinf(cam->pitch), cy = cosf(cam->yaw), sy = sinf(cam->yaw);
  eye[0] = cam->target[0] + cam->distance * cp * sy;
  eye[1] = cam->target[1] + cam->distance * sp;
  eye[2] = cam->target[2] + cam->distance * cp * cy;
}

static void mat4_lookat(const float eye[3], const float target[3], float m[16]) {
  float f[3] = { target[0]-eye[0], target[1]-eye[1], target[2]-eye[2] }; vec3_norm(f);
  float up[3] = { 0, 1, 0 }, s[3], u[3];
  vec3_cross(f, up, s); vec3_norm(s); vec3_cross(s, f, u);
  m[0]=s[0]; m[1]=u[0]; m[2]=-f[0]; m[3]=0;
  m[4]=s[1]; m[5]=u[1]; m[6]=-f[1]; m[7]=0;
  m[8]=s[2]; m[9]=u[2]; m[10]=-f[2]; m[11]=0;
  m[12]=-vec3_dot(s,eye); m[13]=-vec3_dot(u,eye); m[14]=vec3_dot(f,eye); m[15]=1;
}

static void mul_mat4_point(const float m[16], const float p[3], float out[3]) {
  out[0]=m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12];
  out[1]=m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13];
  out[2]=m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14];
}

static bool project_world_to_screen(const EditorState* ed, const float view[16], const float proj[16],
                                    const float wp[3], float* sx, float* sy) {
  float vp[3]; mul_mat4_point(view, wp, vp);
  if (vp[2] >= -0.1f) return false;
  float cx = proj[0]*vp[0] + proj[4]*vp[1] + proj[8]*vp[2]  + proj[12];
  float cy = proj[1]*vp[0] + proj[5]*vp[1] + proj[9]*vp[2]  + proj[13];
  float cw = proj[3]*vp[0] + proj[7]*vp[1] + proj[11]*vp[2] + proj[15];
  if (cw <= 1e-4f) return false;
  *sx = (cx / cw + 1.0f) * 0.5f * (float) ed->vp_width;
  *sy = (1.0f - cy / cw) * 0.5f * (float) ed->vp_height;
  return true;
}

// ============================================================================
// EngineAPI Implementation (Exposed to Hot-Reloaded C17 Gameplay Scripts)
// ============================================================================

static float api_get_time(EngineAPI* api) { return ((EditorState*) api->ctx)->play_time; }
static float api_get_dt(EngineAPI* api)   { return ((EditorState*) api->ctx)->last_dt; }

static bool api_is_key_down(EngineAPI* api, EngineKey k) {
  EditorState* ed = (EditorState*) api->ctx;
  return (k < EKEY_COUNT) ? ed->keys_down[k] : false;
}
static bool api_was_key_pressed(EngineAPI* api, EngineKey k) {
  EditorState* ed = (EditorState*) api->ctx;
  return (k < EKEY_COUNT) ? (ed->keys_down[k] && !ed->keys_prev[k]) : false;
}
static void api_get_mouse_delta(EngineAPI* api, float* dx, float* dy) {
  EditorState* ed = (EditorState*) api->ctx;
  if (dx) *dx = ed->mouse_dx;
  if (dy) *dy = ed->mouse_dy;
}

static bool api_get_pos(EngineAPI* api, uint32_t e, float out[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  if (!xf) return false;
  memcpy(out, xf->pos, 3 * sizeof(float));
  return true;
}
static void api_set_pos(EngineAPI* api, uint32_t e, const float pos[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  if (!xf) return;
  memcpy(xf->pos, pos, 3 * sizeof(float));
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb && rb->collider && !lovrColliderIsDestroyed(rb->collider)) {
    float p[3] = { pos[0], pos[1], pos[2] };
    lovrColliderSetPosition(rb->collider, p);
  }
}
static bool api_get_rot(EngineAPI* api, uint32_t e, float out[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  if (!xf) return false;
  memcpy(out, xf->eulerDeg, 3 * sizeof(float));
  return true;
}
static void api_set_rot(EngineAPI* api, uint32_t e, const float deg[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  if (!xf) return;
  memcpy(xf->eulerDeg, deg, 3 * sizeof(float));
  editor_euler_to_quat(xf->eulerDeg, xf->rot);
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb && rb->collider && !lovrColliderIsDestroyed(rb->collider)) {
    lovrColliderSetOrientation(rb->collider, xf->rot);
  }
}

static void api_apply_force(EngineAPI* api, uint32_t e, const float f[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb && rb->collider) { float v[3]={f[0],f[1],f[2]}; lovrColliderApplyForce(rb->collider, v); }
}
static void api_apply_impulse(EngineAPI* api, uint32_t e, const float imp[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb && rb->collider) { float v[3]={imp[0],imp[1],imp[2]}; lovrColliderApplyLinearImpulse(rb->collider, v); }
}
static void api_set_vel(EngineAPI* api, uint32_t e, const float vel[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb && rb->collider) { float v[3]={vel[0],vel[1],vel[2]}; lovrColliderSetLinearVelocity(rb->collider, v); }
}
static bool api_get_vel(EngineAPI* api, uint32_t e, float out[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (!rb || !rb->collider) return false;
  lovrColliderGetLinearVelocity(rb->collider, out);
  return true;
}

typedef struct { uint32_t hit_ent; float best_t; float hit_pos[3]; } ScriptRayCtx;
static float on_script_ray(void* ud, CastResult* hit) {
  ScriptRayCtx* ctx = (ScriptRayCtx*) ud;
  if (hit->depth < ctx->best_t && hit->collider) {
    ctx->best_t = hit->depth;
    ctx->hit_ent = (uint32_t) lovrColliderGetUserData(hit->collider);
    memcpy(ctx->hit_pos, hit->position, 3 * sizeof(float));
  }
  return hit->depth;
}
static uint32_t api_raycast(EngineAPI* api, const float origin[3], const float dir[3], float max_dist, float out_hit[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  if (!ed->physics) return 0;
  float st[3] = { origin[0], origin[1], origin[2] };
  float en[3] = { origin[0] + dir[0]*max_dist, origin[1] + dir[1]*max_dist, origin[2] + dir[2]*max_dist };
  ScriptRayCtx ctx = { 0, 1.0f, {0,0,0} };
  lovrWorldRaycast(ed->physics, st, en, 0xFFFFFFFFu, on_script_ray, &ctx);
  if (ctx.hit_ent && out_hit) memcpy(out_hit, ctx.hit_pos, 3 * sizeof(float));
  return ctx.hit_ent;
}

static uint32_t api_find_entity(EngineAPI* api, const char* name) {
  EditorState* ed = (EditorState*) api->ctx;
  uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
  for (uint32_t i = 0; i < cnt; i++) {
    CompName* cn = (CompName*) ecs_get(ed->ecs, ents[i], ed->c_name);
    if (cn && strcmp(cn->name, name) == 0) return ents[i];
  }
  return 0;
}
static uint32_t api_spawn_box(EngineAPI* api, const char* name, const float pos[3], const float halfExt[3], const float alb[3], bool isStat) {
  EditorState* ed = (EditorState*) api->ctx;
  float z0[3] = {0,0,0};
  ecs_entity_t e = editor_spawn_prim(ed, name, PRIM_BOX, pos, halfExt, alb, z0, isStat);
  CompName* cn = (CompName*) ecs_get(ed->ecs, e, ed->c_name);
  if (cn && ed->playing) cn->runtimeSpawned = true;
  return e;
}
static uint32_t api_spawn_sphere(EngineAPI* api, const char* name, const float pos[3], float radius, const float alb[3], const float emi[3], bool isStat) {
  EditorState* ed = (EditorState*) api->ctx;
  float h[3] = { radius, radius, radius };
  ecs_entity_t e = editor_spawn_prim(ed, name, PRIM_SPHERE, pos, h, alb, emi, isStat);
  CompName* cn = (CompName*) ecs_get(ed->ecs, e, ed->c_name);
  if (cn && ed->playing) cn->runtimeSpawned = true;
  return e;
}
static void api_destroy_entity(EngineAPI* api, uint32_t e) { editor_delete_entity((EditorState*) api->ctx, e); }
static void api_set_color(EngineAPI* api, uint32_t e, const float alb[3], const float emi[3]) {
  EditorState* ed = (EditorState*) api->ctx;
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, e, ed->c_mesh);
  if (!rm) return;
  if (alb) memcpy(rm->albedo, alb, 3 * sizeof(float));
  if (emi) memcpy(rm->emissive, emi, 3 * sizeof(float));
}
static void api_set_cam_follow(EngineAPI* api, const float target[3], float yaw, float pitch, float dist) {
  EditorState* ed = (EditorState*) api->ctx;
  memcpy(ed->play_cam.target, target, 3 * sizeof(float));
  ed->play_cam.yaw = yaw; ed->play_cam.pitch = pitch; ed->play_cam.distance = dist;
  ed->use_play_cam = true;
}
static void api_log_info(EngineAPI* api, const char* msg) {
  EditorState* ed = (EditorState*) api->ctx;
  snprintf(ed->console_msg, sizeof(ed->console_msg), "%s", msg ? msg : "");
  printf("%s\n", ed->console_msg);
}

static void init_script_api(EditorState* ed) {
  ed->script_api = (EngineAPI) {
    .ctx = ed,
    .get_time = api_get_time, .get_dt = api_get_dt,
    .is_key_down = api_is_key_down, .was_key_pressed = api_was_key_pressed, .get_mouse_delta = api_get_mouse_delta,
    .get_position = api_get_pos, .set_position = api_set_pos,
    .get_rotation_euler = api_get_rot, .set_rotation_euler = api_set_rot,
    .apply_force = api_apply_force, .apply_impulse = api_apply_impulse,
    .set_velocity = api_set_vel, .get_velocity = api_get_vel, .raycast = api_raycast,
    .find_entity = api_find_entity, .spawn_box = api_spawn_box, .spawn_sphere = api_spawn_sphere,
    .destroy_entity = api_destroy_entity, .set_color = api_set_color,
    .set_camera_follow = api_set_cam_follow, .log_info = api_log_info
  };
}

// ============================================================================
// ECS Systems: Physics + Tile-Binned PBR/TurboGI Renderer
// ============================================================================

static void sys_physics_sync(ecs_t* ecs, const ecs_entity_t* ents, uint32_t count, float dt, void* udata) {
  EditorState* ed = (EditorState*) udata;
  if (!ed->physics || dt <= 0.0f) return;

  double t0 = editor_now_ms();
  lovrWorldUpdate(ed->physics, dt);
  ed->last_physics_ms = editor_now_ms() - t0;

  for (uint32_t i = 0; i < count; i++) {
    CompTransform* xf = (CompTransform*) ecs_get(ecs, ents[i], ed->c_transform);
    CompRigidBody* rb = (CompRigidBody*) ecs_get(ecs, ents[i], ed->c_rigidbody);
    if (xf && rb && rb->collider && !lovrColliderIsDestroyed(rb->collider) && !rb->isStatic) {
      lovrColliderGetPose(rb->collider, xf->pos, xf->rot);
      editor_quat_to_euler(xf->rot, xf->eulerDeg);
    }
  }
  ed->dirty = true;
}

static void draw_editor_overlays(EditorState* ed, const float view[16], const float proj[16]) {
  if (ed->playing) return; // Hide editor grid & gizmos in Play Mode!

  if (ed->show_grid) {
    const float gy = -1.74f;
    const tgi_float3 gridCol = {{ 0.22f, 0.23f, 0.27f }};
    const tgi_float3 axisX   = {{ 0.72f, 0.22f, 0.22f }};
    const tgi_float3 axisZ   = {{ 0.22f, 0.42f, 0.78f }};
    for (int i = -10; i <= 10; i++) {
      float f = (float) i;
      tgi_draw_line_3d(&ed->renderer, (tgi_float3){{-10.f,gy,f-6.f}}, (tgi_float3){{10.f,gy,f-6.f}}, view, proj, (i==0)?axisX:gridCol, true, false);
      tgi_draw_line_3d(&ed->renderer, (tgi_float3){{f,gy,-16.f}}, (tgi_float3){{f,gy,4.f}}, view, proj, (i==0)?axisZ:gridCol, true, false);
    }
  }

  if (ed->show_colliders) {
    uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
    for (uint32_t i = 0; i < cnt; i++) {
      CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ents[i], ed->c_transform);
      CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, ents[i], ed->c_rigidbody);
      if (!xf || !rb) continue;
      float m[16]; mat4_from_pose(xf->pos, xf->rot, m);
      tgi_draw_box_wireframe(&ed->renderer, m, view, proj,
                             (tgi_float3){{xf->halfExt[0]+0.005f, xf->halfExt[1]+0.005f, xf->halfExt[2]+0.005f}},
                             rb->isStatic ? (tgi_float3){{0.2f,0.7f,0.45f}} : (tgi_float3){{0.3f,0.92f,0.4f}}, true);
    }
  }

  if (ecs_is_alive(ed->ecs, ed->selected)) {
    CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ed->selected, ed->c_transform);
    if (xf) {
      float m[16]; mat4_from_pose(xf->pos, xf->rot, m);
      tgi_draw_box_wireframe(&ed->renderer, m, view, proj,
                             (tgi_float3){{xf->halfExt[0]+0.015f, xf->halfExt[1]+0.015f, xf->halfExt[2]+0.015f}},
                             (tgi_float3){{0.35f, 0.68f, 1.0f}}, false);
      if (ed->show_gizmo) {
        float gLen = fmaxf(0.9f, ed->cam.distance * 0.16f);
        tgi_float3 o = {{ xf->pos[0], xf->pos[1], xf->pos[2] }};
        tgi_float3 cx = (ed->active_gizmo_axis==0)?(tgi_float3){{1,0.95f,0.3f}}:(tgi_float3){{0.95f,0.22f,0.22f}};
        tgi_float3 cy = (ed->active_gizmo_axis==1)?(tgi_float3){{1,0.95f,0.3f}}:(tgi_float3){{0.22f,0.92f,0.30f}};
        tgi_float3 cz = (ed->active_gizmo_axis==2)?(tgi_float3){{1,0.95f,0.3f}}:(tgi_float3){{0.24f,0.54f,1.0f}};
        tgi_draw_line_3d(&ed->renderer, o, (tgi_float3){{o.x+gLen,o.y,o.z}}, view, proj, cx, false, true);
        tgi_draw_line_3d(&ed->renderer, o, (tgi_float3){{o.x,o.y+gLen,o.z}}, view, proj, cy, false, true);
        tgi_draw_line_3d(&ed->renderer, o, (tgi_float3){{o.x,o.y,o.z+gLen}}, view, proj, cz, false, true);
      }
    }
  }
}

static void sys_turbogi_render(ecs_t* ecs, const ecs_entity_t* ents, uint32_t count, float dt, void* udata) {
  (void) dt;
  EditorState* ed = (EditorState*) udata;
  double t0 = editor_now_ms();

  const EditorCamera* activeCam = (ed->playing && ed->use_play_cam) ? &ed->play_cam : &ed->cam;
  float eye[3], view[16], proj[16];
  camera_get_eye(activeCam, eye);
  mat4_lookat(eye, activeCam->target, view);
  float aspect = (float) ed->vp_width / (float) (ed->vp_height > 0 ? ed->vp_height : 1);
  mat4_perspective(activeCam->fov_deg, aspect, 0.1f, ed->renderer.far_plane, proj);

  tgi_clear(&ed->renderer, 0.08f, 0.085f, 0.10f, 1.0f);
  tgi_clear_lights(&ed->renderer);

  // Add subtle directional sun rim light in view space
  float sunW[3] = { 0.4f, 0.8f, 0.5f };
  float sunV[3] = {
    view[0]*sunW[0] + view[4]*sunW[1] + view[8]*sunW[2],
    view[1]*sunW[0] + view[5]*sunW[1] + view[9]*sunW[2],
    view[2]*sunW[0] + view[6]*sunW[1] + view[10]*sunW[2]
  };
  tgi_add_directional_light(&ed->renderer, (tgi_float3){{sunV[0],sunV[1],sunV[2]}}, (tgi_float3){{0.75f, 0.78f, 0.85f}});

  // Upload ECS point lights
  ecs_entity_t lents[TURBOGI_MAX_LIGHTS];
  uint32_t lc = ecs_query(ecs, ecs_bit(ed->c_transform) | ecs_bit(ed->c_light), 0, lents, TURBOGI_MAX_LIGHTS - 1);
  for (uint32_t i = 0; i < lc; i++) {
    CompTransform* xf = (CompTransform*) ecs_get(ecs, lents[i], ed->c_transform);
    CompLight* lt = (CompLight*) ecs_get(ecs, lents[i], ed->c_light);
    float vp[3]; mul_mat4_point(view, xf->pos, vp);
    tgi_add_light(&ed->renderer, (tgi_float3){{vp[0],vp[1],vp[2]}}, (tgi_float3){{lt->color[0],lt->color[1],lt->color[2]}}, lt->radius);
  }

  // Queue all visible meshes for single-pass 32x32 tile-binned PBR rasterization
  for (uint32_t i = 0; i < count; i++) {
    CompTransform* xf = (CompTransform*) ecs_get(ecs, ents[i], ed->c_transform);
    CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ecs, ents[i], ed->c_mesh);
    if (!xf || !rm || !rm->visible) continue;
    float model[16]; mat4_from_pose(xf->pos, xf->rot, model);
    tgi_material mat = {
      .albedo = {{rm->albedo[0], rm->albedo[1], rm->albedo[2]}},
      .emissive = {{rm->emissive[0], rm->emissive[1], rm->emissive[2]}},
      .metallic = rm->metallic,
      .roughness = rm->roughness
    };
    if (rm->prim == PRIM_SPHERE) tgi_draw_sphere_pbr(&ed->renderer, model, view, proj, xf->halfExt[0], mat);
    else tgi_draw_box_pbr(&ed->renderer, model, view, proj, (tgi_float3){{xf->halfExt[0], xf->halfExt[1], xf->halfExt[2]}}, mat);
  }

  // Flush 32x32 tile-binned PBR pass + optional decoupled low-res TurboGI/Bloom/Sharpen
  tgi_execute_post_pipeline(&ed->renderer);
  draw_editor_overlays(ed, view, proj);
  tgi_copy_to_bgra8(&ed->renderer, ed->bgra_fb, ed->renderer.cfg.debug_gi_view);

  ed->last_render_ms = editor_now_ms() - t0;
  ed->frame_index++;
}

// ============================================================================
// Lifecycle, C Script Attachment & Scene Presets
// ============================================================================

static void rebuild_physics_world(EditorState* ed) {
  if (ed->physics) { lovrWorldDestroy(ed->physics); ed->physics = NULL; }
  WorldInfo wi = {
    .maxColliders = 2048, .allowSleep = true, .linearDamping = 0.05f, .angularDamping = 0.05f,
    .velocitySteps = 8, .restitutionThreshold = 1.0f,
    .tags = { "static", "dynamic" }, .staticTagMask = (1u << 0), .tagCount = 2
  };
  ed->physics = lovrWorldCreate(&wi);
  if (ed->physics) { float g[3] = { 0, ed->gravity_y, 0 }; lovrWorldSetGravity(ed->physics, g); }
}

void editor_mark_dirty(EditorState* ed) { ed->dirty = true; }

void editor_set_render_mode(EditorState* ed, EditorRenderMode mode) {
  ed->render_mode = mode;
  ed->renderer.cfg.enable_gi      = (mode == RENDER_MODE_TURBOGI || mode == RENDER_MODE_GI_DEBUG);
  ed->renderer.cfg.enable_bloom   = (mode == RENDER_MODE_TURBOGI);
  ed->renderer.cfg.enable_sharpen = (mode == RENDER_MODE_TURBOGI);
  ed->renderer.cfg.debug_gi_view  = (mode == RENDER_MODE_GI_DEBUG);
  ed->renderer.cfg.wireframe_mode = (mode == RENDER_MODE_WIREFRAME);
  ed->renderer.frame_count = 0;
  ed->dirty = true;
}

bool editor_init(EditorState* ed, int vp_width, int vp_height) {
  memset(ed, 0, sizeof(*ed));
  if (!lovrPhysicsInit(NULL)) return false;

  ed->ecs = ecs_new(ECS_MAX_ENTITIES);
  if (!ed->ecs) return false;

  ed->c_name      = ecs_register_component(ed->ecs, sizeof(CompName));
  ed->c_transform = ecs_register_component(ed->ecs, sizeof(CompTransform));
  ed->c_mesh      = ecs_register_component(ed->ecs, sizeof(CompRenderMesh));
  ed->c_rigidbody = ecs_register_component(ed->ecs, sizeof(CompRigidBody));
  ed->c_light     = ecs_register_component(ed->ecs, sizeof(CompLight));
  ed->c_script    = ecs_register_component(ed->ecs, sizeof(CompScript));

  ed->s_physics = ecs_register_system(ed->ecs, ecs_bit(ed->c_transform) | ecs_bit(ed->c_rigidbody), 0, sys_physics_sync, ed);
  ed->s_render  = ecs_register_system(ed->ecs, ecs_bit(ed->c_transform) | ecs_bit(ed->c_mesh), 0, sys_turbogi_render, ed);

  cscript_init(&ed->scripts, "src/core");
  init_script_api(ed);

  ed->vp_width  = vp_width  > 128 ? vp_width  : 960;
  ed->vp_height = vp_height > 128 ? vp_height : 640;
  tgi_config tcfg = tgi_default_config();
  tgi_init(&ed->renderer, ed->vp_width, ed->vp_height, &tcfg);
  ed->bgra_fb = (uint8_t*) calloc((size_t) ed->vp_width * (size_t) ed->vp_height * 4u, 1);

  ed->cam = (EditorCamera) { .target = { 0.0f, 0.2f, -5.8f }, .yaw = 0.0f, .pitch = 0.18f, .distance = 6.8f, .fov_deg = 70.0f };
  ed->play_cam = ed->cam;
  ed->show_grid = true; ed->show_gizmo = true; ed->snap_step = 0.25f; ed->gravity_y = -9.81f; ed->active_gizmo_axis = -1;

  editor_set_render_mode(ed, RENDER_MODE_EDIT_LIT);
  rebuild_physics_world(ed);
  editor_load_default_scene(ed);
  snprintf(ed->console_msg, sizeof(ed->console_msg), "Engine ready (Edit Mode). Press Play to run C scripts + Box3D.");
  return true;
}

void editor_destroy(EditorState* ed) {
  cscript_destroy(&ed->scripts);
  if (ed->physics) { lovrWorldDestroy(ed->physics); ed->physics = NULL; }
  if (ed->ecs) { ecs_free(ed->ecs); ed->ecs = NULL; }
  tgi_destroy(&ed->renderer);
  free(ed->bgra_fb); ed->bgra_fb = NULL;
  lovrPhysicsDestroy();
}

bool editor_resize_viewport(EditorState* ed, int vp_width, int vp_height) {
  if (vp_width < 128) vp_width = 128;
  if (vp_height < 128) vp_height = 128;
  if (vp_width == ed->vp_width && vp_height == ed->vp_height) return true;
  ed->vp_width = vp_width; ed->vp_height = vp_height;
  tgi_resize(&ed->renderer, vp_width, vp_height);
  free(ed->bgra_fb);
  ed->bgra_fb = (uint8_t*) calloc((size_t) vp_width * (size_t) vp_height * 4u, 1);
  ed->dirty = true;
  return ed->bgra_fb != NULL;
}

static void attach_physics_for_entity(EditorState* ed, ecs_entity_t e) {
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, e, ed->c_mesh);
  if (!xf || !rb || !ed->physics) return;

  if (rb->collider && !lovrColliderIsDestroyed(rb->collider)) {
    lovrColliderDestruct(rb->collider); lovrRelease(rb->collider, lovrColliderDestroy); rb->collider = NULL;
  }
  if (rb->shape) { lovrRelease(rb->shape, lovrShapeDestroy); rb->shape = NULL; }

  if (rm && rm->prim == PRIM_SPHERE) rb->shape = lovrSphereShapeCreate(fmaxf(xf->halfExt[0], 0.05f));
  else { float d[3] = { xf->halfExt[0]*2.f, xf->halfExt[1]*2.f, xf->halfExt[2]*2.f }; rb->shape = lovrBoxShapeCreate(d); }

  rb->collider = lovrColliderCreate(ed->physics, xf->pos, rb->shape);
  if (rb->collider) {
    lovrColliderSetOrientation(rb->collider, xf->rot);
    lovrColliderSetTag(rb->collider, rb->isStatic ? "static" : "dynamic");
    lovrColliderSetFriction(rb->collider, rb->friction);
    lovrColliderSetRestitution(rb->collider, rb->restitution);
    lovrColliderSetGravityScale(rb->collider, rb->gravityScale);
    lovrColliderSetUserData(rb->collider, (uintptr_t) e);
  }
}

void editor_sync_entity_to_physics(EditorState* ed, ecs_entity_t e) {
  if (!ecs_is_alive(ed->ecs, e)) return;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  if (xf) {
    editor_euler_to_quat(xf->eulerDeg, xf->rot);
    if (!ed->playing) {
      memcpy(xf->savedPos, xf->pos, sizeof(xf->pos));
      memcpy(xf->savedRot, xf->rot, sizeof(xf->rot));
      memcpy(xf->savedEuler, xf->eulerDeg, sizeof(xf->eulerDeg));
    }
  }
  if (ecs_has(ed->ecs, e, ed->c_rigidbody)) attach_physics_for_entity(ed, e);
  ed->dirty = true;
}

bool editor_attach_script(EditorState* ed, ecs_entity_t e, const char* scriptName) {
  if (!ecs_is_alive(ed->ecs, e)) return false;
  if (!scriptName || !scriptName[0]) { ecs_remove(ed->ecs, e, ed->c_script); return true; }
  int modIdx = cscript_load_or_reload(&ed->scripts, scriptName);
  if (modIdx < 0) {
    snprintf(ed->console_msg, sizeof(ed->console_msg), "%.255s", ed->scripts.last_log);
    return false;
  }
  CompScript cs = { .moduleIdx = modIdx, .started = false };
  snprintf(cs.scriptName, sizeof(cs.scriptName), "%s", scriptName);
  ecs_add(ed->ecs, e, ed->c_script, &cs);
  snprintf(ed->console_msg, sizeof(ed->console_msg), "Attached C script '%s'", scriptName);
  return true;
}

void editor_reload_all_scripts(EditorState* ed) {
  cscript_reload_all(&ed->scripts);
  snprintf(ed->console_msg, sizeof(ed->console_msg), "%.255s", ed->scripts.last_log[0] ? ed->scripts.last_log : "Scripts reloaded.");
}

void editor_set_key(EditorState* ed, EngineKey key, bool down) {
  if (key < EKEY_COUNT) ed->keys_down[key] = down;
}

ecs_entity_t editor_spawn_prim(EditorState* ed, const char* name, EditorPrimType prim,
                               const float pos[3], const float halfExt[3],
                               const float albedo[3], const float emissive[3], bool isStatic) {
  ecs_entity_t e = ecs_create(ed->ecs);
  if (e == ECS_INVALID_ENTITY) return ECS_INVALID_ENTITY;
  CompName cn = {0}; snprintf(cn.name, sizeof(cn.name), "%s", name ? name : "Entity");
  ecs_add(ed->ecs, e, ed->c_name, &cn);

  CompTransform xf = {0};
  memcpy(xf.pos, pos, 3*sizeof(float)); memcpy(xf.savedPos, pos, 3*sizeof(float));
  xf.rot[3] = 1.f; xf.savedRot[3] = 1.f;
  memcpy(xf.halfExt, halfExt, 3*sizeof(float));
  ecs_add(ed->ecs, e, ed->c_transform, &xf);

  CompRenderMesh rm = { .prim = prim, .metallic = (prim == PRIM_SPHERE) ? 0.35f : 0.12f, .roughness = (prim == PRIM_SPHERE) ? 0.25f : 0.45f, .visible = true };
  memcpy(rm.albedo, albedo, 3*sizeof(float));
  if (emissive) memcpy(rm.emissive, emissive, 3*sizeof(float));
  ecs_add(ed->ecs, e, ed->c_mesh, &rm);

  CompRigidBody rb = { .isStatic = isStatic, .friction = 0.4f, .restitution = 0.15f, .gravityScale = 1.0f };
  ecs_add(ed->ecs, e, ed->c_rigidbody, &rb);
  attach_physics_for_entity(ed, e);
  ed->dirty = true;
  return e;
}

ecs_entity_t editor_spawn_light(EditorState* ed, const char* name, const float pos[3], const float color[3], float radius) {
  ecs_entity_t e = ecs_create(ed->ecs);
  if (e == ECS_INVALID_ENTITY) return ECS_INVALID_ENTITY;
  CompName cn = {0}; snprintf(cn.name, sizeof(cn.name), "%s", name ? name : "PointLight");
  ecs_add(ed->ecs, e, ed->c_name, &cn);
  CompTransform xf = {0};
  memcpy(xf.pos, pos, 3*sizeof(float)); memcpy(xf.savedPos, pos, 3*sizeof(float));
  xf.rot[3] = 1.f; xf.savedRot[3] = 1.f;
  xf.halfExt[0] = 0.85f; xf.halfExt[1] = 0.06f; xf.halfExt[2] = 0.85f;
  ecs_add(ed->ecs, e, ed->c_transform, &xf);
  CompRenderMesh rm = { .prim = PRIM_BOX, .albedo = {1.f,0.96f,0.88f}, .emissive = {4.8f,4.4f,3.8f}, .metallic = 0.f, .roughness = 0.8f, .visible = true };
  ecs_add(ed->ecs, e, ed->c_mesh, &rm);
  CompLight lt = { .radius = radius }; memcpy(lt.color, color, 3*sizeof(float));
  ecs_add(ed->ecs, e, ed->c_light, &lt);
  ed->dirty = true;
  return e;
}

ecs_entity_t editor_duplicate_entity(EditorState* ed, ecs_entity_t src) {
  if (!ecs_is_alive(ed->ecs, src)) return ECS_INVALID_ENTITY;
  CompName* cn = (CompName*) ecs_get(ed->ecs, src, ed->c_name);
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, src, ed->c_transform);
  if (!xf) return ECS_INVALID_ENTITY;
  float np[3] = { xf->pos[0]+0.6f, xf->pos[1]+0.8f, xf->pos[2] };
  char nn[32]; snprintf(nn, sizeof(nn), "%.25s_Copy", cn ? cn->name : "Entity");
  if (ecs_has(ed->ecs, src, ed->c_light)) {
    CompLight* lt = (CompLight*) ecs_get(ed->ecs, src, ed->c_light);
    return editor_spawn_light(ed, nn, np, lt->color, lt->radius);
  }
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, src, ed->c_mesh);
  CompRigidBody* rb  = (CompRigidBody*) ecs_get(ed->ecs, src, ed->c_rigidbody);
  float da[3]={0.8f,0.8f,0.8f}, de[3]={0,0,0};
  return editor_spawn_prim(ed, nn, rm ? rm->prim : PRIM_BOX, np, xf->halfExt, rm ? rm->albedo : da, rm ? rm->emissive : de, rb ? rb->isStatic : false);
}

void editor_delete_entity(EditorState* ed, ecs_entity_t e) {
  if (!ecs_is_alive(ed->ecs, e)) return;
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (rb) {
    if (rb->collider && !lovrColliderIsDestroyed(rb->collider)) { lovrColliderDestruct(rb->collider); lovrRelease(rb->collider, lovrColliderDestroy); }
    if (rb->shape) lovrRelease(rb->shape, lovrShapeDestroy);
  }
  if (ed->selected == e) ed->selected = ECS_INVALID_ENTITY;
  ecs_destroy(ed->ecs, e);
  ed->dirty = true;
}

void editor_load_default_scene(EditorState* ed) {
  ed->playing = false; ed->use_play_cam = false; ed->selected = ECS_INVALID_ENTITY;
  ed->undo_count = ed->redo_count = 0;
  ecs_reset(ed->ecs); rebuild_physics_world(ed);

  const float z0[3] = { 0, 0, 0 };
  editor_spawn_prim(ed, "Floor",     PRIM_BOX, (float[3]){  0.0f,-2.0f,-6.0f}, (float[3]){4.5f,0.25f,4.5f}, (float[3]){0.70f,0.72f,0.75f}, z0, true);
  editor_spawn_prim(ed, "BackWall",  PRIM_BOX, (float[3]){  0.0f, 0.5f,-9.6f}, (float[3]){4.5f,2.75f,0.25f},(float[3]){0.74f,0.74f,0.76f}, z0, true);
  editor_spawn_prim(ed, "LeftWall",  PRIM_BOX, (float[3]){ -4.2f, 0.5f,-6.0f}, (float[3]){0.25f,2.75f,4.5f},(float[3]){0.82f,0.18f,0.16f}, z0, true);
  editor_spawn_prim(ed, "RightWall", PRIM_BOX, (float[3]){  4.2f, 0.5f,-6.0f}, (float[3]){0.25f,2.75f,4.5f},(float[3]){0.18f,0.78f,0.24f}, z0, true);
  ecs_entity_t lt = editor_spawn_light(ed, "CeilingLight", (float[3]){0.0f,2.6f,-5.8f}, (float[3]){26.f,24.f,20.f}, 1.2f);
  editor_attach_script(ed, lt, "bobbing_light");

  // Scripted Playable Hero + Spinner + Physics Props
  ecs_entity_t player = editor_spawn_prim(ed, "Player", PRIM_BOX, (float[3]){ -1.0f,-1.1f,-5.4f}, (float[3]){0.48f,0.48f,0.48f}, (float[3]){0.88f,0.24f,0.22f}, z0, false);
  editor_attach_script(ed, player, "player_controller");

  ecs_entity_t spin = editor_spawn_prim(ed, "Spinner", PRIM_BOX, (float[3]){ 1.1f,-0.8f,-6.4f}, (float[3]){0.85f,0.16f,0.30f}, (float[3]){0.22f,0.78f,0.36f}, z0, true);
  editor_attach_script(ed, spin, "spinner_platform");

  editor_spawn_prim(ed, "BlueCrate",  PRIM_BOX,    (float[3]){ 1.4f,-1.0f,-5.0f}, (float[3]){0.50f,0.50f,0.50f}, (float[3]){0.24f,0.48f,0.90f}, z0, false);
  editor_spawn_prim(ed, "GoldSphere", PRIM_SPHERE, (float[3]){ 0.0f, 1.2f,-6.2f}, (float[3]){0.48f,0.48f,0.48f}, (float[3]){0.96f,0.78f,0.22f}, z0, false);

  ed->selected = player;
  ed->has_saved_snapshot = true;
  ed->dirty = true;
}

void editor_load_tower_scene(EditorState* ed) {
  ed->playing = false; ed->use_play_cam = false; ed->selected = ECS_INVALID_ENTITY;
  ed->undo_count = ed->redo_count = 0;
  ecs_reset(ed->ecs); rebuild_physics_world(ed);

  const float z0[3] = { 0, 0, 0 };
  editor_spawn_prim(ed, "ArenaFloor", PRIM_BOX, (float[3]){0.f,-2.f,-6.f}, (float[3]){6.f,0.25f,6.f}, (float[3]){0.52f,0.54f,0.58f}, z0, true);
  editor_spawn_light(ed, "SunLight", (float[3]){2.5f,4.5f,-3.f}, (float[3]){34.f,31.f,27.f}, 1.5f);

  float pal[5][3] = {{0.86f,0.25f,0.22f},{0.92f,0.58f,0.18f},{0.88f,0.82f,0.22f},{0.24f,0.78f,0.36f},{0.24f,0.52f,0.90f}};
  int idx = 0;
  for (int row = 0; row < 5; row++) {
    int cols = 5 - row;
    for (int c = 0; c < cols; c++) {
      char nm[32]; snprintf(nm, sizeof(nm), "Block_%d", ++idx);
      float x = ((float)c - (float)(cols-1)*0.5f)*0.95f, y = -1.35f + (float)row*0.82f;
      ecs_entity_t e = editor_spawn_prim(ed, nm, PRIM_BOX, (float[3]){x,y,-6.f}, (float[3]){0.40f,0.40f,0.40f}, pal[row%5], z0, false);
      if (ed->selected == ECS_INVALID_ENTITY) ed->selected = e;
    }
  }
  ecs_entity_t ball = editor_spawn_prim(ed, "WreckingBall", PRIM_SPHERE, (float[3]){0.f,3.6f,-5.8f}, (float[3]){0.65f,0.65f,0.65f}, (float[3]){0.95f,0.30f,0.55f}, z0, false);
  editor_attach_script(ed, ball, "player_controller");
  ed->has_saved_snapshot = true;
  ed->dirty = true;
}

// ============================================================================
// Undo / Redo
// ============================================================================

static UndoEntry capture_undo(const EditorState* ed, ecs_entity_t e) {
  UndoEntry u = { .entity = e };
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, e, ed->c_mesh);
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
  if (xf) { memcpy(u.pos,xf->pos,sizeof(u.pos)); memcpy(u.eulerDeg,xf->eulerDeg,sizeof(u.eulerDeg)); memcpy(u.halfExt,xf->halfExt,sizeof(u.halfExt)); }
  if (rm) { memcpy(u.albedo,rm->albedo,sizeof(u.albedo)); memcpy(u.emissive,rm->emissive,sizeof(u.emissive)); u.metallic=rm->metallic; u.roughness=rm->roughness; }
  if (rb) { u.isStatic=rb->isStatic; u.friction=rb->friction; u.restitution=rb->restitution; }
  return u;
}
static void apply_undo_entry(EditorState* ed, const UndoEntry* u) {
  if (!ecs_is_alive(ed->ecs, u->entity)) return;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, u->entity, ed->c_transform);
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, u->entity, ed->c_mesh);
  CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, u->entity, ed->c_rigidbody);
  if (xf) { memcpy(xf->pos,u->pos,sizeof(u->pos)); memcpy(xf->eulerDeg,u->eulerDeg,sizeof(u->eulerDeg)); memcpy(xf->halfExt,u->halfExt,sizeof(u->halfExt)); }
  if (rm) { memcpy(rm->albedo,u->albedo,sizeof(u->albedo)); memcpy(rm->emissive,u->emissive,sizeof(u->emissive)); rm->metallic=u->metallic; rm->roughness=u->roughness; }
  if (rb) { rb->isStatic=u->isStatic; rb->friction=u->friction; rb->restitution=u->restitution; }
  ed->selected = u->entity;
  editor_sync_entity_to_physics(ed, u->entity);
}
void editor_push_undo(EditorState* ed, ecs_entity_t e) {
  if (!ecs_is_alive(ed->ecs, e)) return;
  if (ed->undo_count >= EDITOR_UNDO_MAX) { memmove(&ed->undo_stack[0], &ed->undo_stack[1], (EDITOR_UNDO_MAX-1)*sizeof(UndoEntry)); ed->undo_count = EDITOR_UNDO_MAX-1; }
  ed->undo_stack[ed->undo_count++] = capture_undo(ed, e);
  ed->redo_count = 0;
}
bool editor_undo(EditorState* ed) {
  if (ed->undo_count <= 0) return false;
  UndoEntry prev = ed->undo_stack[--ed->undo_count];
  if (ecs_is_alive(ed->ecs, prev.entity) && ed->redo_count < EDITOR_UNDO_MAX) ed->redo_stack[ed->redo_count++] = capture_undo(ed, prev.entity);
  apply_undo_entry(ed, &prev);
  return true;
}
bool editor_redo(EditorState* ed) {
  if (ed->redo_count <= 0) return false;
  UndoEntry next = ed->redo_stack[--ed->redo_count];
  if (ecs_is_alive(ed->ecs, next.entity) && ed->undo_count < EDITOR_UNDO_MAX) ed->undo_stack[ed->undo_count++] = capture_undo(ed, next.entity);
  apply_undo_entry(ed, &next);
  return true;
}

// ============================================================================
// Play Mode Runtime (C Scripts + Fixed-Step Box3D + Clean Stop/Restore)
// ============================================================================

void editor_play(EditorState* ed) {
  if (ed->playing) return;
  ed->play_time = 0.0f;
  ed->use_play_cam = false;
  ed->play_cam = ed->cam;

  uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
  for (uint32_t i = 0; i < cnt; i++) {
    CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ents[i], ed->c_transform);
    if (xf) {
      memcpy(xf->savedPos, xf->pos, sizeof(xf->pos));
      memcpy(xf->savedRot, xf->rot, sizeof(xf->rot));
      memcpy(xf->savedEuler, xf->eulerDeg, sizeof(xf->eulerDeg));
    }
    CompScript* cs = (CompScript*) ecs_get(ed->ecs, ents[i], ed->c_script);
    if (cs && cs->moduleIdx >= 0 && (uint32_t) cs->moduleIdx < ed->scripts.module_count) {
      CScriptModule* mod = &ed->scripts.modules[cs->moduleIdx];
      cs->started = true;
      if (mod->loaded && mod->on_start) mod->on_start(&ed->script_api, ents[i]);
    }
  }
  ed->has_saved_snapshot = true;
  ed->playing = true;
  ed->dirty = true;
}

void editor_pause(EditorState* ed) { ed->playing = false; ed->dirty = true; }

void editor_stop(EditorState* ed) {
  // Call on_stop on running scripts
  uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
  ecs_entity_t to_delete[256]; uint32_t del_cnt = 0;
  for (uint32_t i = 0; i < cnt; i++) {
    CompScript* cs = (CompScript*) ecs_get(ed->ecs, ents[i], ed->c_script);
    if (cs && cs->started && cs->moduleIdx >= 0 && (uint32_t) cs->moduleIdx < ed->scripts.module_count) {
      CScriptModule* mod = &ed->scripts.modules[cs->moduleIdx];
      if (mod->loaded && mod->on_stop) mod->on_stop(&ed->script_api, ents[i]);
      cs->started = false;
    }
    CompName* cn = (CompName*) ecs_get(ed->ecs, ents[i], ed->c_name);
    if (cn && cn->runtimeSpawned && del_cnt < 256) to_delete[del_cnt++] = ents[i];
  }
  for (uint32_t i = 0; i < del_cnt; i++) editor_delete_entity(ed, to_delete[i]);

  ed->use_play_cam = false;
  memset(ed->keys_down, 0, sizeof(ed->keys_down));
  memset(ed->keys_prev, 0, sizeof(ed->keys_prev));
  editor_reset_scene(ed);
}

void editor_step_once(EditorState* ed, float dt) {
  float step = dt > 0.0001f ? dt : (1.0f / 60.0f);
  ed->last_dt = step;
  ed->play_time += step;

  // Run C script on_fixed_update + Box3D physics + on_update
  ecs_entity_t scripted[256];
  uint32_t sc = ecs_query(ed->ecs, ecs_bit(ed->c_script), 0, scripted, 256);
  for (uint32_t i = 0; i < sc; i++) {
    CompScript* cs = (CompScript*) ecs_get(ed->ecs, scripted[i], ed->c_script);
    if (cs && cs->moduleIdx >= 0 && (uint32_t) cs->moduleIdx < ed->scripts.module_count) {
      CScriptModule* mod = &ed->scripts.modules[cs->moduleIdx];
      if (mod->loaded && mod->on_fixed_update) mod->on_fixed_update(&ed->script_api, scripted[i], step);
    }
  }

  ecs_run_system(ed->ecs, ed->s_physics, step);

  for (uint32_t i = 0; i < sc; i++) {
    if (!ecs_is_alive(ed->ecs, scripted[i])) continue;
    CompScript* cs = (CompScript*) ecs_get(ed->ecs, scripted[i], ed->c_script);
    if (cs && cs->moduleIdx >= 0 && (uint32_t) cs->moduleIdx < ed->scripts.module_count) {
      CScriptModule* mod = &ed->scripts.modules[cs->moduleIdx];
      if (mod->loaded && mod->on_update) mod->on_update(&ed->script_api, scripted[i], step);
    }
  }

  memcpy(ed->keys_prev, ed->keys_down, sizeof(ed->keys_down));
  ed->mouse_dx = ed->mouse_dy = 0.0f;
  ed->dirty = true;
}

void editor_reset_scene(EditorState* ed) {
  ed->playing = false;
  uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
  for (uint32_t i = 0; i < cnt; i++) {
    CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ents[i], ed->c_transform);
    if (xf) {
      memcpy(xf->pos, xf->savedPos, sizeof(xf->pos));
      memcpy(xf->rot, xf->savedRot, sizeof(xf->rot));
      memcpy(xf->eulerDeg, xf->savedEuler, sizeof(xf->eulerDeg));
    }
    if (ecs_has(ed->ecs, ents[i], ed->c_rigidbody)) attach_physics_for_entity(ed, ents[i]);
  }
  ed->dirty = true;
}

void editor_set_gravity(EditorState* ed, float gy) {
  ed->gravity_y = gy;
  if (ed->physics) { float g[3] = { 0, gy, 0 }; lovrWorldSetGravity(ed->physics, g); }
}

bool editor_tick_and_render(EditorState* ed, float dt) {
  bool need_render = ed->dirty || ed->playing;
  if (!need_render && ed->renderer.cfg.enable_gi && ed->renderer.frame_count < 6) need_render = true;
  if (!need_render) return false;

  if (ed->playing) editor_step_once(ed, dt);
  ecs_run_system(ed->ecs, ed->s_render, dt);
  ed->dirty = false;
  return true;
}

// ============================================================================
// Camera, Picking & 3D Transform Gizmo
// ============================================================================

void editor_camera_orbit(EditorState* ed, float dx, float dy) {
  ed->cam.yaw -= dx * 0.008f; ed->cam.pitch += dy * 0.008f;
  if (ed->cam.pitch > 1.45f) ed->cam.pitch = 1.45f;
  if (ed->cam.pitch < -1.45f) ed->cam.pitch = -1.45f;
  ed->renderer.frame_count = 0; ed->dirty = true;
}
void editor_camera_pan(EditorState* ed, float dx, float dy) {
  float cy = cosf(ed->cam.yaw), sy = sinf(ed->cam.yaw), sc = ed->cam.distance * 0.0018f;
  ed->cam.target[0] -= cy * dx * sc; ed->cam.target[2] += sy * dx * sc; ed->cam.target[1] += dy * sc;
  ed->renderer.frame_count = 0; ed->dirty = true;
}
void editor_camera_zoom(EditorState* ed, float delta) {
  ed->cam.distance *= (delta > 0.f) ? 0.9f : 1.11f;
  if (ed->cam.distance < 1.2f) ed->cam.distance = 1.2f;
  if (ed->cam.distance > 40.f) ed->cam.distance = 40.f;
  ed->renderer.frame_count = 0; ed->dirty = true;
}
void editor_camera_fly(EditorState* ed, float fwd, float right, float up, float dt) {
  float sp = fmaxf(3.f, ed->cam.distance * 0.8f) * dt, cy = cosf(ed->cam.yaw), sy = sinf(ed->cam.yaw);
  ed->cam.target[0] += (-sy*fwd + cy*right)*sp; ed->cam.target[2] += (-cy*fwd - sy*right)*sp; ed->cam.target[1] += up*sp;
  ed->renderer.frame_count = 0; ed->dirty = true;
}
void editor_camera_frame_selected(EditorState* ed) {
  if (!ecs_is_alive(ed->ecs, ed->selected)) return;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ed->selected, ed->c_transform);
  if (!xf) return;
  memcpy(ed->cam.target, xf->pos, 3*sizeof(float));
  ed->cam.distance = fmaxf(2.5f, fmaxf(xf->halfExt[0], fmaxf(xf->halfExt[1], xf->halfExt[2])) * 4.0f);
  ed->renderer.frame_count = 0; ed->dirty = true;
}

typedef struct { ecs_entity_t hit_entity; float best_t; } PickCtx;
static float on_pick_ray(void* ud, CastResult* hit) {
  PickCtx* ctx = (PickCtx*) ud;
  if (hit->depth < ctx->best_t && hit->collider) { ctx->best_t = hit->depth; ctx->hit_entity = (ecs_entity_t) lovrColliderGetUserData(hit->collider); }
  return hit->depth;
}
ecs_entity_t editor_pick_entity(EditorState* ed, int px, int py) {
  if (!ed->physics || ed->vp_width <= 0 || ed->vp_height <= 0) return ECS_INVALID_ENTITY;
  float nx = (2.f * ((float)px + 0.5f) / (float)ed->vp_width) - 1.f;
  float ny = 1.f - (2.f * ((float)py + 0.5f) / (float)ed->vp_height);
  float eye[3]; camera_get_eye(&ed->cam, eye);
  float fwd[3] = { ed->cam.target[0]-eye[0], ed->cam.target[1]-eye[1], ed->cam.target[2]-eye[2] }; vec3_norm(fwd);
  float up[3]={0,1,0}, right[3], cam_up[3]; vec3_cross(fwd, up, right); vec3_norm(right); vec3_cross(right, fwd, cam_up);
  float th = tanf(0.5f * DEG2RAD * ed->cam.fov_deg), asp = (float)ed->vp_width / (float)ed->vp_height;
  float dir[3] = { fwd[0]+right[0]*nx*th*asp+cam_up[0]*ny*th, fwd[1]+right[1]*nx*th*asp+cam_up[1]*ny*th, fwd[2]+right[2]*nx*th*asp+cam_up[2]*ny*th };
  vec3_norm(dir);
  float end[3] = { eye[0]+dir[0]*100.f, eye[1]+dir[1]*100.f, eye[2]+dir[2]*100.f };
  PickCtx ctx = { ECS_INVALID_ENTITY, 1.0f };
  lovrWorldRaycast(ed->physics, eye, end, 0xFFFFFFFFu, on_pick_ray, &ctx);
  if (ecs_is_alive(ed->ecs, ctx.hit_entity)) { ed->selected = ctx.hit_entity; ed->dirty = true; }
  return ctx.hit_entity;
}

static float pt_seg_d2(float px, float py, float ax, float ay, float bx, float by) {
  float abx=bx-ax, aby=by-ay, l2=abx*abx+aby*aby;
  float t = l2>1e-4f ? ((px-ax)*abx+(py-ay)*aby)/l2 : 0.f; t = t<0?0:(t>1?1:t);
  float cx=ax+abx*t-px, cy=ay+aby*t-py; return cx*cx+cy*cy;
}
int editor_gizmo_hit_test(EditorState* ed, int px, int py) {
  if (!ed->show_gizmo || ed->playing || !ecs_is_alive(ed->ecs, ed->selected)) return -1;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ed->selected, ed->c_transform);
  if (!xf) return -1;
  float eye[3], view[16], proj[16]; camera_get_eye(&ed->cam, eye); mat4_lookat(eye, ed->cam.target, view);
  mat4_perspective(ed->cam.fov_deg, (float)ed->vp_width/(float)ed->vp_height, 0.1f, ed->renderer.far_plane, proj);
  float ox, oy; if (!project_world_to_screen(ed, view, proj, xf->pos, &ox, &oy)) return -1;
  float gLen = fmaxf(0.9f, ed->cam.distance * 0.16f), bestD2 = 196.f; int best = -1;
  for (int a = 0; a < 3; a++) {
    float ep[3] = { xf->pos[0], xf->pos[1], xf->pos[2] }; ep[a] += gLen;
    float ex, ey; if (!project_world_to_screen(ed, view, proj, ep, &ex, &ey)) continue;
    float d2 = pt_seg_d2((float)px, (float)py, ox, oy, ex, ey);
    if (d2 < bestD2) { bestD2 = d2; best = a; }
  }
  return best;
}
void editor_gizmo_drag(EditorState* ed, float dx, float dy) {
  if (ed->active_gizmo_axis < 0 || !ecs_is_alive(ed->ecs, ed->selected)) return;
  CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ed->selected, ed->c_transform);
  if (!xf) return;
  int a = ed->active_gizmo_axis;
  float delta = (a == 1) ? (-dy * 0.015f) : (dx * 0.015f);
  if (ed->gizmo_mode == GIZMO_TRANSLATE) {
    xf->pos[a] += delta * fmaxf(0.5f, ed->cam.distance * 0.18f);
    if (ed->snap_to_grid && ed->snap_step > 0.01f) xf->pos[a] = roundf(xf->pos[a] / ed->snap_step) * ed->snap_step;
  } else if (ed->gizmo_mode == GIZMO_ROTATE) xf->eulerDeg[a] += delta * 45.0f;
  else if (ed->gizmo_mode == GIZMO_SCALE) xf->halfExt[a] = fmaxf(0.05f, xf->halfExt[a] + delta * 0.5f);
  editor_sync_entity_to_physics(ed, ed->selected);
}

// ============================================================================
// Scene Save / Load (.lscn v3 with PBR + C Scripts)
// ============================================================================

bool editor_save_scene(const EditorState* ed, const char* path) {
  FILE* fp = fopen(path, "w"); if (!fp) return false;
  fprintf(fp, "LOVR_LSCN 3\n");
  uint32_t cnt = 0; const ecs_entity_t* ents = ecs_alive_entities(ed->ecs, &cnt);
  for (uint32_t i = 0; i < cnt; i++) {
    ecs_entity_t e = ents[i];
    CompName* cn = (CompName*) ecs_get(ed->ecs, e, ed->c_name);
    CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, e, ed->c_transform);
    CompScript* cs = (CompScript*) ecs_get(ed->ecs, e, ed->c_script);
    if (!xf || (cn && cn->runtimeSpawned)) continue;
    const char* sname = (cs && cs->scriptName[0]) ? cs->scriptName : "-";
    if (ecs_has(ed->ecs, e, ed->c_light)) {
      CompLight* lt = (CompLight*) ecs_get(ed->ecs, e, ed->c_light);
      fprintf(fp, "LIGHT %s %.4f %.4f %.4f %.4f %.4f %.4f %.4f %s\n",
              cn ? cn->name : "Light", xf->pos[0], xf->pos[1], xf->pos[2], lt->color[0], lt->color[1], lt->color[2], lt->radius, sname);
    } else if (ecs_has(ed->ecs, e, ed->c_mesh)) {
      CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, e, ed->c_mesh);
      CompRigidBody* rb  = (CompRigidBody*) ecs_get(ed->ecs, e, ed->c_rigidbody);
      fprintf(fp, "PRIM %s %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %s\n",
              cn ? cn->name : "Entity", (int) rm->prim, (rb && rb->isStatic) ? 1 : 0,
              xf->pos[0], xf->pos[1], xf->pos[2], xf->eulerDeg[0], xf->eulerDeg[1], xf->eulerDeg[2],
              xf->halfExt[0], xf->halfExt[1], xf->halfExt[2],
              rm->albedo[0], rm->albedo[1], rm->albedo[2], rm->emissive[0], rm->emissive[1], rm->emissive[2],
              rm->metallic, rm->roughness, rb ? rb->friction : 0.4f, rb ? rb->restitution : 0.15f, sname);
    }
  }
  fclose(fp); return true;
}

bool editor_load_scene(EditorState* ed, const char* path) {
  FILE* fp = fopen(path, "r"); if (!fp) return false;
  char line[512];
  if (!fgets(line, sizeof(line), fp) || strncmp(line, "LOVR_LSCN", 9) != 0) { fclose(fp); return false; }
  ed->playing = false; ed->use_play_cam = false; ed->selected = ECS_INVALID_ENTITY;
  ed->undo_count = ed->redo_count = 0;
  ecs_reset(ed->ecs); rebuild_physics_world(ed);
  while (fgets(line, sizeof(line), fp)) {
    char kind[16], name[32], sname[64] = "-";
    if (strncmp(line, "LIGHT ", 6) == 0) {
      float p[3], c[3], rad;
      if (sscanf(line, "%15s %31s %f %f %f %f %f %f %f %63s", kind, name, &p[0],&p[1],&p[2], &c[0],&c[1],&c[2], &rad, sname) >= 9) {
        ecs_entity_t e = editor_spawn_light(ed, name, p, c, rad);
        if (strcmp(sname, "-") != 0) editor_attach_script(ed, e, sname);
      }
    } else if (strncmp(line, "PRIM ", 5) == 0) {
      int prim=0, isStat=0; float p[3], eu[3], h[3], a[3], em[3], met=0.12f, rgh=0.45f, fr=0.4f, re=0.15f;
      if (sscanf(line, "%15s %31s %d %d %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %63s",
                 kind, name, &prim, &isStat, &p[0],&p[1],&p[2], &eu[0],&eu[1],&eu[2], &h[0],&h[1],&h[2],
                 &a[0],&a[1],&a[2], &em[0],&em[1],&em[2], &met,&rgh,&fr,&re, sname) >= 19) {
        ecs_entity_t ent = editor_spawn_prim(ed, name, (EditorPrimType)prim, p, h, a, em, isStat!=0);
        CompTransform* xf = (CompTransform*) ecs_get(ed->ecs, ent, ed->c_transform);
        CompRenderMesh* rm = (CompRenderMesh*) ecs_get(ed->ecs, ent, ed->c_mesh);
        CompRigidBody* rb = (CompRigidBody*) ecs_get(ed->ecs, ent, ed->c_rigidbody);
        if (xf) memcpy(xf->eulerDeg, eu, sizeof(eu));
        if (rm) { rm->metallic = met; rm->roughness = rgh; }
        if (rb) { rb->friction = fr; rb->restitution = re; }
        editor_sync_entity_to_physics(ed, ent);
        if (strcmp(sname, "-") != 0) editor_attach_script(ed, ent, sname);
        if (ed->selected == ECS_INVALID_ENTITY && !isStat) ed->selected = ent;
      }
    }
  }
  fclose(fp); ed->has_saved_snapshot = true; ed->dirty = true; return true;
}
