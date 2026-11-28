// editor_core.h — Full Game Engine Core (Tiny ECS + Box3D + Tile-PBR/TurboGI + Hot-Reload C Scripting + Play Mode)
#pragma once

#include "core/lovr_ecs.h"
#include "core/turbogi.h"
#include "core/cscript.h"
#include "physics/physics.h"
#include <stdbool.h>
#include <stdint.h>

typedef enum {
  PRIM_BOX = 0,
  PRIM_SPHERE = 1
} EditorPrimType;

typedef enum {
  RENDER_MODE_EDIT_LIT  = 0,
  RENDER_MODE_TURBOGI   = 1,
  RENDER_MODE_GI_DEBUG  = 2,
  RENDER_MODE_WIREFRAME = 3
} EditorRenderMode;

typedef enum {
  GIZMO_TRANSLATE = 0,
  GIZMO_ROTATE    = 1,
  GIZMO_SCALE     = 2
} EditorGizmoMode;

typedef struct {
  char name[32];
  bool runtimeSpawned; // destroyed automatically when exiting Play Mode
} CompName;

typedef struct {
  float pos[3];
  float eulerDeg[3];
  float rot[4];
  float halfExt[3];
  float savedPos[3];
  float savedRot[4];
  float savedEuler[3];
} CompTransform;

typedef struct {
  EditorPrimType prim;
  float albedo[3];
  float emissive[3];
  float metallic;
  float roughness;
  bool  visible;
} CompRenderMesh;

typedef struct {
  Collider* collider;
  Shape*    shape;
  bool      isStatic;
  float     friction;
  float     restitution;
  float     gravityScale;
} CompRigidBody;

typedef struct {
  float color[3];
  float radius;
} CompLight;

typedef struct {
  char scriptName[64];
  int  moduleIdx;
  bool started;
} CompScript;

#define EDITOR_UNDO_MAX 32

typedef struct {
  ecs_entity_t entity;
  float pos[3], eulerDeg[3], halfExt[3], albedo[3], emissive[3];
  float metallic, roughness, friction, restitution;
  bool  isStatic;
} UndoEntry;

typedef struct {
  float target[3];
  float yaw;
  float pitch;
  float distance;
  float fov_deg;
} EditorCamera;

typedef struct {
  ecs_t*           ecs;
  World*           physics;
  tgi_renderer     renderer;
  CScriptManager   scripts;
  EngineAPI        script_api;
  uint8_t*         bgra_fb;
  int              vp_width;
  int              vp_height;

  // Component IDs
  ecs_comp_t       c_name;
  ecs_comp_t       c_transform;
  ecs_comp_t       c_mesh;
  ecs_comp_t       c_rigidbody;
  ecs_comp_t       c_light;
  ecs_comp_t       c_script;

  // System IDs
  ecs_sys_t        s_physics;
  ecs_sys_t        s_render;

  // Cameras (Edit camera vs Play Mode game camera)
  EditorCamera     cam;
  EditorCamera     play_cam;
  bool             use_play_cam;

  // Input state (forwarded to C scripts in Play Mode)
  bool             keys_down[EKEY_COUNT];
  bool             keys_prev[EKEY_COUNT];
  float            mouse_dx, mouse_dy;

  // Engine / Editor state
  ecs_entity_t     selected;
  EditorRenderMode render_mode;
  EditorGizmoMode  gizmo_mode;
  bool             playing;
  bool             has_saved_snapshot;
  bool             show_grid;
  bool             show_gizmo;
  bool             show_colliders;
  bool             snap_to_grid;
  float            snap_step;
  float            gravity_y;
  float            play_time;
  float            last_dt;
  bool             dirty;
  int              active_gizmo_axis;

  // Undo / Redo
  UndoEntry        undo_stack[EDITOR_UNDO_MAX];
  int              undo_count;
  UndoEntry        redo_stack[EDITOR_UNDO_MAX];
  int              redo_count;

  // Telemetry & console message
  double           last_physics_ms;
  double           last_render_ms;
  uint32_t         frame_index;
  char             console_msg[256];
} EditorState;

// Lifecycle
bool editor_init(EditorState* ed, int vp_width, int vp_height);
void editor_destroy(EditorState* ed);
bool editor_resize_viewport(EditorState* ed, int vp_width, int vp_height);
void editor_set_render_mode(EditorState* ed, EditorRenderMode mode);
void editor_mark_dirty(EditorState* ed);

// Scene Presets & Entity Creation
void editor_load_default_scene(EditorState* ed);
void editor_load_tower_scene(EditorState* ed);
ecs_entity_t editor_spawn_prim(EditorState* ed, const char* name, EditorPrimType prim,
                               const float pos[3], const float halfExt[3],
                               const float albedo[3], const float emissive[3],
                               bool isStatic);
ecs_entity_t editor_spawn_light(EditorState* ed, const char* name,
                                const float pos[3], const float color[3], float radius);
ecs_entity_t editor_duplicate_entity(EditorState* ed, ecs_entity_t src);
void editor_delete_entity(EditorState* ed, ecs_entity_t e);
void editor_sync_entity_to_physics(EditorState* ed, ecs_entity_t e);

// C Scripting Attachment & Hot-Reload
bool editor_attach_script(EditorState* ed, ecs_entity_t e, const char* scriptName);
void editor_reload_all_scripts(EditorState* ed);

// Input Forwarding (Play Mode)
void editor_set_key(EditorState* ed, EngineKey key, bool down);

// Undo / Redo
void editor_push_undo(EditorState* ed, ecs_entity_t e);
bool editor_undo(EditorState* ed);
bool editor_redo(EditorState* ed);

// Play Mode & Simulation Control
void editor_play(EditorState* ed);
void editor_pause(EditorState* ed);
void editor_stop(EditorState* ed);
void editor_step_once(EditorState* ed, float dt);
void editor_reset_scene(EditorState* ed);
void editor_set_gravity(EditorState* ed, float gy);

// Main Tick & Render
bool editor_tick_and_render(EditorState* ed, float dt);

// Camera, Picking & Gizmo
void editor_camera_orbit(EditorState* ed, float dx, float dy);
void editor_camera_pan(EditorState* ed, float dx, float dy);
void editor_camera_zoom(EditorState* ed, float delta);
void editor_camera_fly(EditorState* ed, float fwd, float right, float up, float dt);
void editor_camera_frame_selected(EditorState* ed);
ecs_entity_t editor_pick_entity(EditorState* ed, int pixel_x, int pixel_y);
int  editor_gizmo_hit_test(EditorState* ed, int pixel_x, int pixel_y);
void editor_gizmo_drag(EditorState* ed, float dx, float dy);

void editor_euler_to_quat(const float eulerDeg[3], float q[4]);
void editor_quat_to_euler(const float q[4], float eulerDeg[3]);

// Serialization (.lscn v3 with PBR + C Scripts)
bool editor_save_scene(const EditorState* ed, const char* path);
bool editor_load_scene(EditorState* ed, const char* path);
