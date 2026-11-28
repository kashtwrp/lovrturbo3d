// engine_api.h — Public C17 Scripting SDK for LÖVR Engine (Box3D + Tile-PBR/TurboGI + TinyECS)
// Include this single header in any gameplay script (.c) and export lifecycle hooks:
//   LOVR_SCRIPT_EXPORT void on_start(EngineAPI* api, uint32_t self);
//   LOVR_SCRIPT_EXPORT void on_update(EngineAPI* api, uint32_t self, float dt);
//   LOVR_SCRIPT_EXPORT void on_fixed_update(EngineAPI* api, uint32_t self, float fixed_dt);
//   LOVR_SCRIPT_EXPORT void on_stop(EngineAPI* api, uint32_t self);

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef _WIN32
#define LOVR_SCRIPT_EXPORT __declspec(dllexport)
#else
#define LOVR_SCRIPT_EXPORT __attribute__((visibility("default")))
#endif

typedef enum {
  EKEY_W = 0, EKEY_A, EKEY_S, EKEY_D,
  EKEY_Q, EKEY_E, EKEY_R, EKEY_F,
  EKEY_SPACE, EKEY_SHIFT, EKEY_CTRL,
  EKEY_UP, EKEY_DOWN, EKEY_LEFT, EKEY_RIGHT,
  EKEY_1, EKEY_2, EKEY_3,
  EKEY_COUNT
} EngineKey;

typedef struct EngineAPI EngineAPI;

struct EngineAPI {
  void* ctx; // internal EditorState*

  // Time
  float (*get_time)(EngineAPI* api);
  float (*get_dt)(EngineAPI* api);

  // Input (active during Play Mode)
  bool  (*is_key_down)(EngineAPI* api, EngineKey key);
  bool  (*was_key_pressed)(EngineAPI* api, EngineKey key);
  void  (*get_mouse_delta)(EngineAPI* api, float* dx, float* dy);

  // Transform
  bool  (*get_position)(EngineAPI* api, uint32_t entity, float out_pos[3]);
  void  (*set_position)(EngineAPI* api, uint32_t entity, const float pos[3]);
  bool  (*get_rotation_euler)(EngineAPI* api, uint32_t entity, float out_deg[3]);
  void  (*set_rotation_euler)(EngineAPI* api, uint32_t entity, const float deg[3]);

  // Box3D Physics
  void  (*apply_force)(EngineAPI* api, uint32_t entity, const float force[3]);
  void  (*apply_impulse)(EngineAPI* api, uint32_t entity, const float impulse[3]);
  void  (*set_velocity)(EngineAPI* api, uint32_t entity, const float vel[3]);
  bool  (*get_velocity)(EngineAPI* api, uint32_t entity, float out_vel[3]);
  uint32_t (*raycast)(EngineAPI* api, const float origin[3], const float dir[3], float max_dist, float out_hit[3]);

  // ECS & Scene Spawning (automatically cleaned up when exiting Play Mode!)
  uint32_t (*find_entity)(EngineAPI* api, const char* name);
  uint32_t (*spawn_box)(EngineAPI* api, const char* name, const float pos[3], const float halfExt[3], const float albedo[3], bool isStatic);
  uint32_t (*spawn_sphere)(EngineAPI* api, const char* name, const float pos[3], float radius, const float albedo[3], const float emissive[3], bool isStatic);
  void     (*destroy_entity)(EngineAPI* api, uint32_t entity);
  void     (*set_color)(EngineAPI* api, uint32_t entity, const float albedo[3], const float emissive[3]);

  // Play Mode Game Camera
  void  (*set_camera_follow)(EngineAPI* api, const float target[3], float yaw, float pitch, float distance);

  // Logging (prints to stdout + editor status console)
  void  (*log_info)(EngineAPI* api, const char* msg);
};

typedef void (*script_start_fn)(EngineAPI* api, uint32_t self);
typedef void (*script_update_fn)(EngineAPI* api, uint32_t self, float dt);
typedef void (*script_fixed_fn)(EngineAPI* api, uint32_t self, float fixed_dt);
typedef void (*script_stop_fn)(EngineAPI* api, uint32_t self);
