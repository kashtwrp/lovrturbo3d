// scripts/player_controller.c — Hot-Reloadable C17 Gameplay Script Example
// Compile automatically from Editor (F6) or manually:
//   gcc -std=c17 -O2 -shared -Isrc/core scripts/player_controller.c -lm -o player_controller.dll

#include "engine_api.h"
#include <math.h>

LOVR_SCRIPT_EXPORT void on_start(EngineAPI* api, uint32_t self) {
  (void) self;
  api->log_info(api, "[C Script] player_controller.c started! Use WASD + Space + E.");
}

LOVR_SCRIPT_EXPORT void on_fixed_update(EngineAPI* api, uint32_t self, float dt) {
  (void) dt;
  float fx = 0.0f, fz = 0.0f;
  if (api->is_key_down(api, EKEY_W)) fz -= 1.0f;
  if (api->is_key_down(api, EKEY_S)) fz += 1.0f;
  if (api->is_key_down(api, EKEY_A)) fx -= 1.0f;
  if (api->is_key_down(api, EKEY_D)) fx += 1.0f;

  float vel[3];
  if (api->get_velocity(api, self, vel)) {
    vel[0] = fx * 6.0f;
    vel[2] = fz * 6.0f;
    if (api->was_key_pressed(api, EKEY_SPACE) && fabsf(vel[1]) < 0.25f) {
      vel[1] = 6.5f;
    }
    api->set_velocity(api, self, vel);
  }

  if (api->was_key_pressed(api, EKEY_E)) {
    float pos[3];
    if (api->get_position(api, self, pos)) {
      float sp[3] = { pos[0], pos[1] + 0.7f, pos[2] - 0.9f };
      float alb[3] = { 1.0f, 0.55f, 0.12f };
      float emi[3] = { 3.2f, 1.4f, 0.2f };
      uint32_t ball = api->spawn_sphere(api, "EnergyOrb", sp, 0.25f, alb, emi, false);
      if (ball) {
        float launch[3] = { 0.0f, 1.8f, -11.0f };
        api->set_velocity(api, ball, launch);
      }
    }
  }
}

LOVR_SCRIPT_EXPORT void on_update(EngineAPI* api, uint32_t self, float dt) {
  (void) dt;
  float pos[3];
  if (api->get_position(api, self, pos)) {
    float target[3] = { pos[0], pos[1] + 0.5f, pos[2] };
    api->set_camera_follow(api, target, 0.0f, 0.22f, 5.6f);
  }
}
