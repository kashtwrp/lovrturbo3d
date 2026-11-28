// scripts/spinner_platform.c — Hot-Reloadable Rotating Obstacle Script
#include "engine_api.h"

LOVR_SCRIPT_EXPORT void on_update(EngineAPI* api, uint32_t self, float dt) {
  float eu[3];
  if (api->get_rotation_euler(api, self, eu)) {
    eu[1] += 90.0f * dt;
    api->set_rotation_euler(api, self, eu);
  }
}
