// test_full_engine.c — Verifies Hot-Reloadable C Scripting (.so/.dll), Play Mode, Tile-Based PBR + TurboGI
#include "editor_core.h"
#include "core/job.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); exit(1); } } while (0)

int main(void) {
  job_init(4, NULL, NULL);

  EditorState ed;
  CHECK(editor_init(&ed, 960, 640));

  // 1. Dynamically compile & hot-reload external C script scripts/player_controller.c!
  ecs_entity_t player = ed.script_api.find_entity(&ed.script_api, "Player");
  ecs_entity_t spinner = ed.script_api.find_entity(&ed.script_api, "Spinner");
  CHECK(player != 0 && spinner != 0);

  CHECK(editor_attach_script(&ed, player, "scripts/player_controller.c"));
  CHECK(editor_attach_script(&ed, spinner, "scripts/spinner_platform.c"));
  printf("  [C Script] Dynamically compiled & loaded scripts/player_controller.c + spinner_platform.c\n");

  // 2. Benchmark Edit Lit 960x640 with rewritten 32x32 Tile-Binned PBR + Skybox
  double sum_edit = 0.0;
  for (int i = 0; i < 5; i++) {
    editor_mark_dirty(&ed);
    CHECK(editor_tick_and_render(&ed, 1.0f / 60.0f));
    sum_edit += ed.last_render_ms;
  }
  printf("  [Tile-PBR Edit 960x640]  avg: %.2f ms/frame (%.1f FPS, %u tris)\n",
         sum_edit / 5.0, 5000.0 / sum_edit, ed.renderer.last_drawn_tris);

  // 3. Enter Play Mode: simulate W + Space + E (shoot sphere) for 45 frames!
  uint32_t prePlayCount = ecs_alive_count(ed.ecs);
  float startPos[3];
  ed.script_api.get_position(&ed.script_api, player, startPos);

  editor_play(&ed);
  editor_set_key(&ed, EKEY_D, true);
  editor_set_key(&ed, EKEY_SPACE, true);
  editor_set_key(&ed, EKEY_E, true);
  for (int f = 0; f < 45; f++) {
    if (f == 2) { editor_set_key(&ed, EKEY_SPACE, false); editor_set_key(&ed, EKEY_E, false); }
    editor_tick_and_render(&ed, 1.0f / 60.0f);
  }
  CHECK(tgi_save_ppm("preview_pbr_playmode_960x640.ppm", &ed.renderer.post_buf));

  float endPos[3], spinRot[3];
  ed.script_api.get_position(&ed.script_api, player, endPos);
  ed.script_api.get_rotation_euler(&ed.script_api, spinner, spinRot);
  uint32_t midPlayCount = ecs_alive_count(ed.ecs);
  printf("  [Play Mode] Player moved X: %.2f -> %.2f | Spinner Yaw: %.1f deg | Entities: %u -> %u (projectile spawned!)\n",
         startPos[0], endPos[0], spinRot[1], prePlayCount, midPlayCount);
  CHECK(endPos[0] > startPos[0] + 0.5f);
  CHECK(midPlayCount == prePlayCount + 1);
  CHECK(fabsf(spinRot[1]) > 30.0f);

  // 4. Stop Play Mode -> verify projectile cleaned up and Player pose restored!
  editor_stop(&ed);
  CHECK(ecs_alive_count(ed.ecs) == prePlayCount);
  float restoredPos[3];
  ed.script_api.get_position(&ed.script_api, player, restoredPos);
  CHECK(fabsf(restoredPos[0] - startPos[0]) < 1e-3f);
  printf("  [Stop Mode] Runtime projectile cleaned up, Player restored to exact Edit pose (%.2f, %.2f, %.2f)\n",
         restoredPos[0], restoredPos[1], restoredPos[2]);

  // 5. Verify .lscn v3 save/load with PBR + C scripts
  CHECK(editor_save_scene(&ed, "test_v3.lscn"));
  CHECK(editor_load_scene(&ed, "test_v3.lscn"));
  CHECK(ecs_alive_count(ed.ecs) == prePlayCount);

  editor_destroy(&ed);
  job_destroy();
  printf("ALL FULL ENGINE (C SCRIPTING + PLAY MODE + TILE-PBR) TESTS PASSED!\n");
  return 0;
}
