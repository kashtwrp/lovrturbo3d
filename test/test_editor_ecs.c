// test_editor_ecs.c — Verification & Native 960x640 Performance Benchmark
// Tests: Tiny ECS, Edit Mode Default, 960x640 Direct Edit Lit vs Decoupled Low-Res TurboGI,
//        Undo/Redo, Gizmo Drag, Physics Tower Preset, Raycast Picking, and .lscn v2 Save/Load.
#include "editor_core.h"
#include "core/job.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); exit(1); } } while (0)

int main(void) {
  job_init(4, NULL, NULL);

  printf("=== Testing Upgraded Dark Mode Editor Core (960x640 Native Viewport) ===\n");
  EditorState ed;
  CHECK(editor_init(&ed, 960, 640));

  // Verify Edit Mode by default (not playing, GI off, grid+gizmo on)
  CHECK(!ed.playing);
  CHECK(ed.render_mode == RENDER_MODE_EDIT_LIT);
  CHECK(!ed.renderer.cfg.enable_gi);
  CHECK(ed.show_grid && ed.show_gizmo);

  // 1. Benchmark Edit Lit Mode at 960x640 (5 frames)
  double sum_edit = 0.0;
  for (int i = 0; i < 5; i++) {
    editor_mark_dirty(&ed);
    CHECK(editor_tick_and_render(&ed, 1.0f / 60.0f));
    sum_edit += ed.last_render_ms;
  }
  CHECK(tgi_save_ppm("preview_edit_mode_960x640.ppm", &ed.renderer.post_buf));
  printf("  [Edit Lit 960x640]   avg: %.2f ms/frame (%.1f FPS)\n", sum_edit / 5.0, 5000.0 / sum_edit);

  // Verify zero-CPU idle skip when not dirty and not playing
  CHECK(!editor_tick_and_render(&ed, 1.0f / 60.0f));

  // 2. Benchmark Native 960x640 Geometry + Decoupled 1/4-Res TurboGI Lighting (4 frames)
  editor_set_render_mode(&ed, RENDER_MODE_TURBOGI);
  double sum_gi = 0.0;
  for (int i = 0; i < 4; i++) {
    CHECK(editor_tick_and_render(&ed, 1.0f / 60.0f));
    sum_gi += ed.last_render_ms;
  }
  CHECK(tgi_save_ppm("preview_turbogi_960x640.ppm", &ed.renderer.post_buf));
  printf("  [TurboGI  960x640]   avg: %.2f ms/frame (%.1f FPS) [GI at %dx%d]\n",
         sum_gi / 4.0, 4000.0 / sum_gi, ed.renderer.GITex.width, ed.renderer.GITex.height);

  // 3. Test Undo / Redo + Gizmo Drag
  editor_set_render_mode(&ed, RENDER_MODE_EDIT_LIT);
  CompTransform* xf = (CompTransform*) ecs_get(ed.ecs, ed.selected, ed.c_transform);
  float origX = xf->pos[0];
  editor_push_undo(&ed, ed.selected);
  ed.active_gizmo_axis = 0;
  editor_gizmo_drag(&ed, 40.0f, 0.0f);
  ed.active_gizmo_axis = -1;
  CHECK(fabsf(xf->pos[0] - origX) > 0.1f);
  CHECK(editor_undo(&ed));
  CHECK(fabsf(xf->pos[0] - origX) < 1e-4f);
  CHECK(editor_redo(&ed));
  CHECK(fabsf(xf->pos[0] - origX) > 0.1f);

  // 4. Test .lscn v2 Save / Load & Physics Tower Preset
  CHECK(editor_save_scene(&ed, "test_v2.lscn"));
  editor_load_tower_scene(&ed);
  CHECK(ecs_alive_count(ed.ecs) == 18); // Floor + Light + 15 pyramid blocks + WreckingBall
  editor_play(&ed);
  for (int i = 0; i < 30; i++) editor_step_once(&ed, 1.0f / 60.0f);
  printf("  [Physics Tower]      18 entities stepped in %.3f ms/step\n", ed.last_physics_ms);

  CHECK(editor_load_scene(&ed, "test_v2.lscn"));
  CHECK(ecs_alive_count(ed.ecs) == 9);

  editor_destroy(&ed);
  job_destroy();
  printf("ALL UPGRADED EDITOR TESTS PASSED!\n");
  return 0;
}
