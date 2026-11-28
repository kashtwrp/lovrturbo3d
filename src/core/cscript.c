// cscript.c — Hot-Reloadable Native C17 Script Compiler & Loader (.dll on Windows, .so on POSIX)
#include "core/cscript.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static void* dyn_open(const char* path) { return (void*) LoadLibraryA(path); }
static void* dyn_sym(void* h, const char* sym) { return (void*) GetProcAddress((HMODULE) h, sym); }
static void  dyn_close(void* h) { if (h) FreeLibrary((HMODULE) h); }
#else
#include <dlfcn.h>
static void* dyn_open(const char* path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void* dyn_sym(void* h, const char* sym) { return dlsym(h, sym); }
static void  dyn_close(void* h) { if (h) dlclose(h); }
#endif

static bool file_exists(const char* path) {
  FILE* fp = fopen(path, "rb");
  if (!fp) return false;
  fclose(fp);
  return true;
}

void cscript_init(CScriptManager* mgr, const char* include_dir) {
  memset(mgr, 0, sizeof(*mgr));
  snprintf(mgr->include_dir, sizeof(mgr->include_dir), "%s", include_dir ? include_dir : "src/core");
  cscript_register_default_builtins(mgr);
}

void cscript_destroy(CScriptManager* mgr) {
  for (uint32_t i = 0; i < mgr->module_count; i++) {
    if (mgr->modules[i].lib_handle) {
      dyn_close(mgr->modules[i].lib_handle);
      mgr->modules[i].lib_handle = NULL;
    }
  }
  mgr->module_count = 0;
}

CScriptModule* cscript_find(CScriptManager* mgr, const char* name) {
  if (!name || !name[0]) return NULL;
  for (uint32_t i = 0; i < mgr->module_count; i++) {
    if (strcmp(mgr->modules[i].name, name) == 0 || strcmp(mgr->modules[i].source_path, name) == 0) {
      return &mgr->modules[i];
    }
  }
  return NULL;
}

int cscript_register_builtin(CScriptManager* mgr, const char* name,
                             script_start_fn on_start, script_update_fn on_update,
                             script_fixed_fn on_fixed, script_stop_fn on_stop) {
  if (!mgr || !name || mgr->module_count >= CSCRIPT_MAX_MODULES) return -1;
  CScriptModule* existing = cscript_find(mgr, name);
  CScriptModule* m = existing ? existing : &mgr->modules[mgr->module_count++];
  memset(m, 0, sizeof(*m));
  snprintf(m->name, sizeof(m->name), "%s", name);
  m->is_builtin = true;
  m->loaded = true;
  m->on_start = on_start;
  m->on_update = on_update;
  m->on_fixed_update = on_fixed;
  m->on_stop = on_stop;
  return (int) (m - mgr->modules);
}

int cscript_load_or_reload(CScriptManager* mgr, const char* script_name_or_path) {
  if (!mgr || !script_name_or_path || !script_name_or_path[0]) return -1;

  // Resolve .c source path (either literal path or scripts/<name>.c)
  char srcPath[256] = {0};
  if (file_exists(script_name_or_path)) {
    snprintf(srcPath, sizeof(srcPath), "%s", script_name_or_path);
  } else {
    char candidate[256];
    snprintf(candidate, sizeof(candidate), "scripts/%s.c", script_name_or_path);
    if (file_exists(candidate)) snprintf(srcPath, sizeof(srcPath), "%s", candidate);
  }

  CScriptModule* existing = cscript_find(mgr, script_name_or_path);

  // If no external .c file exists on disk, use matching built-in script if registered
  if (!srcPath[0]) {
    if (existing && existing->loaded) return (int) (existing - mgr->modules);
    snprintf(mgr->last_log, sizeof(mgr->last_log), "Script not found: %s", script_name_or_path);
    return -1;
  }

  CScriptModule* m = existing;
  if (!m) {
    if (mgr->module_count >= CSCRIPT_MAX_MODULES) return -1;
    m = &mgr->modules[mgr->module_count++];
    memset(m, 0, sizeof(*m));
    snprintf(m->name, sizeof(m->name), "%s", script_name_or_path);
  }
  snprintf(m->source_path, sizeof(m->source_path), "%s", srcPath);

  // Unload previous handle before hot-reloading new versioned binary
  if (m->lib_handle) {
    dyn_close(m->lib_handle);
    m->lib_handle = NULL;
  }
  m->reload_gen++;

  char outLib[256], cmd[1024];
#ifdef _WIN32
  snprintf(outLib, sizeof(outLib), "lovr_script_%u_%u.dll", (unsigned)(m - mgr->modules), m->reload_gen);
  snprintf(cmd, sizeof(cmd),
           "gcc -std=c17 -O2 -shared -I\"%s\" \"%s\" -lm -o \"%s\" 2>lovr_script_err.txt",
           mgr->include_dir, srcPath, outLib);
#else
  snprintf(outLib, sizeof(outLib), "./lovr_script_%u_%u.so", (unsigned)(m - mgr->modules), m->reload_gen);
  snprintf(cmd, sizeof(cmd),
           "gcc -std=c17 -O2 -fPIC -shared -I\"%s\" \"%s\" -lm -o \"%s\" 2>lovr_script_err.txt",
           mgr->include_dir, srcPath, outLib);
#endif

  int rc = system(cmd);
  if (rc != 0) {
    snprintf(mgr->last_log, sizeof(mgr->last_log), "Compile failed for %s (exit %d)", srcPath, rc);
    return m->is_builtin ? (int)(m - mgr->modules) : -1;
  }

  void* h = dyn_open(outLib);
  if (!h) {
    snprintf(mgr->last_log, sizeof(mgr->last_log), "Failed to load shared library %s", outLib);
    return m->is_builtin ? (int)(m - mgr->modules) : -1;
  }

  m->lib_handle      = h;
  m->is_builtin      = false;
  m->loaded          = true;
  snprintf(m->lib_path, sizeof(m->lib_path), "%s", outLib);
  m->on_start        = (script_start_fn)(uintptr_t)  dyn_sym(h, "on_start");
  m->on_update       = (script_update_fn)(uintptr_t) dyn_sym(h, "on_update");
  m->on_fixed_update = (script_fixed_fn)(uintptr_t)  dyn_sym(h, "on_fixed_update");
  m->on_stop         = (script_stop_fn)(uintptr_t)   dyn_sym(h, "on_stop");

  snprintf(mgr->last_log, sizeof(mgr->last_log), "Hot-reloaded C script: %s (gen %u)", srcPath, m->reload_gen);
  return (int) (m - mgr->modules);
}

void cscript_reload_all(CScriptManager* mgr) {
  for (uint32_t i = 0; i < mgr->module_count; i++) {
    if (mgr->modules[i].source_path[0]) {
      cscript_load_or_reload(mgr, mgr->modules[i].source_path);
    }
  }
}

// ============================================================================
// Built-In Default Gameplay C Scripts (Ready to Play Out-of-the-Box)
// ============================================================================

static void builtin_player_start(EngineAPI* api, uint32_t self) {
  (void) self;
  api->log_info(api, "[player_controller] Play Mode active: WASD move, Space jump, E shoot sphere!");
}

static void builtin_player_fixed(EngineAPI* api, uint32_t self, float dt) {
  (void) dt;
  float fx = 0.0f, fz = 0.0f;
  if (api->is_key_down(api, EKEY_W)) fz -= 1.0f;
  if (api->is_key_down(api, EKEY_S)) fz += 1.0f;
  if (api->is_key_down(api, EKEY_A)) fx -= 1.0f;
  if (api->is_key_down(api, EKEY_D)) fx += 1.0f;

  float vel[3];
  if (api->get_velocity(api, self, vel)) {
    float speed = 5.5f;
    vel[0] = fx * speed;
    vel[2] = fz * speed;
    if (api->was_key_pressed(api, EKEY_SPACE) && fabsf(vel[1]) < 0.25f) {
      vel[1] = 6.2f;
    }
    api->set_velocity(api, self, vel);
  }

  if (api->was_key_pressed(api, EKEY_E)) {
    float pos[3];
    if (api->get_position(api, self, pos)) {
      float sp[3] = { pos[0], pos[1] + 0.8f, pos[2] - 0.9f };
      float alb[3] = { 0.98f, 0.55f, 0.15f };
      float emi[3] = { 2.5f, 1.2f, 0.2f };
      uint32_t proj = api->spawn_sphere(api, "Projectile", sp, 0.26f, alb, emi, false);
      if (proj) {
        float imp[3] = { 0.0f, 1.5f, -10.0f };
        api->set_velocity(api, proj, imp);
      }
    }
  }
}

static void builtin_player_update(EngineAPI* api, uint32_t self, float dt) {
  (void) dt;
  float pos[3];
  if (api->get_position(api, self, pos)) {
    float camTarget[3] = { pos[0], pos[1] + 0.5f, pos[2] };
    api->set_camera_follow(api, camTarget, 0.0f, 0.24f, 5.8f);
  }
}

static void builtin_spinner_update(EngineAPI* api, uint32_t self, float dt) {
  float eu[3];
  if (api->get_rotation_euler(api, self, eu)) {
    eu[1] += 75.0f * dt;
    api->set_rotation_euler(api, self, eu);
  }
}

static void builtin_bobbing_light_update(EngineAPI* api, uint32_t self, float dt) {
  (void) dt;
  float pos[3];
  if (api->get_position(api, self, pos)) {
    float t = api->get_time(api);
    pos[0] = sinf(t * 1.4f) * 1.8f;
    api->set_position(api, self, pos);
  }
}

void cscript_register_default_builtins(CScriptManager* mgr) {
  cscript_register_builtin(mgr, "player_controller", builtin_player_start, builtin_player_update, builtin_player_fixed, NULL);
  cscript_register_builtin(mgr, "spinner_platform",  NULL, builtin_spinner_update, NULL, NULL);
  cscript_register_builtin(mgr, "bobbing_light",     NULL, builtin_bobbing_light_update, NULL, NULL);
}
