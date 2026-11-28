// cscript.h — Hot-Reloadable Native C17 Script Compiler & Dynamic Loader (.dll / .so)
#pragma once

#include "core/engine_api.h"
#include <stdbool.h>
#include <stdint.h>

#define CSCRIPT_MAX_MODULES 32

typedef struct {
  char             name[64];       // e.g. "player_controller" or "scripts/player_controller.c"
  char             source_path[256];
  char             lib_path[256];
  void*            lib_handle;     // HMODULE on Windows, void* dlopen handle on POSIX
  bool             is_builtin;
  bool             loaded;
  uint32_t         reload_gen;
  script_start_fn  on_start;
  script_update_fn on_update;
  script_fixed_fn  on_fixed_update;
  script_stop_fn   on_stop;
} CScriptModule;

typedef struct {
  CScriptModule modules[CSCRIPT_MAX_MODULES];
  uint32_t      module_count;
  char          include_dir[256];  // path to src/core so scripts can #include "engine_api.h"
  char          last_log[512];
} CScriptManager;

void cscript_init(CScriptManager* mgr, const char* include_dir);
void cscript_destroy(CScriptManager* mgr);

// Register a built-in compiled C script (always available without external compiler)
int  cscript_register_builtin(CScriptManager* mgr, const char* name,
                              script_start_fn on_start, script_update_fn on_update,
                              script_fixed_fn on_fixed, script_stop_fn on_stop);

// Compile & dynamically load (or hot-reload) a .c script file into a .dll / .so
int  cscript_load_or_reload(CScriptManager* mgr, const char* script_name_or_path);
void cscript_reload_all(CScriptManager* mgr);
CScriptModule* cscript_find(CScriptManager* mgr, const char* name);

// Built-in default gameplay scripts (player_controller, spinner_platform, projectile_spawner)
void cscript_register_default_builtins(CScriptManager* mgr);
