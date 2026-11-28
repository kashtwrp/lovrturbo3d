// main_win32.c — Full-Featured Dark Mode Native Windows C17 Editor
// LÖVR Engine (Box3D Physics + Native-Res TurboGI Renderer + Tiny C17 ECS)
// Zero external GUI dependencies: pure Win32 API (user32, gdi32, comdlg32) + dynamic dwmapi dark titlebar

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "editor_core.h"
#ifndef LOVR_DISABLE_THREAD
#include "core/job.h"
#endif

// ============================================================================
// Dark Mode Palette & Theme Brushes
// ============================================================================

#define COL_BG_DARK      RGB(24, 25, 29)
#define COL_PANEL_DARK   RGB(32, 34, 40)
#define COL_INPUT_DARK   RGB(20, 22, 26)
#define COL_BTN_DARK     RGB(45, 48, 56)
#define COL_BTN_HOVER    RGB(58, 62, 74)
#define COL_BORDER_DARK  RGB(60, 64, 76)
#define COL_TEXT_LIGHT   RGB(230, 233, 240)
#define COL_TEXT_MUTED   RGB(150, 158, 174)
#define COL_ACCENT_BLUE  RGB(59, 130, 246)
#define COL_ACCENT_GREEN RGB(34, 197, 94)
#define COL_ACCENT_AMBER RGB(245, 158, 11)
#define COL_ACCENT_RED   RGB(220, 68, 68)

static HBRUSH g_brBg = NULL;
static HBRUSH g_brPanel = NULL;
static HBRUSH g_brInput = NULL;

static void enable_win11_dark_titlebar(HWND hwnd) {
  HMODULE dwm = LoadLibraryA("dwmapi.dll");
  if (!dwm) return;
  typedef HRESULT (WINAPI *DwmSetAttrFn)(HWND, DWORD, LPCVOID, DWORD);
  DwmSetAttrFn fn = (DwmSetAttrFn)(void*) GetProcAddress(dwm, "DwmSetWindowAttribute");
  if (fn) {
    BOOL dark = TRUE;
    fn(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
    fn(hwnd, 19 /* legacy Win10 1903 */, &dark, sizeof(dark));
  }
  FreeLibrary(dwm);
}

// ============================================================================
// Control & Menu IDs
// ============================================================================

enum {
  IDM_FILE_NEW = 1001,
  IDM_FILE_TOWER,
  IDM_FILE_OPEN,
  IDM_FILE_SAVE,
  IDM_FILE_EXPORT_PPM,
  IDM_FILE_EXIT,

  IDM_EDIT_UNDO = 1051,
  IDM_EDIT_REDO,
  IDM_EDIT_DUPLICATE,
  IDM_EDIT_DELETE,
  IDM_EDIT_FRAME,

  IDM_ENT_ADD_BOX = 1101,
  IDM_ENT_ADD_SPHERE,
  IDM_ENT_ADD_STATIC,
  IDM_ENT_ADD_LIGHT,

  IDM_SIM_PLAY = 1201,
  IDM_SIM_STEP,
  IDM_SIM_RESET,
  IDM_SIM_GRAV_EARTH,
  IDM_SIM_GRAV_ZERO,
  IDM_SIM_RELOAD_SCRIPTS,

  IDM_VIEW_EDIT_LIT = 1301,
  IDM_VIEW_TURBOGI,
  IDM_VIEW_GI_DEBUG,
  IDM_VIEW_WIREFRAME,
  IDM_VIEW_GRID,
  IDM_VIEW_GIZMO,
  IDM_VIEW_COLLIDERS,

  IDC_BTN_PLAY = 2001,
  IDC_BTN_STEP,
  IDC_BTN_RESET,
  IDC_BTN_MOVE,
  IDC_BTN_ROTATE,
  IDC_BTN_SCALE,
  IDC_BTN_SNAP,
  IDC_BTN_MODE_LIT,
  IDC_BTN_MODE_GI,
  IDC_BTN_MODE_WIRE,
  IDC_BTN_ADD_BOX,
  IDC_BTN_ADD_SPHERE,
  IDC_BTN_ADD_LIGHT,
  IDC_BTN_DELETE,
  IDC_BTN_RELOAD,
  IDC_STATUS_LABEL,

  IDC_LIST_HIERARCHY = 2101,

  IDC_EDIT_NAME = 2201,
  IDC_EDIT_PX, IDC_EDIT_PY, IDC_EDIT_PZ,
  IDC_EDIT_RX, IDC_EDIT_RY, IDC_EDIT_RZ,
  IDC_EDIT_SX, IDC_EDIT_SY, IDC_EDIT_SZ,
  IDC_EDIT_CR, IDC_EDIT_CG, IDC_EDIT_CB,
  IDC_EDIT_ER, IDC_EDIT_EG, IDC_EDIT_EB,
  IDC_EDIT_FRIC, IDC_EDIT_REST,
  IDC_EDIT_MET, IDC_EDIT_RGH,
  IDC_EDIT_SCRIPT,
  IDC_CHK_STATIC,
  IDC_CHK_VISIBLE,
  IDC_BTN_APPLY
};

#define TOOLBAR_H   38
#define STATUSBAR_H 24
#define LEFT_W      230
#define RIGHT_W     280

static EditorState g_ed;
static HWND g_hwnd = NULL;
static HWND g_listHierarchy = NULL;
static HWND g_lblStatus = NULL;
static HWND g_edName = NULL;
static HWND g_edPos[3], g_edRot[3], g_edScale[3], g_edCol[3], g_edEmi[3];
static HWND g_edFric = NULL, g_edRest = NULL, g_edMet = NULL, g_edRgh = NULL, g_edScript = NULL;
static HWND g_chkStatic = NULL, g_chkVisible = NULL;
static HFONT g_uiFont = NULL, g_uiBold = NULL;

static ecs_entity_t g_listMap[ECS_MAX_ENTITIES];
static uint32_t g_listCount = 0;

static bool g_orbiting = false;
static bool g_panning = false;
static bool g_draggingGizmo = false;
static POINT g_lastMouse = { 0, 0 };
static RECT g_vpRect = { LEFT_W, TOOLBAR_H, LEFT_W + 880, TOOLBAR_H + 640 };

// ============================================================================
// UI Sync Helpers
// ============================================================================

static void set_float_edit(HWND h, float v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%.2f", v);
  SetWindowTextA(h, buf);
}

static float get_float_edit(HWND h, float fallback) {
  char buf[64];
  GetWindowTextA(h, buf, sizeof(buf));
  char* end = NULL;
  float v = strtof(buf, &end);
  return (end != buf) ? v : fallback;
}

static void invalidate_toolbar(void) {
  RECT rc = { 0, 0, 2400, TOOLBAR_H };
  InvalidateRect(g_hwnd, &rc, FALSE);
}

static void refresh_inspector(void) {
  if (!ecs_is_alive(g_ed.ecs, g_ed.selected)) {
    SetWindowTextA(g_edName, "(none)");
    for (int i = 0; i < 3; i++) {
      SetWindowTextA(g_edPos[i], ""); SetWindowTextA(g_edRot[i], "");
      SetWindowTextA(g_edScale[i], ""); SetWindowTextA(g_edCol[i], "");
      SetWindowTextA(g_edEmi[i], "");
    }
    SetWindowTextA(g_edFric, ""); SetWindowTextA(g_edRest, "");
    SendMessageA(g_chkStatic, BM_SETCHECK, BST_UNCHECKED, 0);
    SendMessageA(g_chkVisible, BM_SETCHECK, BST_UNCHECKED, 0);
    return;
  }

  CompName* cn       = (CompName*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_name);
  CompTransform* xf  = (CompTransform*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_transform);
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_mesh);
  CompRigidBody* rb  = (CompRigidBody*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_rigidbody);
  CompLight* lt      = (CompLight*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_light);

  SetWindowTextA(g_edName, cn ? cn->name : "Entity");
  if (xf) {
    for (int i = 0; i < 3; i++) {
      set_float_edit(g_edPos[i], xf->pos[i]);
      set_float_edit(g_edRot[i], xf->eulerDeg[i]);
      set_float_edit(g_edScale[i], xf->halfExt[i]);
    }
  }
  if (lt) {
    for (int i = 0; i < 3; i++) set_float_edit(g_edCol[i], lt->color[i]);
  } else if (rm) {
    for (int i = 0; i < 3; i++) set_float_edit(g_edCol[i], rm->albedo[i]);
  }
  if (rm) {
    for (int i = 0; i < 3; i++) set_float_edit(g_edEmi[i], rm->emissive[i]);
    set_float_edit(g_edMet, rm->metallic); set_float_edit(g_edRgh, rm->roughness);
    SendMessageA(g_chkVisible, BM_SETCHECK, rm->visible ? BST_CHECKED : BST_UNCHECKED, 0);
  }
  CompScript* cs = (CompScript*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_script);
  SetWindowTextA(g_edScript, (cs && cs->scriptName[0]) ? cs->scriptName : "");
  if (rb) {
    set_float_edit(g_edFric, rb->friction);
    set_float_edit(g_edRest, rb->restitution);
    SendMessageA(g_chkStatic, BM_SETCHECK, rb->isStatic ? BST_CHECKED : BST_UNCHECKED, 0);
  } else {
    SetWindowTextA(g_edFric, "-");
    SetWindowTextA(g_edRest, "-");
    SendMessageA(g_chkStatic, BM_SETCHECK, BST_UNCHECKED, 0);
  }
}

static void refresh_hierarchy(void) {
  SendMessageA(g_listHierarchy, LB_RESETCONTENT, 0, 0);
  g_listCount = 0;

  uint32_t cnt = 0;
  const ecs_entity_t* ents = ecs_alive_entities(g_ed.ecs, &cnt);
  int selIndex = -1;
  for (uint32_t i = 0; i < cnt && g_listCount < ECS_MAX_ENTITIES; i++) {
    ecs_entity_t e = ents[i];
    CompName* cn = (CompName*) ecs_get(g_ed.ecs, e, g_ed.c_name);
    CompRigidBody* rb = (CompRigidBody*) ecs_get(g_ed.ecs, e, g_ed.c_rigidbody);
    CompRenderMesh* rm = (CompRenderMesh*) ecs_get(g_ed.ecs, e, g_ed.c_mesh);
    bool isLight = ecs_has(g_ed.ecs, e, g_ed.c_light);

    const char* tag = isLight ? "[Light]" :
                      (rb && rb->isStatic) ? "[Static]" :
                      (rm && rm->prim == PRIM_SPHERE) ? "[Sphere]" : "[Box]";
    char label[64];
    snprintf(label, sizeof(label), "%-8s %s", tag, cn ? cn->name : "Entity");
    int idx = (int) SendMessageA(g_listHierarchy, LB_ADDSTRING, 0, (LPARAM) label);
    g_listMap[g_listCount++] = e;
    if (e == g_ed.selected) selIndex = idx;
  }
  if (selIndex >= 0) SendMessageA(g_listHierarchy, LB_SETCURSEL, (WPARAM) selIndex, 0);
  refresh_inspector();
}

static void apply_inspector_changes(void) {
  if (!ecs_is_alive(g_ed.ecs, g_ed.selected)) return;
  editor_push_undo(&g_ed, g_ed.selected);

  CompName* cn       = (CompName*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_name);
  CompTransform* xf  = (CompTransform*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_transform);
  CompRenderMesh* rm = (CompRenderMesh*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_mesh);
  CompRigidBody* rb  = (CompRigidBody*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_rigidbody);
  CompLight* lt      = (CompLight*) ecs_get(g_ed.ecs, g_ed.selected, g_ed.c_light);

  if (cn) GetWindowTextA(g_edName, cn->name, (int) sizeof(cn->name));
  if (xf) {
    for (int i = 0; i < 3; i++) {
      xf->pos[i] = get_float_edit(g_edPos[i], xf->pos[i]);
      xf->eulerDeg[i] = get_float_edit(g_edRot[i], xf->eulerDeg[i]);
      float s = get_float_edit(g_edScale[i], xf->halfExt[i]);
      xf->halfExt[i] = s > 0.03f ? s : 0.03f;
    }
  }
  if (lt) {
    for (int i = 0; i < 3; i++) lt->color[i] = get_float_edit(g_edCol[i], lt->color[i]);
  } else if (rm) {
    for (int i = 0; i < 3; i++) rm->albedo[i] = get_float_edit(g_edCol[i], rm->albedo[i]);
  }
  if (rm) {
    for (int i = 0; i < 3; i++) rm->emissive[i] = get_float_edit(g_edEmi[i], rm->emissive[i]);
    rm->metallic = get_float_edit(g_edMet, rm->metallic); rm->roughness = get_float_edit(g_edRgh, rm->roughness);
    rm->visible = (SendMessageA(g_chkVisible, BM_GETCHECK, 0, 0) == BST_CHECKED);
  }
  if (rb) {
    rb->isStatic    = (SendMessageA(g_chkStatic, BM_GETCHECK, 0, 0) == BST_CHECKED);
    rb->friction    = get_float_edit(g_edFric, rb->friction);
    rb->restitution = get_float_edit(g_edRest, rb->restitution);
  }

  char sbuf[64]; GetWindowTextA(g_edScript, sbuf, sizeof(sbuf));
  editor_attach_script(&g_ed, g_ed.selected, sbuf);
  editor_sync_entity_to_physics(&g_ed, g_ed.selected);
  refresh_hierarchy();
}

static bool open_file_dialog(char outPath[MAX_PATH], bool save, const char* filter, const char* defExt) {
  OPENFILENAMEA ofn = {0};
  outPath[0] = '\0';
  ofn.lStructSize = sizeof(ofn);
  ofn.hwndOwner = g_hwnd;
  ofn.lpstrFilter = filter;
  ofn.lpstrFile = outPath;
  ofn.nMaxFile = MAX_PATH;
  ofn.lpstrDefExt = defExt;
  ofn.Flags = save ? (OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST) : (OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST);
  return save ? (GetSaveFileNameA(&ofn) != 0) : (GetOpenFileNameA(&ofn) != 0);
}

// ============================================================================
// Viewport Blitting (Native-Res 1:1 StretchDIBits)
// ============================================================================

static void blit_viewport(HDC hdc) {
  if (!g_ed.bgra_fb) return;
  BITMAPINFO bmi = {0};
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = g_ed.vp_width;
  bmi.bmiHeader.biHeight = -g_ed.vp_height;
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;

  int dstW = g_vpRect.right - g_vpRect.left;
  int dstH = g_vpRect.bottom - g_vpRect.top;
  if (dstW <= 0 || dstH <= 0) return;

  StretchDIBits(hdc,
                g_vpRect.left, g_vpRect.top, dstW, dstH,
                0, 0, g_ed.vp_width, g_ed.vp_height,
                g_ed.bgra_fb, &bmi, DIB_RGB_COLORS, SRCCOPY);
}

static void update_status_bar(void) {
  static const char* modeNames[4] = { "Edit Lit", "TurboGI", "GI Debug", "Wireframe" };
  static const char* gizNames[3]  = { "Move", "Rotate", "Scale" };
  char status[220];
  snprintf(status, sizeof(status),
           " %s  |  %s (%dx%d)  |  Tool: %s%s  |  ECS: %u  |  Box3D: %.2f ms  |  Render: %.1f ms  |  RMB+WASD: Fly  LMB: Gizmo/Pick  F: Frame",
           g_ed.playing ? "PLAYING" : "EDIT MODE",
           modeNames[g_ed.render_mode],
           g_ed.vp_width, g_ed.vp_height,
           gizNames[g_ed.gizmo_mode],
           g_ed.snap_to_grid ? " [Snap]" : "",
           ecs_alive_count(g_ed.ecs),
           g_ed.last_physics_ms,
           g_ed.last_render_ms);
  SetWindowTextA(g_lblStatus, status);
}

// ============================================================================
// Owner-Drawn Dark Mode Flat Buttons
// ============================================================================

static bool is_button_active(int id) {
  if (id == IDC_BTN_PLAY)      return g_ed.playing;
  if (id == IDC_BTN_MOVE)      return g_ed.gizmo_mode == GIZMO_TRANSLATE;
  if (id == IDC_BTN_ROTATE)    return g_ed.gizmo_mode == GIZMO_ROTATE;
  if (id == IDC_BTN_SCALE)     return g_ed.gizmo_mode == GIZMO_SCALE;
  if (id == IDC_BTN_SNAP)      return g_ed.snap_to_grid;
  if (id == IDC_BTN_MODE_LIT)  return g_ed.render_mode == RENDER_MODE_EDIT_LIT;
  if (id == IDC_BTN_MODE_GI)   return g_ed.render_mode == RENDER_MODE_TURBOGI || g_ed.render_mode == RENDER_MODE_GI_DEBUG;
  if (id == IDC_BTN_MODE_WIRE) return g_ed.render_mode == RENDER_MODE_WIREFRAME;
  return false;
}

static void draw_dark_button(const DRAWITEMSTRUCT* dis) {
  int id = (int) dis->CtlID;
  bool pressed = (dis->itemState & ODS_SELECTED) != 0;
  bool active = is_button_active(id);

  COLORREF fill = COL_BTN_DARK;
  if (id == IDC_BTN_APPLY) fill = COL_ACCENT_BLUE;
  else if (id == IDC_BTN_DELETE) fill = pressed ? COL_ACCENT_RED : RGB(76, 36, 40);
  else if (active) {
    if (id == IDC_BTN_PLAY) fill = COL_ACCENT_GREEN;
    else if (id == IDC_BTN_MODE_GI) fill = COL_ACCENT_AMBER;
    else fill = COL_ACCENT_BLUE;
  } else if (pressed) {
    fill = COL_BTN_HOVER;
  }

  HBRUSH br = CreateSolidBrush(fill);
  HPEN pen = CreatePen(PS_SOLID, 1, active ? fill : COL_BORDER_DARK);
  HGDIOBJ oldBr = SelectObject(dis->hDC, br);
  HGDIOBJ oldPen = SelectObject(dis->hDC, pen);
  RoundRect(dis->hDC, dis->rcItem.left, dis->rcItem.top, dis->rcItem.right, dis->rcItem.bottom, 5, 5);
  SelectObject(dis->hDC, oldBr);
  SelectObject(dis->hDC, oldPen);
  DeleteObject(br);
  DeleteObject(pen);

  char text[64];
  GetWindowTextA(dis->hwndItem, text, sizeof(text));
  if (id == IDC_BTN_PLAY) snprintf(text, sizeof(text), "%s", g_ed.playing ? "Stop" : "Play");

  SetBkMode(dis->hDC, TRANSPARENT);
  SetTextColor(dis->hDC, (active && (id == IDC_BTN_PLAY || id == IDC_BTN_MODE_GI)) ? RGB(15, 18, 22) : COL_TEXT_LIGHT);
  SelectObject(dis->hDC, active ? g_uiBold : g_uiFont);
  RECT rc = dis->rcItem;
  DrawTextA(dis->hDC, text, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

// ============================================================================
// Controls, Menus & Responsive Native-Res Layout
// ============================================================================

static HWND make_ctrl(const char* cls, const char* txt, DWORD style, int x, int y, int w, int h, int id) {
  HWND hw = CreateWindowExA(0, cls, txt, WS_CHILD | WS_VISIBLE | style, x, y, w, h, g_hwnd, (HMENU)(intptr_t) id, NULL, NULL);
  SendMessageA(hw, WM_SETFONT, (WPARAM) g_uiFont, TRUE);
  return hw;
}

static HWND make_dark_btn(const char* txt, int x, int y, int w, int h, int id) {
  return make_ctrl("BUTTON", txt, BS_OWNERDRAW, x, y, w, h, id);
}

static void build_menus(HWND hwnd) {
  HMENU menubar = CreateMenu();

  HMENU mFile = CreatePopupMenu();
  AppendMenuA(mFile, MF_STRING, IDM_FILE_NEW,        "&New Studio Scene");
  AppendMenuA(mFile, MF_STRING, IDM_FILE_TOWER,      "Load Physics &Tower Preset");
  AppendMenuA(mFile, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mFile, MF_STRING, IDM_FILE_OPEN,       "&Open Scene (.lscn)...");
  AppendMenuA(mFile, MF_STRING, IDM_FILE_SAVE,       "&Save Scene (.lscn)...");
  AppendMenuA(mFile, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mFile, MF_STRING, IDM_FILE_EXPORT_PPM, "&Export Viewport PPM...");
  AppendMenuA(mFile, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mFile, MF_STRING, IDM_FILE_EXIT,       "E&xit");
  AppendMenuA(menubar, MF_POPUP, (UINT_PTR) mFile, "&File");

  HMENU mEdit = CreatePopupMenu();
  AppendMenuA(mEdit, MF_STRING, IDM_EDIT_UNDO,      "&Undo\tCtrl+Z");
  AppendMenuA(mEdit, MF_STRING, IDM_EDIT_REDO,      "&Redo\tCtrl+Y");
  AppendMenuA(mEdit, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mEdit, MF_STRING, IDM_EDIT_DUPLICATE, "D&uplicate\tCtrl+D");
  AppendMenuA(mEdit, MF_STRING, IDM_EDIT_DELETE,    "&Delete\tDel");
  AppendMenuA(mEdit, MF_STRING, IDM_EDIT_FRAME,     "&Frame Selected\tF");
  AppendMenuA(menubar, MF_POPUP, (UINT_PTR) mEdit, "&Edit");

  HMENU mEnt = CreatePopupMenu();
  AppendMenuA(mEnt, MF_STRING, IDM_ENT_ADD_BOX,    "Add Dynamic &Box");
  AppendMenuA(mEnt, MF_STRING, IDM_ENT_ADD_SPHERE, "Add Dynamic &Sphere");
  AppendMenuA(mEnt, MF_STRING, IDM_ENT_ADD_STATIC, "Add Static &Platform");
  AppendMenuA(mEnt, MF_STRING, IDM_ENT_ADD_LIGHT,  "Add Point &Light");
  AppendMenuA(menubar, MF_POPUP, (UINT_PTR) mEnt, "&Entity");

  HMENU mSim = CreatePopupMenu();
  AppendMenuA(mSim, MF_STRING, IDM_SIM_PLAY,       "&Play / Pause\tSpace");
  AppendMenuA(mSim, MF_STRING, IDM_SIM_STEP,       "&Step 1 Frame\tF10");
  AppendMenuA(mSim, MF_STRING, IDM_SIM_RESET,      "&Reset Scene\tCtrl+R");
  AppendMenuA(mSim, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mSim, MF_STRING, IDM_SIM_GRAV_EARTH, "Gravity: Earth (-9.81)");
  AppendMenuA(mSim, MF_STRING, IDM_SIM_GRAV_ZERO,  "Gravity: Zero-G (0.0)");
  AppendMenuA(mSim, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mSim, MF_STRING, IDM_SIM_RELOAD_SCRIPTS, "Compile && Hot-Reload C Scripts\tF6");
  AppendMenuA(menubar, MF_POPUP, (UINT_PTR) mSim, "&Simulation");

  HMENU mView = CreatePopupMenu();
  AppendMenuA(mView, MF_STRING, IDM_VIEW_EDIT_LIT,  "&Edit Lit Mode (Fast Native-Res)");
  AppendMenuA(mView, MF_STRING, IDM_VIEW_TURBOGI,   "&TurboGI Lighting (Low-Res GI + Native Geo)\tF5");
  AppendMenuA(mView, MF_STRING, IDM_VIEW_GI_DEBUG,  "TurboGI &Debug View");
  AppendMenuA(mView, MF_STRING, IDM_VIEW_WIREFRAME, "&Wireframe Mode");
  AppendMenuA(mView, MF_SEPARATOR, 0, NULL);
  AppendMenuA(mView, MF_STRING, IDM_VIEW_GRID,      "Toggle 3D &Grid");
  AppendMenuA(mView, MF_STRING, IDM_VIEW_GIZMO,     "Toggle Transform Gi&zmo");
  AppendMenuA(mView, MF_STRING, IDM_VIEW_COLLIDERS, "Toggle Box3D &Colliders");
  AppendMenuA(menubar, MF_POPUP, (UINT_PTR) mView, "&View");

  SetMenu(hwnd, menubar);
}

static void layout_controls(int winW, int winH) {
  int rightX = winW - RIGHT_W;
  if (rightX < LEFT_W + 240) rightX = LEFT_W + 240;
  int vpBottom = winH - STATUSBAR_H;
  if (vpBottom < TOOLBAR_H + 160) vpBottom = TOOLBAR_H + 160;

  g_vpRect.left   = LEFT_W;
  g_vpRect.top    = TOOLBAR_H;
  g_vpRect.right  = rightX;
  g_vpRect.bottom = vpBottom;

  // Resize internal native framebuffer to match the exact viewport pixel dimensions!
  int vpW = g_vpRect.right - g_vpRect.left;
  int vpH = g_vpRect.bottom - g_vpRect.top;
  if (vpW >= 128 && vpH >= 128) {
    editor_resize_viewport(&g_ed, vpW, vpH);
  }

  MoveWindow(g_listHierarchy, 6, TOOLBAR_H + 26, LEFT_W - 12, vpBottom - TOOLBAR_H - 32, TRUE);
  MoveWindow(g_lblStatus, 0, vpBottom, winW, STATUSBAR_H, TRUE);

  int ix = rightX + 12;
  int iw = RIGHT_W - 24;
  int cw = (iw - 8) / 3;
  int y = TOOLBAR_H + 30;

  MoveWindow(g_edName, ix, y + 18, iw, 22, TRUE); y += 48;
  for (int i = 0; i < 3; i++) MoveWindow(g_edPos[i],   ix + i * (cw + 4), y + 18, cw, 22, TRUE);
  y += 48;
  for (int i = 0; i < 3; i++) MoveWindow(g_edRot[i],   ix + i * (cw + 4), y + 18, cw, 22, TRUE);
  y += 48;
  for (int i = 0; i < 3; i++) MoveWindow(g_edScale[i], ix + i * (cw + 4), y + 18, cw, 22, TRUE);
  y += 48;
  for (int i = 0; i < 3; i++) MoveWindow(g_edCol[i],   ix + i * (cw + 4), y + 18, cw, 22, TRUE);
  y += 48;
  for (int i = 0; i < 3; i++) MoveWindow(g_edEmi[i],   ix + i * (cw + 4), y + 18, cw, 22, TRUE);
  y += 48;

  int hw = (iw - 6) / 2;
  MoveWindow(g_edFric, ix,          y + 18, hw, 22, TRUE);
  MoveWindow(g_edRest, ix + hw + 6, y + 18, hw, 22, TRUE);
  y += 46;
  MoveWindow(g_edMet,  ix,          y + 18, hw, 22, TRUE);
  MoveWindow(g_edRgh,  ix + hw + 6, y + 18, hw, 22, TRUE);
  y += 46;
  MoveWindow(g_edScript, ix,        y + 18, iw, 22, TRUE);
  y += 46;

  MoveWindow(g_chkStatic,  ix,          y, hw, 22, TRUE);
  MoveWindow(g_chkVisible, ix + hw + 6, y, hw, 22, TRUE);
  y += 30;

  MoveWindow(GetDlgItem(g_hwnd, IDC_BTN_APPLY), ix, y, iw, 30, TRUE);
}

static void create_editor_controls(HWND hwnd) {
  g_hwnd = hwnd;
  g_uiFont = CreateFontA(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                         CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, "Segoe UI");
  g_uiBold = CreateFontA(15, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                         CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, "Segoe UI");

  int x = 8;
  make_dark_btn("Play",    x, 6, 56, 26, IDC_BTN_PLAY);       x += 60;
  make_dark_btn("Step",    x, 6, 48, 26, IDC_BTN_STEP);       x += 52;
  make_dark_btn("Reset",   x, 6, 52, 26, IDC_BTN_RESET);      x += 64;

  make_dark_btn("Move",    x, 6, 50, 26, IDC_BTN_MOVE);       x += 54;
  make_dark_btn("Rotate",  x, 6, 54, 26, IDC_BTN_ROTATE);     x += 58;
  make_dark_btn("Scale",   x, 6, 50, 26, IDC_BTN_SCALE);      x += 54;
  make_dark_btn("Snap",    x, 6, 48, 26, IDC_BTN_SNAP);       x += 60;

  make_dark_btn("Edit Lit",x, 6, 64, 26, IDC_BTN_MODE_LIT);   x += 68;
  make_dark_btn("TurboGI", x, 6, 66, 26, IDC_BTN_MODE_GI);    x += 70;
  make_dark_btn("Wire",    x, 6, 46, 26, IDC_BTN_MODE_WIRE);  x += 58;

  make_dark_btn("+ Box",   x, 6, 54, 26, IDC_BTN_ADD_BOX);    x += 58;
  make_dark_btn("+ Sphere",x, 6, 66, 26, IDC_BTN_ADD_SPHERE); x += 70;
  make_dark_btn("+ Light", x, 6, 58, 26, IDC_BTN_ADD_LIGHT);  x += 62;
  make_dark_btn("Delete",  x, 6, 56, 26, IDC_BTN_DELETE); x += 62;
  make_dark_btn("Reload C",x, 6, 72, 26, IDC_BTN_RELOAD);

  g_listHierarchy = make_ctrl("LISTBOX", "", WS_BORDER | WS_VSCROLL | LBS_NOTIFY | LBS_NOINTEGRALHEIGHT,
                              6, TOOLBAR_H + 26, LEFT_W - 12, 500, IDC_LIST_HIERARCHY);
  g_lblStatus = make_ctrl("STATIC", " Ready", SS_LEFT | SS_CENTERIMAGE, 0, 0, 800, STATUSBAR_H, IDC_STATUS_LABEL);

  g_edName = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 100, 22, IDC_EDIT_NAME);
  for (int i = 0; i < 3; i++) {
    g_edPos[i]   = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 50, 22, IDC_EDIT_PX + i);
    g_edRot[i]   = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 50, 22, IDC_EDIT_RX + i);
    g_edScale[i] = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 50, 22, IDC_EDIT_SX + i);
    g_edCol[i]   = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 50, 22, IDC_EDIT_CR + i);
    g_edEmi[i]   = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 50, 22, IDC_EDIT_ER + i);
  }
  g_edFric = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 60, 22, IDC_EDIT_FRIC);
  g_edRest = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 60, 22, IDC_EDIT_REST);
  g_edMet  = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 60, 22, IDC_EDIT_MET);
  g_edRgh  = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 60, 22, IDC_EDIT_RGH);
  g_edScript = make_ctrl("EDIT", "", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 160, 22, IDC_EDIT_SCRIPT);
  g_chkStatic  = make_ctrl("BUTTON", "Static",  BS_AUTOCHECKBOX, 0, 0, 100, 22, IDC_CHK_STATIC);
  g_chkVisible = make_ctrl("BUTTON", "Visible", BS_AUTOCHECKBOX, 0, 0, 100, 22, IDC_CHK_VISIBLE);
  make_dark_btn("Apply Inspector", 0, 0, 180, 30, IDC_BTN_APPLY);
}

static void handle_command(int id, int code) {
  char path[MAX_PATH];
  switch (id) {
    case IDM_FILE_NEW:
      editor_load_default_scene(&g_ed);
      refresh_hierarchy();
      invalidate_toolbar();
      break;
    case IDM_FILE_TOWER:
      editor_load_tower_scene(&g_ed);
      refresh_hierarchy();
      invalidate_toolbar();
      break;
    case IDM_FILE_OPEN:
      if (open_file_dialog(path, false, "LOVR Scene (*.lscn)\0*.lscn\0All Files\0*.*\0", "lscn")) {
        editor_load_scene(&g_ed, path);
        refresh_hierarchy();
        invalidate_toolbar();
      }
      break;
    case IDM_FILE_SAVE:
      if (open_file_dialog(path, true, "LOVR Scene (*.lscn)\0*.lscn\0All Files\0*.*\0", "lscn")) {
        editor_save_scene(&g_ed, path);
      }
      break;
    case IDM_FILE_EXPORT_PPM:
      if (open_file_dialog(path, true, "PPM Image (*.ppm)\0*.ppm\0", "ppm")) {
        tgi_save_ppm(path, &g_ed.renderer.post_buf);
      }
      break;
    case IDM_FILE_EXIT:
      PostQuitMessage(0);
      break;

    case IDM_EDIT_UNDO:
      if (editor_undo(&g_ed)) refresh_hierarchy();
      break;
    case IDM_EDIT_REDO:
      if (editor_redo(&g_ed)) refresh_hierarchy();
      break;
    case IDM_EDIT_DUPLICATE:
      if (ecs_is_alive(g_ed.ecs, g_ed.selected)) {
        g_ed.selected = editor_duplicate_entity(&g_ed, g_ed.selected);
        refresh_hierarchy();
      }
      break;
    case IDM_EDIT_DELETE:
    case IDC_BTN_DELETE:
      if (ecs_is_alive(g_ed.ecs, g_ed.selected)) {
        editor_delete_entity(&g_ed, g_ed.selected);
        refresh_hierarchy();
      }
      break;
    case IDM_EDIT_FRAME:
      editor_camera_frame_selected(&g_ed);
      break;

    case IDM_ENT_ADD_BOX:
    case IDC_BTN_ADD_BOX: {
      static int bc = 1; char nm[32]; snprintf(nm, sizeof(nm), "Box_%d", bc++);
      float p[3] = { 0.0f, 1.2f, -5.8f }, h[3] = { 0.45f, 0.45f, 0.45f }, a[3] = { 0.85f, 0.55f, 0.25f }, e0[3] = {0,0,0};
      g_ed.selected = editor_spawn_prim(&g_ed, nm, PRIM_BOX, p, h, a, e0, false);
      refresh_hierarchy();
      break;
    }
    case IDM_ENT_ADD_SPHERE:
    case IDC_BTN_ADD_SPHERE: {
      static int sc = 1; char nm[32]; snprintf(nm, sizeof(nm), "Sphere_%d", sc++);
      float p[3] = { 0.0f, 1.8f, -5.8f }, h[3] = { 0.48f, 0.48f, 0.48f }, a[3] = { 0.30f, 0.78f, 0.92f }, e0[3] = {0,0,0};
      g_ed.selected = editor_spawn_prim(&g_ed, nm, PRIM_SPHERE, p, h, a, e0, false);
      refresh_hierarchy();
      break;
    }
    case IDM_ENT_ADD_STATIC: {
      float p[3] = { 0.0f, -0.8f, -5.8f }, h[3] = { 1.4f, 0.15f, 1.4f }, a[3] = { 0.62f, 0.65f, 0.70f }, e0[3] = {0,0,0};
      g_ed.selected = editor_spawn_prim(&g_ed, "Platform", PRIM_BOX, p, h, a, e0, true);
      refresh_hierarchy();
      break;
    }
    case IDM_ENT_ADD_LIGHT:
    case IDC_BTN_ADD_LIGHT: {
      float p[3] = { 0.0f, 1.8f, -4.5f }, c[3] = { 18.0f, 20.0f, 24.0f };
      g_ed.selected = editor_spawn_light(&g_ed, "PointLight", p, c, 1.0f);
      refresh_hierarchy();
      break;
    }

    case IDM_SIM_PLAY:
    case IDC_BTN_PLAY:
      if (g_ed.playing) editor_stop(&g_ed); else editor_play(&g_ed); refresh_hierarchy();
      invalidate_toolbar();
      break;
    case IDM_SIM_STEP:
    case IDC_BTN_STEP:
      editor_pause(&g_ed);
      editor_step_once(&g_ed, 1.0f / 60.0f);
      refresh_inspector();
      invalidate_toolbar();
      break;
    case IDM_SIM_RELOAD_SCRIPTS:
    case IDC_BTN_RELOAD:
      editor_reload_all_scripts(&g_ed);
      update_status_bar();
      break;
    case IDM_SIM_RESET:
    case IDC_BTN_RESET:
      editor_stop(&g_ed);
      refresh_hierarchy();
      refresh_inspector();
      invalidate_toolbar();
      break;
    case IDM_SIM_GRAV_EARTH: editor_set_gravity(&g_ed, -9.81f); break;
    case IDM_SIM_GRAV_ZERO:  editor_set_gravity(&g_ed,  0.0f);  break;

    case IDC_BTN_MOVE:   g_ed.gizmo_mode = GIZMO_TRANSLATE; g_ed.dirty = true; invalidate_toolbar(); break;
    case IDC_BTN_ROTATE: g_ed.gizmo_mode = GIZMO_ROTATE;    g_ed.dirty = true; invalidate_toolbar(); break;
    case IDC_BTN_SCALE:  g_ed.gizmo_mode = GIZMO_SCALE;     g_ed.dirty = true; invalidate_toolbar(); break;
    case IDC_BTN_SNAP:   g_ed.snap_to_grid = !g_ed.snap_to_grid; invalidate_toolbar(); break;

    case IDM_VIEW_EDIT_LIT:
    case IDC_BTN_MODE_LIT:
      editor_set_render_mode(&g_ed, RENDER_MODE_EDIT_LIT);
      invalidate_toolbar();
      break;
    case IDM_VIEW_TURBOGI:
    case IDC_BTN_MODE_GI:
      editor_set_render_mode(&g_ed, (g_ed.render_mode == RENDER_MODE_TURBOGI) ? RENDER_MODE_EDIT_LIT : RENDER_MODE_TURBOGI);
      invalidate_toolbar();
      break;
    case IDM_VIEW_GI_DEBUG:
      editor_set_render_mode(&g_ed, RENDER_MODE_GI_DEBUG);
      invalidate_toolbar();
      break;
    case IDM_VIEW_WIREFRAME:
    case IDC_BTN_MODE_WIRE:
      editor_set_render_mode(&g_ed, (g_ed.render_mode == RENDER_MODE_WIREFRAME) ? RENDER_MODE_EDIT_LIT : RENDER_MODE_WIREFRAME);
      invalidate_toolbar();
      break;
    case IDM_VIEW_GRID:      g_ed.show_grid = !g_ed.show_grid;           g_ed.dirty = true; break;
    case IDM_VIEW_GIZMO:     g_ed.show_gizmo = !g_ed.show_gizmo;         g_ed.dirty = true; break;
    case IDM_VIEW_COLLIDERS: g_ed.show_colliders = !g_ed.show_colliders; g_ed.dirty = true; break;

    case IDC_BTN_APPLY:
      apply_inspector_changes();
      break;

    case IDC_LIST_HIERARCHY:
      if (code == LBN_SELCHANGE) {
        int sel = (int) SendMessageA(g_listHierarchy, LB_GETCURSEL, 0, 0);
        if (sel >= 0 && (uint32_t) sel < g_listCount) {
          g_ed.selected = g_listMap[sel];
          g_ed.dirty = true;
          refresh_inspector();
        }
      }
      break;
  }
}

// ============================================================================
// Window Procedure & Zero-Idle-CPU Main Loop
// ============================================================================

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  switch (msg) {
    case WM_CREATE:
      enable_win11_dark_titlebar(hwnd);
      build_menus(hwnd);
      create_editor_controls(hwnd);
      refresh_hierarchy();
      return 0;

    case WM_SIZE:
      layout_controls(LOWORD(lp), HIWORD(lp));
      InvalidateRect(hwnd, NULL, TRUE);
      return 0;

    case WM_CTLCOLORSTATIC:
    case WM_CTLCOLORBTN: {
      HDC hdc = (HDC) wp;
      SetTextColor(hdc, COL_TEXT_LIGHT);
      SetBkColor(hdc, COL_PANEL_DARK);
      return (LRESULT) g_brPanel;
    }

    case WM_CTLCOLOREDIT:
    case WM_CTLCOLORLISTBOX: {
      HDC hdc = (HDC) wp;
      SetTextColor(hdc, COL_TEXT_LIGHT);
      SetBkColor(hdc, COL_INPUT_DARK);
      return (LRESULT) g_brInput;
    }

    case WM_DRAWITEM:
      draw_dark_button((const DRAWITEMSTRUCT*) lp);
      return TRUE;

    case WM_COMMAND:
      handle_command(LOWORD(wp), HIWORD(wp));
      return 0;

    case WM_KEYDOWN: {
      bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
      HWND focus = GetFocus();
      if (focus == hwnd || focus == g_listHierarchy) {
        if (ctrl && wp == 'Z') handle_command(IDM_EDIT_UNDO, 0);
        else if (ctrl && wp == 'Y') handle_command(IDM_EDIT_REDO, 0);
        else if (ctrl && wp == 'D') handle_command(IDM_EDIT_DUPLICATE, 0);
        else if (ctrl && wp == 'R') handle_command(IDM_SIM_RESET, 0);
        else if (wp == VK_SPACE && !g_ed.playing) handle_command(IDM_SIM_PLAY, 0);
        else if (wp == VK_F10)    handle_command(IDM_SIM_STEP, 0);
        else if (wp == VK_F5)     handle_command(IDM_VIEW_TURBOGI, 0);
        else if (wp == VK_F6)     handle_command(IDM_SIM_RELOAD_SCRIPTS, 0);
        else if (wp == VK_ESCAPE && g_ed.playing) handle_command(IDM_SIM_PLAY, 0);
        else if (wp == VK_DELETE) handle_command(IDM_EDIT_DELETE, 0);
        else if (wp == 'F')       handle_command(IDM_EDIT_FRAME, 0);
        else if (wp == 'W' && !g_orbiting) handle_command(IDC_BTN_MOVE, 0);
        else if (wp == 'E' && !g_orbiting) handle_command(IDC_BTN_ROTATE, 0);
        else if (wp == 'R' && !g_orbiting) handle_command(IDC_BTN_SCALE, 0);
        else if (wp == 'G' && !g_orbiting) handle_command(IDC_BTN_SNAP, 0);
      }
      return 0;
    }

    case WM_LBUTTONDOWN: {
      int mx = (int)(short) LOWORD(lp), my = (int)(short) HIWORD(lp);
      if (mx >= g_vpRect.left && mx < g_vpRect.right && my >= g_vpRect.top && my < g_vpRect.bottom) {
        SetFocus(hwnd);
        int vx = mx - g_vpRect.left, vy = my - g_vpRect.top;
        int axis = editor_gizmo_hit_test(&g_ed, vx, vy);
        if (axis >= 0) {
          editor_push_undo(&g_ed, g_ed.selected);
          g_ed.active_gizmo_axis = axis;
          g_draggingGizmo = true;
          g_lastMouse.x = mx; g_lastMouse.y = my;
          SetCapture(hwnd);
          g_ed.dirty = true;
        } else {
          ecs_entity_t picked = editor_pick_entity(&g_ed, vx, vy);
          if (picked != ECS_INVALID_ENTITY) refresh_hierarchy();
        }
      }
      return 0;
    }

    case WM_LBUTTONUP:
      if (g_draggingGizmo) {
        ReleaseCapture();
        g_draggingGizmo = false;
        g_ed.active_gizmo_axis = -1;
        g_ed.dirty = true;
        refresh_inspector();
      }
      return 0;

    case WM_RBUTTONDOWN:
      SetCapture(hwnd);
      SetFocus(hwnd);
      g_lastMouse.x = (int)(short) LOWORD(lp);
      g_lastMouse.y = (int)(short) HIWORD(lp);
      if (GetKeyState(VK_SHIFT) & 0x8000) g_panning = true;
      else g_orbiting = true;
      return 0;

    case WM_RBUTTONUP:
      ReleaseCapture();
      g_orbiting = g_panning = false;
      return 0;

    case WM_MBUTTONDOWN:
      SetCapture(hwnd);
      g_lastMouse.x = (int)(short) LOWORD(lp);
      g_lastMouse.y = (int)(short) HIWORD(lp);
      g_panning = true;
      return 0;

    case WM_MBUTTONUP:
      ReleaseCapture();
      g_panning = false;
      return 0;

    case WM_MOUSEMOVE:
      if (g_draggingGizmo || g_orbiting || g_panning) {
        int mx = (int)(short) LOWORD(lp), my = (int)(short) HIWORD(lp);
        float dx = (float)(mx - g_lastMouse.x), dy = (float)(my - g_lastMouse.y);
        g_lastMouse.x = mx; g_lastMouse.y = my;
        if (g_draggingGizmo) {
          editor_gizmo_drag(&g_ed, dx, dy);
          refresh_inspector();
        } else if (g_orbiting) {
          editor_camera_orbit(&g_ed, dx, dy);
        } else if (g_panning) {
          editor_camera_pan(&g_ed, dx, dy);
        }
      }
      return 0;

    case WM_MOUSEWHEEL: {
      short delta = GET_WHEEL_DELTA_WPARAM(wp);
      editor_camera_zoom(&g_ed, (float) delta);
      return 0;
    }

    case WM_PAINT: {
      PAINTSTRUCT ps;
      HDC hdc = BeginPaint(hwnd, &ps);
      RECT rc; GetClientRect(hwnd, &rc);

      // Paint dark toolbar, left panel, and right inspector panels
      RECT rTop   = { 0, 0, rc.right, TOOLBAR_H };
      RECT rLeft  = { 0, TOOLBAR_H, LEFT_W, rc.bottom - STATUSBAR_H };
      RECT rRight = { g_vpRect.right, TOOLBAR_H, rc.right, rc.bottom - STATUSBAR_H };
      FillRect(hdc, &rTop, g_brPanel);
      FillRect(hdc, &rLeft, g_brPanel);
      FillRect(hdc, &rRight, g_brPanel);

      // Subtle 1px dark separators
      HPEN sep = CreatePen(PS_SOLID, 1, COL_BORDER_DARK);
      HGDIOBJ oldPen = SelectObject(hdc, sep);
      MoveToEx(hdc, 0, TOOLBAR_H - 1, NULL); LineTo(hdc, rc.right, TOOLBAR_H - 1);
      MoveToEx(hdc, LEFT_W - 1, TOOLBAR_H, NULL); LineTo(hdc, LEFT_W - 1, rc.bottom - STATUSBAR_H);
      MoveToEx(hdc, g_vpRect.right, TOOLBAR_H, NULL); LineTo(hdc, g_vpRect.right, rc.bottom - STATUSBAR_H);
      SelectObject(hdc, oldPen);
      DeleteObject(sep);

      // Panel headers & inspector labels
      SetBkMode(hdc, TRANSPARENT);
      SelectObject(hdc, g_uiBold);
      SetTextColor(hdc, COL_TEXT_LIGHT);
      TextOutA(hdc, 10, TOOLBAR_H + 6, "HIERARCHY (ECS)", 15);
      int ix = g_vpRect.right + 12;
      TextOutA(hdc, ix, TOOLBAR_H + 6, "INSPECTOR", 9);

      SelectObject(hdc, g_uiFont);
      SetTextColor(hdc, COL_TEXT_MUTED);
      int y = TOOLBAR_H + 30;
      TextOutA(hdc, ix, y, "Name", 4); y += 48;
      TextOutA(hdc, ix, y, "Position (X, Y, Z)", 18); y += 48;
      TextOutA(hdc, ix, y, "Rotation (Pitch, Yaw, Roll)", 27); y += 48;
      TextOutA(hdc, ix, y, "Half Extents / Radius", 21); y += 48;
      TextOutA(hdc, ix, y, "Albedo / Light Color (R, G, B)", 30); y += 48;
      TextOutA(hdc, ix, y, "Emissive HDR (R, G, B)", 22); y += 48;
      TextOutA(hdc, ix, y, "Friction / Restitution", 22); y += 46;
      TextOutA(hdc, ix, y, "PBR Metallic / Roughness", 24); y += 46;
      TextOutA(hdc, ix, y, "C Script (e.g. player_controller)", 33);

      blit_viewport(hdc);
      EndPaint(hwnd, &ps);
      return 0;
    }

    case WM_DESTROY:
      PostQuitMessage(0);
      return 0;
  }
  return DefWindowProcA(hwnd, msg, wp, lp);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR lpCmd, int nShow) {
  (void) hPrev; (void) lpCmd;
#ifndef LOVR_DISABLE_THREAD
  job_init(4, NULL, NULL);
#endif
  g_brBg    = CreateSolidBrush(COL_BG_DARK);
  g_brPanel = CreateSolidBrush(COL_PANEL_DARK);
  g_brInput = CreateSolidBrush(COL_INPUT_DARK);

  if (!editor_init(&g_ed, 890, 720)) {
    MessageBoxA(NULL, "Failed to initialize LÖVR Box3D + TurboGI Editor", "Error", MB_ICONERROR);
    return 1;
  }

  WNDCLASSA wc = {0};
  wc.lpfnWndProc = WndProc;
  wc.hInstance = hInst;
  wc.hCursor = LoadCursor(NULL, IDC_ARROW);
  wc.hbrBackground = g_brBg;
  wc.lpszClassName = "LovrDarkEditorWnd";
  RegisterClassA(&wc);

  HWND hwnd = CreateWindowExA(
    0, wc.lpszClassName,
    "LÖVR Editor — Box3D + Native-Res TurboGI + TinyECS",
    WS_OVERLAPPEDWINDOW,
    CW_USEDEFAULT, CW_USEDEFAULT, 1400, 820,
    NULL, NULL, hInst, NULL
  );
  ShowWindow(hwnd, nShow);
  UpdateWindow(hwnd);

  MSG msg;
  bool running = true;
  while (running) {
    while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) { running = false; break; }
      TranslateMessage(&msg);
      DispatchMessageA(&msg);
    }
    if (!running) break;

    // Forward live keyboard input to C scripts during Play Mode
    if (g_ed.playing) {
      editor_set_key(&g_ed, EKEY_W,     (GetKeyState('W') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_A,     (GetKeyState('A') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_S,     (GetKeyState('S') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_D,     (GetKeyState('D') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_E,     (GetKeyState('E') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_Q,     (GetKeyState('Q') & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_SPACE, (GetKeyState(VK_SPACE) & 0x8000) != 0);
      editor_set_key(&g_ed, EKEY_SHIFT, (GetKeyState(VK_SHIFT) & 0x8000) != 0);
    }

    // Free-fly WASD + Q/E camera while holding RMB
    if (g_orbiting) {
      float fwd = ((GetKeyState('W') & 0x8000) ? 1.f : 0.f) - ((GetKeyState('S') & 0x8000) ? 1.f : 0.f);
      float rgt = ((GetKeyState('D') & 0x8000) ? 1.f : 0.f) - ((GetKeyState('A') & 0x8000) ? 1.f : 0.f);
      float up  = ((GetKeyState('E') & 0x8000) ? 1.f : 0.f) - ((GetKeyState('Q') & 0x8000) ? 1.f : 0.f);
      if (fwd != 0.f || rgt != 0.f || up != 0.f) {
        editor_camera_fly(&g_ed, fwd, rgt, up, 1.0f / 60.0f);
      }
    }

    // Dirty-frame rendering: renders instantly on interaction or Play, 0% CPU when idle!
    if (editor_tick_and_render(&g_ed, 1.0f / 60.0f)) {
      HDC hdc = GetDC(hwnd);
      blit_viewport(hdc);
      ReleaseDC(hwnd, hdc);
      update_status_bar();
      if (g_ed.playing && (g_ed.frame_index % 6u) == 0u) refresh_inspector();
    } else {
      Sleep(8);
    }
  }

  if (g_uiFont)  DeleteObject(g_uiFont);
  if (g_uiBold)  DeleteObject(g_uiBold);
  if (g_brBg)    DeleteObject(g_brBg);
  if (g_brPanel) DeleteObject(g_brPanel);
  if (g_brInput) DeleteObject(g_brInput);
  editor_destroy(&g_ed);
#ifndef LOVR_DISABLE_THREAD
  job_destroy();
#endif
  return 0;
}
