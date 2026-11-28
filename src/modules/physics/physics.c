// LÖVR Physics Module — Box3D Backend (replaces Jolt)
// High-performance C17 implementation using erincatto/box3d with AVX2 SIMD & parallel task scheduling

#include "physics/physics.h"
#include "core/job.h"
#include "core/maf.h"
#include "util.h"
#include <box3d/box3d.h>
#include <box3d/collision.h>
#include <box3d/math_functions.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifndef LOVR_DISABLE_THREAD
#include <threads.h>
#endif

// ============================================================================
// Math & Type Conversion Helpers
// ============================================================================

static inline b3Vec3 to_b3Vec3(const float v[3]) {
  return (b3Vec3) { v[0], v[1], v[2] };
}

static inline b3Pos to_b3Pos(const float v[3]) {
  return (b3Pos) { (double) v[0], (double) v[1], (double) v[2] };
}

static inline b3Quat to_b3Quat(const float q[4]) {
  float len = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (len < 1e-8f) return b3Quat_identity;
  float inv = 1.0f / len;
  return (b3Quat) { { q[0] * inv, q[1] * inv, q[2] * inv }, q[3] * inv };
}

static inline void from_b3Vec3(b3Vec3 v, float out[3]) {
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
}

static inline void from_b3Pos(b3Pos p, float out[3]) {
  out[0] = (float) p.x;
  out[1] = (float) p.y;
  out[2] = (float) p.z;
}

static inline void from_b3Quat(b3Quat q, float out[4]) {
  out[0] = q.v.x;
  out[1] = q.v.y;
  out[2] = q.v.z;
  out[3] = q.s;
}

// Build a quaternion whose local axis (axisIdx: 0=X, 1=Y, 2=Z) aligns with unit vector `dir`.
static b3Quat quat_from_axis(b3Vec3 dir, int axisIdx) {
  float len = sqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
  if (len < 1e-8f) return b3Quat_identity;
  b3Vec3 u = { dir.x / len, dir.y / len, dir.z / len };
  b3Vec3 ref = (axisIdx == 0) ? (b3Vec3) { 1.f, 0.f, 0.f } :
               (axisIdx == 1) ? (b3Vec3) { 0.f, 1.f, 0.f } :
                                (b3Vec3) { 0.f, 0.f, 1.f };
  float d = u.x * ref.x + u.y * ref.y + u.z * ref.z;
  if (d > 0.99999f) return b3Quat_identity;
  if (d < -0.99999f) {
    b3Vec3 ortho = (fabsf(ref.x) < 0.9f) ? (b3Vec3) { 1.f, 0.f, 0.f } : (b3Vec3) { 0.f, 1.f, 0.f };
    b3Vec3 a = b3Normalize(b3Cross(ref, ortho));
    return (b3Quat) { a, 0.0f };
  }
  b3Vec3 c = b3Cross(ref, u);
  float s = sqrtf((1.0f + d) * 2.0f);
  float invs = 1.0f / s;
  return b3NormalizeQuat((b3Quat) { { c.x * invs, c.y * invs, c.z * invs }, s * 0.5f });
}

// ============================================================================
// Core Structures
// ============================================================================

#define MAX_BOX3D_TASKS 256

typedef struct {
  b3TaskCallback* fn;
  void* ctx;
  atomic_uint counter;
  atomic_bool active;
} Box3DTaskSlot;

struct Contact {
  atomic_uint ref;
  Collider* colliderA;
  Collider* colliderB;
  Shape* shapeA;
  Shape* shapeB;
  float normal[3];
  float overlap;
  uint32_t pointCount;
  float points[4][3];
  float friction;
  float restitution;
  float surfaceVelocity[3];
  bool enabled;
  bool valid;
};

struct World {
  atomic_uint ref;
  b3WorldId id;
  bool destroyed;
  uint32_t subSteps;
  float defaultLinearDamping;
  float defaultAngularDamping;
  bool defaultIsSleepingAllowed;
  float interpolation;
  uint32_t tagCount;
  uint32_t staticTagMask;
  uint32_t tagMask[MAX_TAGS + 1]; // collision matrix per tag (0 = untagged)
  char* tags[MAX_TAGS];
  Collider* colliders;
  uint32_t colliderCount;
  Joint* joints;
  uint32_t jointCount;
  WorldCallbacks callbacks;
  Contact contact;
  Box3DTaskSlot taskPool[MAX_BOX3D_TASKS];
  atomic_uint taskCursor;
#ifndef LOVR_DISABLE_THREAD
  mtx_t lock;
#endif
};

struct Collider {
  atomic_uint ref;
  b3BodyId bodyId;
  World* world;
  Collider* prev;
  Collider* next;
  Joint* joints;
  Shape* shapes;
  uintptr_t userdata;
  uint8_t tag;
  bool enabled;
  bool destroyed;
  bool kinematic;
  bool sensor;
  bool continuous;
  bool sleepingAllowed;
  bool automaticMass;
  float friction;
  float restitution;
  bool dofTranslation[3];
  bool dofRotation[3];
  b3JointId dofLockJoint;
  float lastPosition[3];
  float lastOrientation[4];
};

struct Shape {
  atomic_uint ref;
  ShapeType type;
  b3ShapeId shapeId;
  Collider* collider;
  Shape* next;
  uintptr_t userdata;
  bool destroyed;
  float density;
  float translation[3];
  float rotation[4];

  // Backing geometry owned by Shape so it can exist before attaching to a Collider
  union {
    struct { float dimensions[3]; } box;
    struct { float radius; } sphere;
    struct { float radius; float length; } capsule;
    struct { float radius; float length; b3HullData* hull; } cylinder;
    struct { b3HullData* hull; float scale; bool ownsHull; } convex;
    struct { b3MeshData* mesh; float scale; bool ownsMesh; } mesh;
    struct { b3HeightFieldData* hf; float scaleXZ; float scaleY; uint32_t n; } terrain;
  } data;
};

typedef struct {
  Joint* prev;
  Joint* next;
} JointNode;

struct Joint {
  atomic_uint ref;
  JointType type;
  b3JointId jointId;
  World* world;
  Collider* colliderA;
  Collider* colliderB;
  uintptr_t userdata;
  uint32_t priority;
  bool enabled;
  bool destroyed;
  JointNode a, b, worldNode;

  // Cached joint parameters for getters / LÖVR semantics
  float axis[3];
  float anchor1[3];
  float anchor2[3];
  float friction;
  MotorMode motorMode;
  float motorTarget;
  float motorFreq;
  float motorDamp;
  float maxMotorPos;
  float maxMotorNeg;
  float springFreq;
  float springDamp;
  float limitMin;
  float limitMax;
};

static struct {
  atomic_uint ref;
  void (*freeUserdata)(void* object, uintptr_t userdata);
} state;

// ============================================================================
// Box3D Multithreaded Task Scheduler (Zero-Allocation Ring Pool)
// ============================================================================

#ifndef LOVR_DISABLE_THREAD
static void box3d_job_trampoline(void* arg) {
  Box3DTaskSlot* slot = (Box3DTaskSlot*) arg;
  if (slot && slot->fn) {
    slot->fn(slot->ctx);
  }
}

static void* box3d_enqueue_task(b3TaskCallback* task, void* taskContext, void* userContext, b3TaskType taskType) {
  (void) taskType;
  World* world = (World*) userContext;
  if (!world) {
    task(taskContext);
    return NULL;
  }

  // Acquire a free slot from the ring pool
  for (uint32_t tries = 0; tries < MAX_BOX3D_TASKS; tries++) {
    uint32_t idx = atomic_fetch_add_explicit(&world->taskCursor, 1, memory_order_relaxed) % MAX_BOX3D_TASKS;
    Box3DTaskSlot* slot = &world->taskPool[idx];
    bool expected = false;
    if (atomic_compare_exchange_strong_explicit(&slot->active, &expected, true, memory_order_acq_rel, memory_order_relaxed)) {
      slot->fn = task;
      slot->ctx = taskContext;
      atomic_store_explicit(&slot->counter, 0, memory_order_release);
      if (job_start(box3d_job_trampoline, slot, &slot->counter)) {
        return slot;
      }
      atomic_store_explicit(&slot->active, false, memory_order_release);
      break;
    }
  }

  // Fallback: execute inline on calling thread
  task(taskContext);
  return NULL;
}

static void box3d_finish_task(void* userTask, void* userContext) {
  (void) userContext;
  Box3DTaskSlot* slot = (Box3DTaskSlot*) userTask;
  if (!slot) return;
  while (atomic_load_explicit(&slot->counter, memory_order_acquire) > 0) {
    job_spin();
  }
  atomic_store_explicit(&slot->active, false, memory_order_release);
}
#endif

// ============================================================================
// Internal Helpers: Tag & Shape Attachment
// ============================================================================

static uint8_t find_tag_index(World* world, const char* tag) {
  if (!tag || !tag[0]) return 0;
  for (uint32_t i = 0; i < world->tagCount; i++) {
    if (strcmp(world->tags[i], tag) == 0) {
      return (uint8_t) (i + 1);
    }
  }
  return UINT8_MAX;
}

static b3Filter make_filter_for_collider(Collider* collider) {
  b3Filter f = b3DefaultFilter();
  if (!collider || !collider->world) return f;
  uint8_t t = collider->tag;
  f.categoryBits = 1ULL << t;
  f.maskBits = (uint64_t) collider->world->tagMask[t];
  return f;
}

static void detach_shape_from_box3d(Shape* shape, bool updateMass) {
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    b3DestroyShape(shape->shapeId, updateMass);
  }
  shape->shapeId = b3_nullShapeId;
}

static bool attach_shape_to_box3d(Collider* collider, Shape* shape) {
  if (!collider || collider->destroyed || B3_IS_NULL(collider->bodyId)) return false;

  detach_shape_from_box3d(shape, false);

  b3ShapeDef sdef = b3DefaultShapeDef();
  sdef.userData = shape;
  sdef.density = shape->density;
  sdef.baseMaterial.friction = collider->friction;
  sdef.baseMaterial.restitution = collider->restitution;
  sdef.isSensor = collider->sensor;
  sdef.filter = make_filter_for_collider(collider);
  sdef.enableCustomFiltering = (collider->world && collider->world->callbacks.filter != NULL);
  sdef.enableContactEvents = (collider->world && (collider->world->callbacks.enter || collider->world->callbacks.exit));
  sdef.enableSensorEvents = sdef.enableContactEvents;
  sdef.enablePreSolveEvents = (collider->world && collider->world->callbacks.contact != NULL);
  sdef.updateBodyMass = collider->automaticMass;

  b3Transform xform = {
    .p = to_b3Vec3(shape->translation),
    .q = to_b3Quat(shape->rotation)
  };

  switch (shape->type) {
    case SHAPE_BOX: {
      float hx = fmaxf(shape->data.box.dimensions[0] * 0.5f, 1e-4f);
      float hy = fmaxf(shape->data.box.dimensions[1] * 0.5f, 1e-4f);
      float hz = fmaxf(shape->data.box.dimensions[2] * 0.5f, 1e-4f);
      b3BoxHull bh = b3MakeTransformedBoxHull(hx, hy, hz, xform);
      shape->shapeId = b3CreateHullShape(collider->bodyId, &sdef, &bh.base);
      break;
    }
    case SHAPE_SPHERE: {
      b3Sphere sph = {
        .center = xform.p,
        .radius = fmaxf(shape->data.sphere.radius, 1e-4f)
      };
      shape->shapeId = b3CreateSphereShape(collider->bodyId, &sdef, &sph);
      break;
    }
    case SHAPE_CAPSULE: {
      float halfLen = shape->data.capsule.length * 0.5f;
      // LÖVR capsules are aligned along the local Z axis
      b3Vec3 localA = { 0.f, 0.f, -halfLen };
      b3Vec3 localB = { 0.f, 0.f,  halfLen };
      b3Capsule cap = {
        .center1 = b3TransformPoint(xform, localA),
        .center2 = b3TransformPoint(xform, localB),
        .radius = fmaxf(shape->data.capsule.radius, 1e-4f)
      };
      shape->shapeId = b3CreateCapsuleShape(collider->bodyId, &sdef, &cap);
      break;
    }
    case SHAPE_CYLINDER: {
      if (!shape->data.cylinder.hull) {
        // b3CreateCylinder builds along Y; rotate to Z to match LÖVR convention
        b3HullData* raw = b3CreateCylinder(shape->data.cylinder.length, shape->data.cylinder.radius, 0.0f, 16);
        b3Transform yToZ = { { 0.f, 0.f, 0.f }, b3MakeQuatFromAxisAngle((b3Vec3) { 1.f, 0.f, 0.f }, (float) M_PI * 0.5f) };
        shape->data.cylinder.hull = b3CloneAndTransformHull(raw, yToZ, (b3Vec3) { 1.f, 1.f, 1.f });
        b3DestroyHull(raw);
      }
      shape->shapeId = b3CreateTransformedHullShape(collider->bodyId, &sdef, shape->data.cylinder.hull, xform, (b3Vec3) { 1.f, 1.f, 1.f });
      break;
    }
    case SHAPE_CONVEX: {
      float s = shape->data.convex.scale;
      shape->shapeId = b3CreateTransformedHullShape(collider->bodyId, &sdef, shape->data.convex.hull, xform, (b3Vec3) { s, s, s });
      break;
    }
    case SHAPE_MESH: {
      float s = shape->data.mesh.scale;
      shape->shapeId = b3CreateMeshShape(collider->bodyId, &sdef, shape->data.mesh.mesh, (b3Vec3) { s, s, s });
      break;
    }
    case SHAPE_TERRAIN: {
      shape->shapeId = b3CreateHeightFieldShape(collider->bodyId, &sdef, shape->data.terrain.hf);
      break;
    }
  }

  return B3_IS_NON_NULL(shape->shapeId);
}

static void refresh_collider_shapes_filter(Collider* collider) {
  b3Filter f = make_filter_for_collider(collider);
  for (Shape* s = collider->shapes; s; s = s->next) {
    if (B3_IS_NON_NULL(s->shapeId) && b3Shape_IsValid(s->shapeId)) {
      b3Shape_SetFilter(s->shapeId, f, true);
    }
  }
}

// Box3D World callbacks
static bool box3d_custom_filter(b3ShapeId shapeIdA, b3ShapeId shapeIdB, void* context) {
  World* world = (World*) context;
  if (!world || !world->callbacks.filter) return true;
  Shape* sA = (Shape*) b3Shape_GetUserData(shapeIdA);
  Shape* sB = (Shape*) b3Shape_GetUserData(shapeIdB);
  if (!sA || !sB || !sA->collider || !sB->collider) return true;
  return world->callbacks.filter(world->callbacks.userdata, world, sA->collider, sB->collider);
}

static bool box3d_pre_solve(b3ShapeId shapeIdA, b3ShapeId shapeIdB, b3Pos point, b3Vec3 normal, void* context) {
  World* world = (World*) context;
  if (!world || !world->callbacks.contact) return true;
  Shape* sA = (Shape*) b3Shape_GetUserData(shapeIdA);
  Shape* sB = (Shape*) b3Shape_GetUserData(shapeIdB);
  if (!sA || !sB || !sA->collider || !sB->collider) return true;

  Contact* c = &world->contact;
  c->colliderA = sA->collider;
  c->colliderB = sB->collider;
  c->shapeA = sA;
  c->shapeB = sB;
  from_b3Vec3(normal, c->normal);
  c->overlap = 0.0f;
  c->pointCount = 1;
  from_b3Pos(point, c->points[0]);
  c->friction = sqrtf(fmaxf(0.0f, sA->collider->friction * sB->collider->friction));
  c->restitution = fmaxf(sA->collider->restitution, sB->collider->restitution);
  c->surfaceVelocity[0] = c->surfaceVelocity[1] = c->surfaceVelocity[2] = 0.0f;
  c->enabled = true;
  c->valid = true;

  world->callbacks.contact(world->callbacks.userdata, world, sA->collider, sB->collider, c);

  bool keep = c->enabled;
  c->valid = false;
  return keep;
}

// ============================================================================
// Module Lifecycle
// ============================================================================

bool lovrPhysicsInit(void (*freeUserdata)(void* object, uintptr_t userdata)) {
  if (!lovrModuleAcquire(&state.ref)) return true;
  state.freeUserdata = freeUserdata;
  lovrModuleReady(&state.ref);
  return true;
}

void lovrPhysicsDestroy(void) {
  if (!lovrModuleRelease(&state.ref)) return;
  state.freeUserdata = NULL;
  lovrModuleReset(&state.ref);
}

// ============================================================================
// World
// ============================================================================

World* lovrWorldCreate(WorldInfo* info) {
  World* world = lovrCalloc(sizeof(World));
  world->ref = 1;
  world->subSteps = (info && info->velocitySteps > 0) ? CLAMP(info->velocitySteps / 2, 1, 8) : 4;
  world->defaultLinearDamping = info ? info->linearDamping : 0.05f;
  world->defaultAngularDamping = info ? info->angularDamping : 0.05f;
  world->defaultIsSleepingAllowed = info ? info->allowSleep : true;
  world->interpolation = 1.0f;
  world->tagCount = info ? MIN(info->tagCount, MAX_TAGS) : 0;
  world->staticTagMask = info ? info->staticTagMask : 0;

  for (uint32_t i = 0; i <= MAX_TAGS; i++) {
    world->tagMask[i] = 0xFFFFFFFFu;
  }
  for (uint32_t i = 0; i < world->tagCount; i++) {
    world->tags[i] = lovrStrdup(info->tags[i]);
  }

  b3WorldDef wdef = b3DefaultWorldDef();
  wdef.gravity = (b3Vec3) { 0.0f, -9.81f, 0.0f };
  wdef.enableSleep = world->defaultIsSleepingAllowed;
  wdef.restitutionThreshold = info ? info->restitutionThreshold : 1.0f;
  wdef.userData = world;
#ifndef LOVR_DISABLE_THREAD
  wdef.workerCount = 4;
  wdef.enqueueTask = box3d_enqueue_task;
  wdef.finishTask = box3d_finish_task;
  wdef.userTaskContext = world;
  mtx_init(&world->lock, mtx_plain);
#else
  wdef.workerCount = 1;
#endif

  world->id = b3CreateWorld(&wdef);
  if (B3_IS_NULL(world->id)) {
    lovrWorldDestroy(world);
    lovrSetError("Failed to create Box3D physics world");
    return NULL;
  }

  return world;
}

void lovrWorldDestroy(void* ref) {
  World* world = (World*) ref;
  lovrWorldDestruct(world);
  for (uint32_t i = 0; i < world->tagCount; i++) {
    lovrFree(world->tags[i]);
  }
#ifndef LOVR_DISABLE_THREAD
  mtx_destroy(&world->lock);
#endif
  lovrFree(world);
}

void lovrWorldDestruct(World* world) {
  if (world->destroyed) return;
  world->destroyed = true;

  while (world->joints) {
    lovrJointDestruct(world->joints);
  }
  while (world->colliders) {
    lovrColliderDestruct(world->colliders);
  }
  if (B3_IS_NON_NULL(world->id) && b3World_IsValid(world->id)) {
    b3DestroyWorld(world->id);
  }
  world->id = b3_nullWorldId;
}

bool lovrWorldIsDestroyed(World* world) {
  return world->destroyed;
}

char** lovrWorldGetTags(World* world, uint32_t* count) {
  *count = world->tagCount;
  return world->tags;
}

uint32_t lovrWorldGetTagMask(World* world, const char* string, size_t length) {
  if (!string || length == 0) return 0xFFFFFFFFu;
  uint32_t mask = 0;
  bool invert = false;
  const char* p = string;
  const char* end = string + length;

  while (p < end) {
    while (p < end && (*p == ' ' || *p == ',' || *p == '\t')) p++;
    if (p >= end) break;
    if (*p == '~') {
      invert = true;
      p++;
    }
    const char* start = p;
    while (p < end && *p != ' ' && *p != ',' && *p != '\t') p++;
    size_t len = (size_t) (p - start);
    if (len == 0) continue;

    bool found = false;
    for (uint32_t i = 0; i < world->tagCount; i++) {
      if (strlen(world->tags[i]) == len && memcmp(world->tags[i], start, len) == 0) {
        mask |= (1u << (i + 1));
        found = true;
        break;
      }
    }
    if (!found && len == 1 && *start == '*') {
      mask = 0xFFFFFFFFu;
    }
  }

  return invert ? ~mask : mask;
}

bool lovrWorldIsTagStatic(World* world, const char* tag, bool* isStatic) {
  uint8_t idx = find_tag_index(world, tag);
  if (idx == 0 || idx == UINT8_MAX) return false;
  *isStatic = (world->staticTagMask & (1u << (idx - 1))) != 0;
  return true;
}

uint32_t lovrWorldGetColliderCount(World* world) {
  return world->colliderCount;
}

uint32_t lovrWorldGetJointCount(World* world) {
  return world->jointCount;
}

Collider* lovrWorldGetColliders(World* world, Collider* collider) {
  return collider ? collider->next : world->colliders;
}

Joint* lovrWorldGetJoints(World* world, Joint* joint) {
  return joint ? joint->worldNode.next : world->joints;
}

void lovrWorldGetGravity(World* world, float gravity[3]) {
  if (world->destroyed) { gravity[0] = gravity[1] = gravity[2] = 0.f; return; }
  from_b3Vec3(b3World_GetGravity(world->id), gravity);
}

void lovrWorldSetGravity(World* world, float gravity[3]) {
  if (world->destroyed) return;
  b3World_SetGravity(world->id, to_b3Vec3(gravity));
}

void lovrWorldUpdate(World* world, float dt) {
  if (world->destroyed || dt <= 0.0f) return;

  // Snapshot pre-step transforms for smooth interpolation
  for (Collider* c = world->colliders; c; c = c->next) {
    if (!c->destroyed && B3_IS_NON_NULL(c->bodyId)) {
      b3WorldTransform t = b3Body_GetTransform(c->bodyId);
      from_b3Pos(t.p, c->lastPosition);
      from_b3Quat(t.q, c->lastOrientation);
    }
  }

  b3World_Step(world->id, dt, (int) world->subSteps);
  world->interpolation = 1.0f;

  // Dispatch contact enter / exit callbacks
  if (world->callbacks.enter || world->callbacks.exit) {
    b3ContactEvents ce = b3World_GetContactEvents(world->id);
    if (world->callbacks.enter) {
      for (int i = 0; i < ce.beginCount; i++) {
        b3ContactBeginTouchEvent ev = ce.beginEvents[i];
        if (!b3Shape_IsValid(ev.shapeIdA) || !b3Shape_IsValid(ev.shapeIdB)) continue;
        Shape* sA = (Shape*) b3Shape_GetUserData(ev.shapeIdA);
        Shape* sB = (Shape*) b3Shape_GetUserData(ev.shapeIdB);
        if (!sA || !sB || !sA->collider || !sB->collider) continue;
        Contact* ct = &world->contact;
        memset(ct, 0, sizeof(*ct));
        ct->colliderA = sA->collider;
        ct->colliderB = sB->collider;
        ct->shapeA = sA;
        ct->shapeB = sB;
        ct->enabled = true;
        ct->valid = true;
        world->callbacks.enter(world->callbacks.userdata, world, sA->collider, sB->collider, ct);
        ct->valid = false;
      }
    }
    if (world->callbacks.exit) {
      for (int i = 0; i < ce.endCount; i++) {
        b3ContactEndTouchEvent ev = ce.endEvents[i];
        if (!b3Shape_IsValid(ev.shapeIdA) || !b3Shape_IsValid(ev.shapeIdB)) continue;
        Shape* sA = (Shape*) b3Shape_GetUserData(ev.shapeIdA);
        Shape* sB = (Shape*) b3Shape_GetUserData(ev.shapeIdB);
        if (!sA || !sB || !sA->collider || !sB->collider) continue;
        world->callbacks.exit(world->callbacks.userdata, world, sA->collider, sB->collider);
      }
    }

    b3SensorEvents se = b3World_GetSensorEvents(world->id);
    if (world->callbacks.enter) {
      for (int i = 0; i < se.beginCount; i++) {
        b3SensorBeginTouchEvent ev = se.beginEvents[i];
        if (!b3Shape_IsValid(ev.sensorShapeId) || !b3Shape_IsValid(ev.visitorShapeId)) continue;
        Shape* sA = (Shape*) b3Shape_GetUserData(ev.sensorShapeId);
        Shape* sB = (Shape*) b3Shape_GetUserData(ev.visitorShapeId);
        if (!sA || !sB || !sA->collider || !sB->collider) continue;
        world->callbacks.enter(world->callbacks.userdata, world, sA->collider, sB->collider, NULL);
      }
    }
    if (world->callbacks.exit) {
      for (int i = 0; i < se.endCount; i++) {
        b3SensorEndTouchEvent ev = se.endEvents[i];
        if (!b3Shape_IsValid(ev.sensorShapeId) || !b3Shape_IsValid(ev.visitorShapeId)) continue;
        Shape* sA = (Shape*) b3Shape_GetUserData(ev.sensorShapeId);
        Shape* sB = (Shape*) b3Shape_GetUserData(ev.visitorShapeId);
        if (!sA || !sB || !sA->collider || !sB->collider) continue;
        world->callbacks.exit(world->callbacks.userdata, world, sA->collider, sB->collider);
      }
    }
  }
}

void lovrWorldInterpolate(World* world, float alpha) {
  world->interpolation = CLAMP(alpha, 0.0f, 1.0f);
}

// Spatial Queries

typedef struct {
  CastCallback* cb;
  void* userdata;
  bool hit;
} RaycastCtx;

static float box3d_cast_cb(b3ShapeId shapeId, b3Pos point, b3Vec3 normal, float fraction,
                           uint64_t userMaterialId, int triangleIndex, int childIndex, void* context) {
  (void) userMaterialId;
  (void) childIndex;
  RaycastCtx* ctx = (RaycastCtx*) context;
  Shape* shape = (Shape*) b3Shape_GetUserData(shapeId);
  if (!shape || !shape->collider) return -1.0f;

  ctx->hit = true;
  if (!ctx->cb) return fraction;

  CastResult res = {
    .collider = shape->collider,
    .shape = shape,
    .triangle = triangleIndex >= 0 ? (uint32_t) triangleIndex : 0u,
    .depth = fraction
  };
  from_b3Pos(point, res.position);
  from_b3Vec3(normal, res.normal);
  return ctx->cb(ctx->userdata, &res);
}

bool lovrWorldRaycast(World* world, float start[3], float end[3], uint32_t filter, CastCallback* callback, void* userdata) {
  if (world->destroyed) return false;
  b3Pos origin = to_b3Pos(start);
  b3Vec3 translation = { end[0] - start[0], end[1] - start[1], end[2] - start[2] };
  b3QueryFilter qf = b3DefaultQueryFilter();
  qf.maskBits = (uint64_t) filter;

  RaycastCtx ctx = { .cb = callback, .userdata = userdata, .hit = false };
  b3World_CastRay(world->id, origin, translation, qf, box3d_cast_cb, &ctx);
  return ctx.hit;
}

static bool build_shape_proxy(Shape* shape, b3Vec3 pts[16], b3ShapeProxy* out) {
  switch (shape->type) {
    case SHAPE_SPHERE:
      pts[0] = (b3Vec3) { 0.f, 0.f, 0.f };
      out->points = pts;
      out->count = 1;
      out->radius = shape->data.sphere.radius;
      return true;
    case SHAPE_CAPSULE: {
      float hl = shape->data.capsule.length * 0.5f;
      pts[0] = (b3Vec3) { 0.f, 0.f, -hl };
      pts[1] = (b3Vec3) { 0.f, 0.f,  hl };
      out->points = pts;
      out->count = 2;
      out->radius = shape->data.capsule.radius;
      return true;
    }
    case SHAPE_BOX: {
      float hx = shape->data.box.dimensions[0] * 0.5f;
      float hy = shape->data.box.dimensions[1] * 0.5f;
      float hz = shape->data.box.dimensions[2] * 0.5f;
      pts[0] = (b3Vec3) { -hx, -hy, -hz };
      pts[1] = (b3Vec3) {  hx, -hy, -hz };
      pts[2] = (b3Vec3) { -hx,  hy, -hz };
      pts[3] = (b3Vec3) {  hx,  hy, -hz };
      pts[4] = (b3Vec3) { -hx, -hy,  hz };
      pts[5] = (b3Vec3) {  hx, -hy,  hz };
      pts[6] = (b3Vec3) { -hx,  hy,  hz };
      pts[7] = (b3Vec3) {  hx,  hy,  hz };
      out->points = pts;
      out->count = 8;
      out->radius = 0.0f;
      return true;
    }
    case SHAPE_CONVEX:
    case SHAPE_CYLINDER: {
      const b3HullData* h = (shape->type == SHAPE_CONVEX) ? shape->data.convex.hull : shape->data.cylinder.hull;
      if (!h) return false;
      const b3Vec3* hp = b3GetHullPoints(h);
      int n = MIN(h->vertexCount, 16);
      float sc = (shape->type == SHAPE_CONVEX) ? shape->data.convex.scale : 1.0f;
      for (int i = 0; i < n; i++) {
        pts[i] = (b3Vec3) { hp[i].x * sc, hp[i].y * sc, hp[i].z * sc };
      }
      out->points = pts;
      out->count = n;
      out->radius = 0.0f;
      return true;
    }
    default:
      return false;
  }
}

bool lovrWorldShapecast(World* world, Shape* shape, float pose[7], float end[3], uint32_t filter, CastCallback* callback, void* userdata) {
  if (world->destroyed || !shape) return false;
  b3Vec3 pts[16];
  b3ShapeProxy proxy;
  if (!build_shape_proxy(shape, pts, &proxy)) return false;

  b3Quat q = to_b3Quat(pose + 3);
  for (int i = 0; i < proxy.count; i++) {
    pts[i] = b3RotateVector(q, pts[i]);
  }

  b3Pos origin = to_b3Pos(pose);
  b3Vec3 translation = { end[0] - pose[0], end[1] - pose[1], end[2] - pose[2] };
  b3QueryFilter qf = b3DefaultQueryFilter();
  qf.maskBits = (uint64_t) filter;

  RaycastCtx ctx = { .cb = callback, .userdata = userdata, .hit = false };
  b3World_CastShape(world->id, origin, &proxy, translation, qf, box3d_cast_cb, &ctx);
  return ctx.hit;
}

typedef struct {
  OverlapCallback* cb;
  void* userdata;
  bool hit;
} OverlapCtx;

static bool box3d_overlap_shape_cb(b3ShapeId shapeId, void* context) {
  OverlapCtx* ctx = (OverlapCtx*) context;
  Shape* shape = (Shape*) b3Shape_GetUserData(shapeId);
  if (!shape || !shape->collider) return true;
  ctx->hit = true;
  if (!ctx->cb) return false;
  OverlapResult res = {
    .collider = shape->collider,
    .shape = shape,
    .triangle = 0,
    .depth = 0.0f
  };
  b3Pos p = b3Body_GetPosition(shape->collider->bodyId);
  from_b3Pos(p, res.position);
  res.normal[0] = 0.f; res.normal[1] = 1.f; res.normal[2] = 0.f;
  float r = ctx->cb(ctx->userdata, &res);
  return r > 0.0f;
}

bool lovrWorldOverlapShape(World* world, Shape* shape, float pose[7], float maxDistance, uint32_t filter, OverlapCallback* callback, void* userdata) {
  if (world->destroyed || !shape) return false;
  b3Vec3 pts[16];
  b3ShapeProxy proxy;
  if (!build_shape_proxy(shape, pts, &proxy)) return false;

  b3Quat q = to_b3Quat(pose + 3);
  for (int i = 0; i < proxy.count; i++) {
    pts[i] = b3RotateVector(q, pts[i]);
  }
  proxy.radius += fmaxf(maxDistance, 0.0f);

  b3QueryFilter qf = b3DefaultQueryFilter();
  qf.maskBits = (uint64_t) filter;
  OverlapCtx ctx = { .cb = callback, .userdata = userdata, .hit = false };
  b3World_OverlapShape(world->id, to_b3Pos(pose), &proxy, qf, box3d_overlap_shape_cb, &ctx);
  return ctx.hit;
}

typedef struct {
  QueryCallback* cb;
  void* userdata;
  bool hit;
} QueryCtx;

static bool box3d_query_cb(b3ShapeId shapeId, void* context) {
  QueryCtx* ctx = (QueryCtx*) context;
  Shape* shape = (Shape*) b3Shape_GetUserData(shapeId);
  if (!shape || !shape->collider) return true;
  ctx->hit = true;
  if (ctx->cb) {
    ctx->cb(ctx->userdata, shape->collider);
  }
  return true;
}

bool lovrWorldQueryBox(World* world, float position[3], float size[3], uint32_t filter, QueryCallback* callback, void* userdata) {
  if (world->destroyed) return false;
  float hx = fabsf(size[0]) * 0.5f;
  float hy = fabsf(size[1]) * 0.5f;
  float hz = fabsf(size[2]) * 0.5f;
  b3AABB aabb = {
    .lowerBound = { position[0] - hx, position[1] - hy, position[2] - hz },
    .upperBound = { position[0] + hx, position[1] + hy, position[2] + hz }
  };
  b3QueryFilter qf = b3DefaultQueryFilter();
  qf.maskBits = (uint64_t) filter;
  QueryCtx ctx = { .cb = callback, .userdata = userdata, .hit = false };
  b3World_OverlapAABB(world->id, aabb, qf, box3d_query_cb, &ctx);
  return ctx.hit;
}

bool lovrWorldQuerySphere(World* world, float position[3], float radius, uint32_t filter, QueryCallback* callback, void* userdata) {
  if (world->destroyed) return false;
  b3Vec3 pt = { 0.f, 0.f, 0.f };
  b3ShapeProxy proxy = { .points = &pt, .count = 1, .radius = fmaxf(radius, 0.0f) };
  b3QueryFilter qf = b3DefaultQueryFilter();
  qf.maskBits = (uint64_t) filter;
  QueryCtx ctx = { .cb = callback, .userdata = userdata, .hit = false };
  b3World_OverlapShape(world->id, to_b3Pos(position), &proxy, qf, box3d_query_cb, &ctx);
  return ctx.hit;
}

static bool set_collision_between(World* world, const char* tag1, const char* tag2, bool enable) {
  uint8_t t1 = find_tag_index(world, tag1);
  uint8_t t2 = find_tag_index(world, tag2);
  if (t1 == UINT8_MAX || t2 == UINT8_MAX) return false;
  if (enable) {
    world->tagMask[t1] |= (1u << t2);
    world->tagMask[t2] |= (1u << t1);
  } else {
    world->tagMask[t1] &= ~(1u << t2);
    world->tagMask[t2] &= ~(1u << t1);
  }
  for (Collider* c = world->colliders; c; c = c->next) {
    if (c->tag == t1 || c->tag == t2) {
      refresh_collider_shapes_filter(c);
    }
  }
  return true;
}

bool lovrWorldDisableCollisionBetween(World* world, const char* tag1, const char* tag2) {
  return set_collision_between(world, tag1, tag2, false);
}

bool lovrWorldEnableCollisionBetween(World* world, const char* tag1, const char* tag2) {
  return set_collision_between(world, tag1, tag2, true);
}

bool lovrWorldIsCollisionEnabledBetween(World* world, const char* tag1, const char* tag2, bool* enabled) {
  uint8_t t1 = find_tag_index(world, tag1);
  uint8_t t2 = find_tag_index(world, tag2);
  if (t1 == UINT8_MAX || t2 == UINT8_MAX) return false;
  *enabled = (world->tagMask[t1] & (1u << t2)) != 0;
  return true;
}

void lovrWorldSetCallbacks(World* world, WorldCallbacks* callbacks) {
  if (callbacks) {
    world->callbacks = *callbacks;
  } else {
    memset(&world->callbacks, 0, sizeof(world->callbacks));
  }
  if (!world->destroyed && B3_IS_NON_NULL(world->id)) {
    b3World_SetCustomFilterCallback(world->id, world->callbacks.filter ? box3d_custom_filter : NULL, world);
    b3World_SetPreSolveCallback(world->id, world->callbacks.contact ? box3d_pre_solve : NULL, world);
    bool wantContact = (world->callbacks.enter || world->callbacks.exit);
    bool wantPreSolve = (world->callbacks.contact != NULL);
    for (Collider* c = world->colliders; c; c = c->next) {
      for (Shape* s = c->shapes; s; s = s->next) {
        if (B3_IS_NON_NULL(s->shapeId) && b3Shape_IsValid(s->shapeId)) {
          b3Shape_EnableContactEvents(s->shapeId, wantContact);
          b3Shape_EnableSensorEvents(s->shapeId, wantContact);
          b3Shape_EnablePreSolveEvents(s->shapeId, wantPreSolve);
        }
      }
    }
  }
}

// ============================================================================
// Collider
// ============================================================================

Collider* lovrColliderCreate(World* world, float position[3], Shape* shape) {
  if (!world || world->destroyed) return NULL;

  Collider* collider = lovrCalloc(sizeof(Collider));
  collider->ref = 1;
  collider->world = world;
  collider->enabled = true;
  collider->sleepingAllowed = world->defaultIsSleepingAllowed;
  collider->automaticMass = true;
  collider->friction = 0.2f;
  collider->restitution = 0.0f;
  collider->dofTranslation[0] = collider->dofTranslation[1] = collider->dofTranslation[2] = true;
  collider->dofRotation[0] = collider->dofRotation[1] = collider->dofRotation[2] = true;
  collider->dofLockJoint = b3_nullJointId;
  memcpy(collider->lastPosition, position, 3 * sizeof(float));
  collider->lastOrientation[0] = 0.f;
  collider->lastOrientation[1] = 0.f;
  collider->lastOrientation[2] = 0.f;
  collider->lastOrientation[3] = 1.f;

  bool isStaticShape = shape && (shape->type == SHAPE_MESH || shape->type == SHAPE_TERRAIN);
  collider->kinematic = isStaticShape;

  b3BodyDef bdef = b3DefaultBodyDef();
  bdef.type = isStaticShape ? b3_staticBody : b3_dynamicBody;
  bdef.position = to_b3Pos(position);
  bdef.rotation = b3Quat_identity;
  bdef.linearDamping = world->defaultLinearDamping;
  bdef.angularDamping = world->defaultAngularDamping;
  bdef.enableSleep = world->defaultIsSleepingAllowed;
  bdef.userData = collider;

  collider->bodyId = b3CreateBody(world->id, &bdef);
  if (B3_IS_NULL(collider->bodyId)) {
    lovrFree(collider);
    lovrSetError("Failed to create Box3D body");
    return NULL;
  }

  // Link into world's collider list
  collider->next = world->colliders;
  if (world->colliders) world->colliders->prev = collider;
  world->colliders = collider;
  world->colliderCount++;
  lovrRetain(world);

  if (shape) {
    lovrColliderAddShape(collider, shape);
  }

  return collider;
}

void lovrColliderDestroy(void* ref) {
  Collider* collider = (Collider*) ref;
  lovrColliderDestruct(collider);
  lovrFree(collider);
}

void lovrColliderDestruct(Collider* collider) {
  if (collider->destroyed) return;
  collider->destroyed = true;

  if (state.freeUserdata && collider->userdata) {
    state.freeUserdata(collider, collider->userdata);
    collider->userdata = 0;
  }

  while (collider->joints) {
    lovrJointDestruct(collider->joints);
  }

  while (collider->shapes) {
    Shape* next = collider->shapes->next;
    detach_shape_from_box3d(collider->shapes, false);
    collider->shapes->collider = NULL;
    collider->shapes->next = NULL;
    lovrRelease(collider->shapes, lovrShapeDestroy);
    collider->shapes = next;
  }

  if (B3_IS_NON_NULL(collider->dofLockJoint) && b3Joint_IsValid(collider->dofLockJoint)) {
    b3DestroyJoint(collider->dofLockJoint, false);
    collider->dofLockJoint = b3_nullJointId;
  }

  if (B3_IS_NON_NULL(collider->bodyId) && b3Body_IsValid(collider->bodyId)) {
    b3DestroyBody(collider->bodyId);
  }
  collider->bodyId = b3_nullBodyId;

  World* world = collider->world;
  if (world) {
    if (collider->prev) collider->prev->next = collider->next;
    else world->colliders = collider->next;
    if (collider->next) collider->next->prev = collider->prev;
    world->colliderCount--;
    collider->world = NULL;
    lovrRelease(world, lovrWorldDestroy);
  }
}

bool lovrColliderIsDestroyed(Collider* collider) {
  return collider->destroyed;
}

uintptr_t lovrColliderGetUserData(Collider* collider) {
  return collider->userdata;
}

void lovrColliderSetUserData(Collider* collider, uintptr_t userdata) {
  if (state.freeUserdata && collider->userdata) {
    state.freeUserdata(collider, collider->userdata);
  }
  collider->userdata = userdata;
}

bool lovrColliderIsEnabled(Collider* collider) {
  return !collider->destroyed && collider->enabled;
}

bool lovrColliderSetEnabled(Collider* collider, bool enable) {
  if (collider->destroyed) return false;
  collider->enabled = enable;
  if (enable) b3Body_Enable(collider->bodyId);
  else b3Body_Disable(collider->bodyId);
  return true;
}

World* lovrColliderGetWorld(Collider* collider) {
  return collider->world;
}

Joint* lovrColliderGetJoints(Collider* collider, Joint* joint) {
  if (!joint) return collider->joints;
  return (joint->colliderA == collider) ? joint->a.next : joint->b.next;
}

Shape* lovrColliderGetShapes(Collider* collider, Shape* shape) {
  return shape ? shape->next : collider->shapes;
}

bool lovrColliderAddShape(Collider* collider, Shape* shape) {
  if (collider->destroyed || !shape || shape->destroyed || shape->collider) return false;
  if (!attach_shape_to_box3d(collider, shape)) return false;
  shape->collider = collider;
  shape->next = collider->shapes;
  collider->shapes = shape;
  lovrRetain(shape);
  return true;
}

bool lovrColliderRemoveShape(Collider* collider, Shape* shape) {
  if (collider->destroyed || !shape || shape->collider != collider) return false;
  Shape** p = &collider->shapes;
  while (*p && *p != shape) p = &(*p)->next;
  if (!*p) return false;
  *p = shape->next;
  shape->next = NULL;
  shape->collider = NULL;
  detach_shape_from_box3d(shape, collider->automaticMass);
  lovrRelease(shape, lovrShapeDestroy);
  return true;
}

const char* lovrColliderGetTag(Collider* collider) {
  if (!collider->world || collider->tag == 0 || collider->tag > collider->world->tagCount) return NULL;
  return collider->world->tags[collider->tag - 1];
}

bool lovrColliderSetTag(Collider* collider, const char* tag) {
  if (collider->destroyed || !collider->world) return false;
  uint8_t idx = find_tag_index(collider->world, tag);
  if (idx == UINT8_MAX) return false;
  collider->tag = idx;
  if (idx > 0 && (collider->world->staticTagMask & (1u << (idx - 1)))) {
    collider->kinematic = true;
    b3Body_SetType(collider->bodyId, b3_staticBody);
  }
  refresh_collider_shapes_filter(collider);
  return true;
}

float lovrColliderGetFriction(Collider* collider) {
  return collider->friction;
}

bool lovrColliderSetFriction(Collider* collider, float friction) {
  if (collider->destroyed) return false;
  collider->friction = fmaxf(friction, 0.0f);
  for (Shape* s = collider->shapes; s; s = s->next) {
    if (B3_IS_NON_NULL(s->shapeId) && b3Shape_IsValid(s->shapeId)) {
      b3Shape_SetFriction(s->shapeId, collider->friction);
    }
  }
  return true;
}

float lovrColliderGetRestitution(Collider* collider) {
  return collider->restitution;
}

bool lovrColliderSetRestitution(Collider* collider, float restitution) {
  if (collider->destroyed) return false;
  collider->restitution = fmaxf(restitution, 0.0f);
  for (Shape* s = collider->shapes; s; s = s->next) {
    if (B3_IS_NON_NULL(s->shapeId) && b3Shape_IsValid(s->shapeId)) {
      b3Shape_SetRestitution(s->shapeId, collider->restitution);
    }
  }
  return true;
}

bool lovrColliderIsKinematic(Collider* collider) {
  return collider->kinematic;
}

bool lovrColliderSetKinematic(Collider* collider, bool kinematic) {
  if (collider->destroyed) return false;
  collider->kinematic = kinematic;
  b3Body_SetType(collider->bodyId, kinematic ? b3_kinematicBody : b3_dynamicBody);
  return true;
}

bool lovrColliderIsSensor(Collider* collider) {
  return collider->sensor;
}

void lovrColliderSetSensor(Collider* collider, bool sensor) {
  if (collider->destroyed || collider->sensor == sensor) return;
  collider->sensor = sensor;
  for (Shape* s = collider->shapes; s; s = s->next) {
    attach_shape_to_box3d(collider, s);
  }
}

bool lovrColliderIsContinuous(Collider* collider) {
  return collider->continuous;
}

bool lovrColliderSetContinuous(Collider* collider, bool continuous) {
  if (collider->destroyed) return false;
  collider->continuous = continuous;
  b3Body_SetBullet(collider->bodyId, continuous);
  return true;
}

float lovrColliderGetGravityScale(Collider* collider) {
  if (collider->destroyed) return 0.f;
  return b3Body_GetGravityScale(collider->bodyId);
}

bool lovrColliderSetGravityScale(Collider* collider, float scale) {
  if (collider->destroyed) return false;
  b3Body_SetGravityScale(collider->bodyId, scale);
  return true;
}

bool lovrColliderIsSleepingAllowed(Collider* collider) {
  return collider->sleepingAllowed;
}

void lovrColliderSetSleepingAllowed(Collider* collider, bool allowed) {
  if (collider->destroyed) return;
  collider->sleepingAllowed = allowed;
  b3Body_EnableSleep(collider->bodyId, allowed);
}

bool lovrColliderIsAwake(Collider* collider) {
  if (collider->destroyed) return false;
  return b3Body_IsAwake(collider->bodyId);
}

bool lovrColliderSetAwake(Collider* collider, bool awake) {
  if (collider->destroyed) return false;
  b3Body_SetAwake(collider->bodyId, awake);
  return true;
}

float lovrColliderGetMass(Collider* collider) {
  if (collider->destroyed) return 0.f;
  return b3Body_GetMass(collider->bodyId);
}

bool lovrColliderSetMass(Collider* collider, float mass) {
  if (collider->destroyed || mass <= 0.f) return false;
  b3MassData md = b3Body_GetMassData(collider->bodyId);
  float scale = md.mass > 1e-6f ? (mass / md.mass) : 1.0f;
  md.mass = mass;
  md.inertia.cx = b3MulSV(scale, md.inertia.cx);
  md.inertia.cy = b3MulSV(scale, md.inertia.cy);
  md.inertia.cz = b3MulSV(scale, md.inertia.cz);
  b3Body_SetMassData(collider->bodyId, md);
  return true;
}

void lovrColliderGetInertia(Collider* collider, float diagonal[3], float rotation[4]) {
  if (collider->destroyed) {
    diagonal[0] = diagonal[1] = diagonal[2] = 0.f;
    rotation[0] = rotation[1] = rotation[2] = 0.f; rotation[3] = 1.f;
    return;
  }
  b3Matrix3 I = b3Body_GetLocalRotationalInertia(collider->bodyId);
  diagonal[0] = I.cx.x;
  diagonal[1] = I.cy.y;
  diagonal[2] = I.cz.z;
  rotation[0] = rotation[1] = rotation[2] = 0.f;
  rotation[3] = 1.f;
}

void lovrColliderSetInertia(Collider* collider, float diagonal[3], float rotation[4]) {
  (void) rotation;
  if (collider->destroyed) return;
  b3MassData md = b3Body_GetMassData(collider->bodyId);
  md.inertia = (b3Matrix3) {
    .cx = { diagonal[0], 0.f, 0.f },
    .cy = { 0.f, diagonal[1], 0.f },
    .cz = { 0.f, 0.f, diagonal[2] }
  };
  b3Body_SetMassData(collider->bodyId, md);
}

void lovrColliderGetCenterOfMass(Collider* collider, float center[3]) {
  if (collider->destroyed) { center[0] = center[1] = center[2] = 0.f; return; }
  from_b3Vec3(b3Body_GetLocalCenter(collider->bodyId), center);
}

bool lovrColliderSetCenterOfMass(Collider* collider, float center[3]) {
  if (collider->destroyed) return false;
  b3MassData md = b3Body_GetMassData(collider->bodyId);
  md.center = to_b3Vec3(center);
  b3Body_SetMassData(collider->bodyId, md);
  return true;
}

bool lovrColliderGetAutomaticMass(Collider* collider) {
  return collider->automaticMass;
}

void lovrColliderSetAutomaticMass(Collider* collider, bool enable) {
  collider->automaticMass = enable;
}

bool lovrColliderResetMassData(Collider* collider) {
  if (collider->destroyed) return false;
  b3Body_ApplyMassFromShapes(collider->bodyId);
  return true;
}

void lovrColliderGetDegreesOfFreedom(Collider* collider, bool translation[3], bool rotation[3]) {
  memcpy(translation, collider->dofTranslation, 3 * sizeof(bool));
  memcpy(rotation, collider->dofRotation, 3 * sizeof(bool));
}

void lovrColliderSetDegreesOfFreedom(Collider* collider, bool translation[3], bool rotation[3]) {
  if (collider->destroyed) return;
  memcpy(collider->dofTranslation, translation, 3 * sizeof(bool));
  memcpy(collider->dofRotation, rotation, 3 * sizeof(bool));
  bool allRotLocked = (!rotation[0] && !rotation[1] && !rotation[2]);
  b3Body_SetFixedRotation(collider->bodyId, allRotLocked);
}

void lovrColliderGetPosition(Collider* collider, float position[3]) {
  if (collider->destroyed) { position[0] = position[1] = position[2] = 0.f; return; }
  b3Pos cur = b3Body_GetPosition(collider->bodyId);
  float alpha = collider->world ? collider->world->interpolation : 1.0f;
  position[0] = collider->lastPosition[0] + ((float) cur.x - collider->lastPosition[0]) * alpha;
  position[1] = collider->lastPosition[1] + ((float) cur.y - collider->lastPosition[1]) * alpha;
  position[2] = collider->lastPosition[2] + ((float) cur.z - collider->lastPosition[2]) * alpha;
}

bool lovrColliderSetPosition(Collider* collider, float position[3]) {
  if (collider->destroyed) return false;
  b3Quat q = b3Body_GetRotation(collider->bodyId);
  b3Body_SetTransform(collider->bodyId, to_b3Pos(position), q);
  memcpy(collider->lastPosition, position, 3 * sizeof(float));
  return true;
}

void lovrColliderGetRawPosition(Collider* collider, float position[3]) {
  if (collider->destroyed) { position[0] = position[1] = position[2] = 0.f; return; }
  from_b3Pos(b3Body_GetPosition(collider->bodyId), position);
}

void lovrColliderGetOrientation(Collider* collider, float orientation[4]) {
  if (collider->destroyed) {
    orientation[0] = orientation[1] = orientation[2] = 0.f; orientation[3] = 1.f;
    return;
  }
  b3Quat cur = b3Body_GetRotation(collider->bodyId);
  float alpha = collider->world ? collider->world->interpolation : 1.0f;
  if (alpha >= 0.9999f) {
    from_b3Quat(cur, orientation);
  } else {
    b3Quat prev = to_b3Quat(collider->lastOrientation);
    b3Quat interp = b3NLerp(prev, cur, alpha);
    from_b3Quat(interp, orientation);
  }
}

bool lovrColliderSetOrientation(Collider* collider, float orientation[4]) {
  if (collider->destroyed) return false;
  b3Pos p = b3Body_GetPosition(collider->bodyId);
  b3Quat q = to_b3Quat(orientation);
  b3Body_SetTransform(collider->bodyId, p, q);
  from_b3Quat(q, collider->lastOrientation);
  return true;
}

void lovrColliderGetPose(Collider* collider, float position[3], float orientation[4]) {
  lovrColliderGetPosition(collider, position);
  lovrColliderGetOrientation(collider, orientation);
}

bool lovrColliderSetPose(Collider* collider, float position[3], float orientation[4]) {
  if (collider->destroyed) return false;
  b3Quat q = to_b3Quat(orientation);
  b3Body_SetTransform(collider->bodyId, to_b3Pos(position), q);
  memcpy(collider->lastPosition, position, 3 * sizeof(float));
  from_b3Quat(q, collider->lastOrientation);
  return true;
}

bool lovrColliderMoveKinematic(Collider* collider, float position[3], float orientation[4], float dt) {
  if (collider->destroyed || dt <= 0.0f) return false;
  b3WorldTransform target = { .p = to_b3Pos(position), .q = to_b3Quat(orientation) };
  b3Body_SetTargetTransform(collider->bodyId, target, dt, true);
  return true;
}

void lovrColliderGetLinearVelocity(Collider* collider, float velocity[3]) {
  if (collider->destroyed) { velocity[0] = velocity[1] = velocity[2] = 0.f; return; }
  from_b3Vec3(b3Body_GetLinearVelocity(collider->bodyId), velocity);
}

bool lovrColliderSetLinearVelocity(Collider* collider, float velocity[3]) {
  if (collider->destroyed) return false;
  b3Body_SetLinearVelocity(collider->bodyId, to_b3Vec3(velocity));
  return true;
}

void lovrColliderGetAngularVelocity(Collider* collider, float velocity[3]) {
  if (collider->destroyed) { velocity[0] = velocity[1] = velocity[2] = 0.f; return; }
  from_b3Vec3(b3Body_GetAngularVelocity(collider->bodyId), velocity);
}

bool lovrColliderSetAngularVelocity(Collider* collider, float velocity[3]) {
  if (collider->destroyed) return false;
  b3Body_SetAngularVelocity(collider->bodyId, to_b3Vec3(velocity));
  return true;
}

float lovrColliderGetLinearDamping(Collider* collider) {
  return collider->destroyed ? 0.f : b3Body_GetLinearDamping(collider->bodyId);
}

void lovrColliderSetLinearDamping(Collider* collider, float damping) {
  if (!collider->destroyed) b3Body_SetLinearDamping(collider->bodyId, damping);
}

float lovrColliderGetAngularDamping(Collider* collider) {
  return collider->destroyed ? 0.f : b3Body_GetAngularDamping(collider->bodyId);
}

void lovrColliderSetAngularDamping(Collider* collider, float damping) {
  if (!collider->destroyed) b3Body_SetAngularDamping(collider->bodyId, damping);
}

bool lovrColliderApplyForce(Collider* collider, float force[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyForceToCenter(collider->bodyId, to_b3Vec3(force), true);
  return true;
}

bool lovrColliderApplyForceAtPosition(Collider* collider, float force[3], float position[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyForce(collider->bodyId, to_b3Vec3(force), to_b3Pos(position), true);
  return true;
}

bool lovrColliderApplyTorque(Collider* collider, float torque[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyTorque(collider->bodyId, to_b3Vec3(torque), true);
  return true;
}

bool lovrColliderApplyLinearImpulse(Collider* collider, float impulse[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyLinearImpulseToCenter(collider->bodyId, to_b3Vec3(impulse), true);
  return true;
}

bool lovrColliderApplyLinearImpulseAtPosition(Collider* collider, float impulse[3], float position[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyLinearImpulse(collider->bodyId, to_b3Vec3(impulse), to_b3Pos(position), true);
  return true;
}

bool lovrColliderApplyAngularImpulse(Collider* collider, float impulse[3]) {
  if (collider->destroyed) return false;
  b3Body_ApplyAngularImpulse(collider->bodyId, to_b3Vec3(impulse), true);
  return true;
}

void lovrColliderGetLocalPoint(Collider* collider, float world[3], float local[3]) {
  if (collider->destroyed) { memcpy(local, world, 3 * sizeof(float)); return; }
  from_b3Vec3(b3Body_GetLocalPoint(collider->bodyId, to_b3Pos(world)), local);
}

void lovrColliderGetWorldPoint(Collider* collider, float local[3], float world[3]) {
  if (collider->destroyed) { memcpy(world, local, 3 * sizeof(float)); return; }
  from_b3Pos(b3Body_GetWorldPoint(collider->bodyId, to_b3Vec3(local)), world);
}

void lovrColliderGetLocalVector(Collider* collider, float world[3], float local[3]) {
  if (collider->destroyed) { memcpy(local, world, 3 * sizeof(float)); return; }
  from_b3Vec3(b3Body_GetLocalVector(collider->bodyId, to_b3Vec3(world)), local);
}

void lovrColliderGetWorldVector(Collider* collider, float local[3], float world[3]) {
  if (collider->destroyed) { memcpy(world, local, 3 * sizeof(float)); return; }
  from_b3Vec3(b3Body_GetWorldVector(collider->bodyId, to_b3Vec3(local)), world);
}

void lovrColliderGetLinearVelocityFromLocalPoint(Collider* collider, float point[3], float velocity[3]) {
  if (collider->destroyed) { velocity[0] = velocity[1] = velocity[2] = 0.f; return; }
  from_b3Vec3(b3Body_GetLocalPointVelocity(collider->bodyId, to_b3Vec3(point)), velocity);
}

void lovrColliderGetLinearVelocityFromWorldPoint(Collider* collider, float point[3], float velocity[3]) {
  if (collider->destroyed) { velocity[0] = velocity[1] = velocity[2] = 0.f; return; }
  from_b3Vec3(b3Body_GetWorldPointVelocity(collider->bodyId, to_b3Pos(point)), velocity);
}

void lovrColliderGetAABB(Collider* collider, float aabb[6]) {
  if (collider->destroyed) { memset(aabb, 0, 6 * sizeof(float)); return; }
  b3AABB b = b3Body_ComputeAABB(collider->bodyId);
  aabb[0] = b.lowerBound.x; aabb[1] = b.upperBound.x;
  aabb[2] = b.lowerBound.y; aabb[3] = b.upperBound.y;
  aabb[4] = b.lowerBound.z; aabb[5] = b.upperBound.z;
}

// ============================================================================
// Contact
// ============================================================================

void lovrContactDestroy(void* ref) {
  (void) ref; // Contact is embedded in World
}

bool lovrContactIsValid(Contact* contact) { return contact && contact->valid; }
Collider* lovrContactGetColliderA(Contact* contact) { return contact->colliderA; }
Collider* lovrContactGetColliderB(Contact* contact) { return contact->colliderB; }
Shape* lovrContactGetShapeA(Contact* contact) { return contact->shapeA; }
Shape* lovrContactGetShapeB(Contact* contact) { return contact->shapeB; }
void lovrContactGetNormal(Contact* contact, float normal[3]) { memcpy(normal, contact->normal, 3 * sizeof(float)); }
float lovrContactGetOverlap(Contact* contact) { return contact->overlap; }
uint32_t lovrContactGetPointCount(Contact* contact) { return contact->pointCount; }
void lovrContactGetPoint(Contact* contact, uint32_t index, float point[3]) {
  if (index < contact->pointCount) memcpy(point, contact->points[index], 3 * sizeof(float));
  else memset(point, 0, 3 * sizeof(float));
}
float lovrContactGetFriction(Contact* contact) { return contact->friction; }
void lovrContactSetFriction(Contact* contact, float friction) { contact->friction = friction; }
float lovrContactGetRestitution(Contact* contact) { return contact->restitution; }
void lovrContactSetRestitution(Contact* contact, float restitution) { contact->restitution = restitution; }
bool lovrContactIsEnabled(Contact* contact) { return contact->enabled; }
void lovrContactSetEnabled(Contact* contact, bool enable) { contact->enabled = enable; }
void lovrContactGetSurfaceVelocity(Contact* contact, float velocity[3]) { memcpy(velocity, contact->surfaceVelocity, 3 * sizeof(float)); }
void lovrContactSetSurfaceVelocity(Contact* contact, float velocity[3]) { memcpy(contact->surfaceVelocity, velocity, 3 * sizeof(float)); }

// ============================================================================
// Shapes
// ============================================================================

static Shape* shape_alloc(ShapeType type) {
  Shape* shape = lovrCalloc(sizeof(Shape));
  shape->ref = 1;
  shape->type = type;
  shape->shapeId = b3_nullShapeId;
  shape->density = 1000.0f;
  shape->rotation[3] = 1.0f;
  return shape;
}

void lovrShapeDestroy(void* ref) {
  Shape* shape = (Shape*) ref;
  lovrShapeDestruct(shape);
  lovrFree(shape);
}

void lovrShapeDestruct(Shape* shape) {
  if (shape->destroyed) return;
  shape->destroyed = true;

  if (state.freeUserdata && shape->userdata) {
    state.freeUserdata(shape, shape->userdata);
    shape->userdata = 0;
  }

  if (shape->collider) {
    lovrColliderRemoveShape(shape->collider, shape);
  } else {
    detach_shape_from_box3d(shape, false);
  }

  if (shape->type == SHAPE_CYLINDER && shape->data.cylinder.hull) {
    b3DestroyHull(shape->data.cylinder.hull);
    shape->data.cylinder.hull = NULL;
  } else if (shape->type == SHAPE_CONVEX && shape->data.convex.ownsHull && shape->data.convex.hull) {
    b3DestroyHull(shape->data.convex.hull);
    shape->data.convex.hull = NULL;
  } else if (shape->type == SHAPE_MESH && shape->data.mesh.ownsMesh && shape->data.mesh.mesh) {
    b3DestroyMesh(shape->data.mesh.mesh);
    shape->data.mesh.mesh = NULL;
  } else if (shape->type == SHAPE_TERRAIN && shape->data.terrain.hf) {
    b3DestroyHeightField(shape->data.terrain.hf);
    shape->data.terrain.hf = NULL;
  }
}

bool lovrShapeIsDestroyed(Shape* shape) { return shape->destroyed; }
ShapeType lovrShapeGetType(Shape* shape) { return shape->type; }
Collider* lovrShapeGetCollider(Shape* shape) { return shape->collider; }
uintptr_t lovrShapeGetUserData(Shape* shape) { return shape->userdata; }
void lovrShapeSetUserData(Shape* shape, uintptr_t userdata) {
  if (state.freeUserdata && shape->userdata) state.freeUserdata(shape, shape->userdata);
  shape->userdata = userdata;
}

float lovrShapeGetVolume(Shape* shape) {
  switch (shape->type) {
    case SHAPE_BOX:
      return shape->data.box.dimensions[0] * shape->data.box.dimensions[1] * shape->data.box.dimensions[2];
    case SHAPE_SPHERE: {
      float r = shape->data.sphere.radius;
      return (4.0f / 3.0f) * (float) M_PI * r * r * r;
    }
    case SHAPE_CAPSULE: {
      float r = shape->data.capsule.radius;
      float l = shape->data.capsule.length;
      return (float) M_PI * r * r * (l + (4.0f / 3.0f) * r);
    }
    case SHAPE_CYLINDER: {
      float r = shape->data.cylinder.radius;
      return (float) M_PI * r * r * shape->data.cylinder.length;
    }
    case SHAPE_CONVEX: {
      float s = shape->data.convex.scale;
      return shape->data.convex.hull ? shape->data.convex.hull->volume * s * s * s : 0.f;
    }
    default:
      return 0.f;
  }
}

float lovrShapeGetDensity(Shape* shape) { return shape->density; }

void lovrShapeSetDensity(Shape* shape, float density) {
  shape->density = fmaxf(density, 0.f);
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    b3Shape_SetDensity(shape->shapeId, shape->density, shape->collider ? shape->collider->automaticMass : false);
  }
}

float lovrShapeGetMass(Shape* shape) {
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    return b3Shape_ComputeMassData(shape->shapeId).mass;
  }
  return lovrShapeGetVolume(shape) * shape->density;
}

void lovrShapeGetInertia(Shape* shape, float diagonal[3], float rotation[4]) {
  rotation[0] = rotation[1] = rotation[2] = 0.f; rotation[3] = 1.f;
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    b3MassData md = b3Shape_ComputeMassData(shape->shapeId);
    diagonal[0] = md.inertia.cx.x;
    diagonal[1] = md.inertia.cy.y;
    diagonal[2] = md.inertia.cz.z;
    return;
  }
  diagonal[0] = diagonal[1] = diagonal[2] = 1.f;
}

void lovrShapeGetCenterOfMass(Shape* shape, float center[3]) {
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    from_b3Vec3(b3Shape_ComputeMassData(shape->shapeId).center, center);
    return;
  }
  memcpy(center, shape->translation, 3 * sizeof(float));
}

void lovrShapeGetOffset(Shape* shape, float position[3], float orientation[4]) {
  memcpy(position, shape->translation, 3 * sizeof(float));
  memcpy(orientation, shape->rotation, 4 * sizeof(float));
}

bool lovrShapeSetOffset(Shape* shape, float position[3], float orientation[4]) {
  memcpy(shape->translation, position, 3 * sizeof(float));
  memcpy(shape->rotation, orientation, 4 * sizeof(float));
  if (shape->collider) {
    return attach_shape_to_box3d(shape->collider, shape);
  }
  return true;
}

void lovrShapeGetPose(Shape* shape, float position[3], float orientation[4]) {
  if (shape->collider && !shape->collider->destroyed) {
    float bp[3], bo[4];
    lovrColliderGetPose(shape->collider, bp, bo);
    b3Quat bq = to_b3Quat(bo);
    b3Vec3 off = b3RotateVector(bq, to_b3Vec3(shape->translation));
    position[0] = bp[0] + off.x;
    position[1] = bp[1] + off.y;
    position[2] = bp[2] + off.z;
    b3Quat sq = b3MulQuat(bq, to_b3Quat(shape->rotation));
    from_b3Quat(sq, orientation);
  } else {
    lovrShapeGetOffset(shape, position, orientation);
  }
}

void lovrShapeGetAABB(Shape* shape, float aabb[6]) {
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    b3AABB b = b3Shape_GetAABB(shape->shapeId);
    aabb[0] = b.lowerBound.x; aabb[1] = b.upperBound.x;
    aabb[2] = b.lowerBound.y; aabb[3] = b.upperBound.y;
    aabb[4] = b.lowerBound.z; aabb[5] = b.upperBound.z;
    return;
  }
  memset(aabb, 0, 6 * sizeof(float));
}

bool lovrShapeContainsPoint(Shape* shape, float point[3]) {
  if (B3_IS_NON_NULL(shape->shapeId) && b3Shape_IsValid(shape->shapeId)) {
    b3Vec3 target = to_b3Vec3(point);
    b3Vec3 closest = b3Shape_GetClosestPoint(shape->shapeId, target);
    b3Vec3 diff = b3Sub(closest, target);
    return b3Dot(diff, diff) < 1e-6f;
  }
  return false;
}

bool lovrShapeRaycast(Shape* shape, float start[3], float end[3], CastResult* hit) {
  if (B3_IS_NULL(shape->shapeId) || !b3Shape_IsValid(shape->shapeId)) return false;
  b3Vec3 tr = { end[0] - start[0], end[1] - start[1], end[2] - start[2] };
  b3WorldCastOutput out = b3Shape_RayCast(shape->shapeId, to_b3Pos(start), tr);
  if (!out.hit) return false;
  if (hit) {
    hit->collider = shape->collider;
    hit->shape = shape;
    hit->triangle = out.triangleIndex >= 0 ? (uint32_t) out.triangleIndex : 0u;
    from_b3Pos(out.point, hit->position);
    from_b3Vec3(out.normal, hit->normal);
    hit->depth = out.fraction;
  }
  return true;
}

// BoxShape
BoxShape* lovrBoxShapeCreate(float dimensions[3]) {
  Shape* s = shape_alloc(SHAPE_BOX);
  memcpy(s->data.box.dimensions, dimensions, 3 * sizeof(float));
  return s;
}
void lovrBoxShapeGetDimensions(BoxShape* shape, float dimensions[3]) {
  memcpy(dimensions, shape->data.box.dimensions, 3 * sizeof(float));
}
bool lovrBoxShapeSetDimensions(BoxShape* shape, float dimensions[3]) {
  memcpy(shape->data.box.dimensions, dimensions, 3 * sizeof(float));
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// SphereShape
SphereShape* lovrSphereShapeCreate(float radius) {
  Shape* s = shape_alloc(SHAPE_SPHERE);
  s->data.sphere.radius = radius;
  return s;
}
float lovrSphereShapeGetRadius(SphereShape* shape) { return shape->data.sphere.radius; }
bool lovrSphereShapeSetRadius(SphereShape* shape, float radius) {
  shape->data.sphere.radius = radius;
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// CapsuleShape
CapsuleShape* lovrCapsuleShapeCreate(float radius, float length) {
  Shape* s = shape_alloc(SHAPE_CAPSULE);
  s->data.capsule.radius = radius;
  s->data.capsule.length = length;
  return s;
}
float lovrCapsuleShapeGetRadius(CapsuleShape* shape) { return shape->data.capsule.radius; }
bool lovrCapsuleShapeSetRadius(CapsuleShape* shape, float radius) {
  shape->data.capsule.radius = radius;
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}
float lovrCapsuleShapeGetLength(CapsuleShape* shape) { return shape->data.capsule.length; }
bool lovrCapsuleShapeSetLength(CapsuleShape* shape, float length) {
  shape->data.capsule.length = length;
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// CylinderShape
CylinderShape* lovrCylinderShapeCreate(float radius, float length) {
  Shape* s = shape_alloc(SHAPE_CYLINDER);
  s->data.cylinder.radius = radius;
  s->data.cylinder.length = length;
  return s;
}
float lovrCylinderShapeGetRadius(CylinderShape* shape) { return shape->data.cylinder.radius; }
bool lovrCylinderShapeSetRadius(CylinderShape* shape, float radius) {
  shape->data.cylinder.radius = radius;
  if (shape->data.cylinder.hull) { b3DestroyHull(shape->data.cylinder.hull); shape->data.cylinder.hull = NULL; }
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}
float lovrCylinderShapeGetLength(CylinderShape* shape) { return shape->data.cylinder.length; }
bool lovrCylinderShapeSetLength(CylinderShape* shape, float length) {
  shape->data.cylinder.length = length;
  if (shape->data.cylinder.hull) { b3DestroyHull(shape->data.cylinder.hull); shape->data.cylinder.hull = NULL; }
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// ConvexShape
ConvexShape* lovrConvexShapeCreate(float points[], uint32_t count, float* scale) {
  if (!points || count < 4) return NULL;
  b3Vec3* pts = lovrMalloc(count * sizeof(b3Vec3));
  for (uint32_t i = 0; i < count; i++) {
    pts[i] = (b3Vec3) { points[i * 3 + 0], points[i * 3 + 1], points[i * 3 + 2] };
  }
  b3HullData* hull = b3CreateHull(pts, (int) count, 64);
  lovrFree(pts);
  if (!hull) return NULL;
  Shape* s = shape_alloc(SHAPE_CONVEX);
  s->data.convex.hull = hull;
  s->data.convex.scale = scale ? *scale : 1.0f;
  s->data.convex.ownsHull = true;
  return s;
}

ConvexShape* lovrConvexShapeClone(ConvexShape* parent, float* scale) {
  if (!parent || parent->type != SHAPE_CONVEX || !parent->data.convex.hull) return NULL;
  Shape* s = shape_alloc(SHAPE_CONVEX);
  s->data.convex.hull = b3CloneHull(parent->data.convex.hull);
  s->data.convex.scale = scale ? *scale : parent->data.convex.scale;
  s->data.convex.ownsHull = true;
  return s;
}

uint32_t lovrConvexShapeGetPointCount(ConvexShape* shape) {
  return shape->data.convex.hull ? (uint32_t) shape->data.convex.hull->vertexCount : 0u;
}

bool lovrConvexShapeGetPoint(ConvexShape* shape, uint32_t index, float point[3]) {
  b3HullData* h = shape->data.convex.hull;
  if (!h || index >= (uint32_t) h->vertexCount) return false;
  const b3Vec3* pts = b3GetHullPoints(h);
  float sc = shape->data.convex.scale;
  point[0] = pts[index].x * sc;
  point[1] = pts[index].y * sc;
  point[2] = pts[index].z * sc;
  return true;
}

uint32_t lovrConvexShapeGetFaceCount(ConvexShape* shape) {
  return shape->data.convex.hull ? (uint32_t) shape->data.convex.hull->faceCount : 0u;
}

uint32_t lovrConvexShapeGetFace(ConvexShape* shape, uint32_t index, uint32_t* pointIndices, uint32_t capacity) {
  b3HullData* h = shape->data.convex.hull;
  if (!h || index >= (uint32_t) h->faceCount) return 0u;
  const b3HullFace* faces = b3GetHullFaces(h);
  const b3HullHalfEdge* edges = b3GetHullEdges(h);
  uint8_t start = faces[index].edge;
  uint8_t cur = start;
  uint32_t n = 0;
  do {
    if (pointIndices && n < capacity) {
      pointIndices[n] = edges[cur].origin;
    }
    n++;
    cur = edges[cur].next;
  } while (cur != start && n < 256);
  return n;
}

void lovrConvexShapeGetScale(ConvexShape* shape, float* scale) { *scale = shape->data.convex.scale; }
bool lovrConvexShapeSetScale(ConvexShape* shape, float* scale) {
  shape->data.convex.scale = *scale;
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// MeshShape
MeshShape* lovrMeshShapeCreate(uint32_t vertexCount, float vertices[], uint32_t indexCount, uint32_t indices[], float* scale) {
  if (!vertices || vertexCount < 3 || !indices || indexCount < 3) return NULL;
  b3Vec3* verts = lovrMalloc(vertexCount * sizeof(b3Vec3));
  for (uint32_t i = 0; i < vertexCount; i++) {
    verts[i] = (b3Vec3) { vertices[i * 3 + 0], vertices[i * 3 + 1], vertices[i * 3 + 2] };
  }
  int32_t* idx = lovrMalloc(indexCount * sizeof(int32_t));
  for (uint32_t i = 0; i < indexCount; i++) idx[i] = (int32_t) indices[i];

  b3MeshDef mdef = {0};
  mdef.vertices = verts;
  mdef.vertexCount = (int) vertexCount;
  mdef.indices = idx;
  mdef.triangleCount = (int) (indexCount / 3);
  mdef.weldVertices = false;
  mdef.useMedianSplit = true;

  b3MeshData* mesh = b3CreateMesh(&mdef, NULL, 0);
  lovrFree(verts);
  lovrFree(idx);
  if (!mesh) return NULL;

  Shape* s = shape_alloc(SHAPE_MESH);
  s->data.mesh.mesh = mesh;
  s->data.mesh.scale = scale ? *scale : 1.0f;
  s->data.mesh.ownsMesh = true;
  return s;
}

MeshShape* lovrMeshShapeClone(MeshShape* parent, float* scale) {
  if (!parent || parent->type != SHAPE_MESH || !parent->data.mesh.mesh) return NULL;
  Shape* s = shape_alloc(SHAPE_MESH);
  s->data.mesh.mesh = parent->data.mesh.mesh;
  s->data.mesh.scale = scale ? *scale : parent->data.mesh.scale;
  s->data.mesh.ownsMesh = false;
  return s;
}

void lovrMeshShapeGetScale(MeshShape* shape, float* scale) { *scale = shape->data.mesh.scale; }
bool lovrMeshShapeSetScale(MeshShape* shape, float* scale) {
  shape->data.mesh.scale = *scale;
  return shape->collider ? attach_shape_to_box3d(shape->collider, shape) : true;
}

// TerrainShape
TerrainShape* lovrTerrainShapeCreate(float* vertices, uint32_t n, float scaleXZ, float scaleY) {
  if (!vertices || n < 2) return NULL;
  float minH = vertices[0], maxH = vertices[0];
  for (uint32_t i = 1; i < n * n; i++) {
    if (vertices[i] < minH) minH = vertices[i];
    if (vertices[i] > maxH) maxH = vertices[i];
  }
  if (maxH - minH < 1e-4f) maxH = minH + 1.0f;

  b3HeightFieldDef hfdef = {0};
  hfdef.heights = vertices;
  hfdef.countX = (int) n;
  hfdef.countZ = (int) n;
  hfdef.scale = (b3Vec3) { scaleXZ / (float) (n - 1), scaleY, scaleXZ / (float) (n - 1) };
  hfdef.globalMinimumHeight = minH;
  hfdef.globalMaximumHeight = maxH;

  b3HeightFieldData* hf = b3CreateHeightField(&hfdef);
  if (!hf) return NULL;

  Shape* s = shape_alloc(SHAPE_TERRAIN);
  s->data.terrain.hf = hf;
  s->data.terrain.scaleXZ = scaleXZ;
  s->data.terrain.scaleY = scaleY;
  s->data.terrain.n = n;
  return s;
}

// ============================================================================
// Joints
// ============================================================================

static Joint* joint_alloc(JointType type, Collider* a, Collider* b, b3JointId jid) {
  World* world = a ? a->world : (b ? b->world : NULL);
  Joint* joint = lovrCalloc(sizeof(Joint));
  joint->ref = 1;
  joint->type = type;
  joint->jointId = jid;
  joint->world = world;
  joint->colliderA = a;
  joint->colliderB = b;
  joint->enabled = true;
  joint->maxMotorPos = INFINITY;
  joint->maxMotorNeg = -INFINITY;

  if (world) {
    joint->worldNode.next = world->joints;
    if (world->joints) world->joints->worldNode.prev = joint;
    world->joints = joint;
    world->jointCount++;
    lovrRetain(world);
  }
  if (a) {
    joint->a.next = a->joints;
    if (a->joints) {
      if (a->joints->colliderA == a) a->joints->a.prev = joint;
      else a->joints->b.prev = joint;
    }
    a->joints = joint;
    lovrRetain(a);
  }
  if (b && b != a) {
    joint->b.next = b->joints;
    if (b->joints) {
      if (b->joints->colliderA == b) b->joints->a.prev = joint;
      else b->joints->b.prev = joint;
    }
    b->joints = joint;
    lovrRetain(b);
  }
  return joint;
}

static void unlink_joint_from_collider(Joint* joint, Collider* c, JointNode* node) {
  (void) joint;
  if (!c) return;
  if (node->prev) {
    if (node->prev->colliderA == c) node->prev->a.next = node->next;
    else node->prev->b.next = node->next;
  } else {
    c->joints = node->next;
  }
  if (node->next) {
    if (node->next->colliderA == c) node->next->a.prev = node->prev;
    else node->next->b.prev = node->prev;
  }
  node->prev = node->next = NULL;
  lovrRelease(c, lovrColliderDestroy);
}

void lovrJointDestroy(void* ref) {
  Joint* joint = (Joint*) ref;
  lovrJointDestruct(joint);
  lovrFree(joint);
}

void lovrJointDestruct(Joint* joint) {
  if (joint->destroyed) return;
  joint->destroyed = true;

  if (state.freeUserdata && joint->userdata) {
    state.freeUserdata(joint, joint->userdata);
    joint->userdata = 0;
  }

  if (B3_IS_NON_NULL(joint->jointId) && b3Joint_IsValid(joint->jointId)) {
    b3DestroyJoint(joint->jointId, true);
  }
  joint->jointId = b3_nullJointId;

  unlink_joint_from_collider(joint, joint->colliderA, &joint->a);
  if (joint->colliderB != joint->colliderA) {
    unlink_joint_from_collider(joint, joint->colliderB, &joint->b);
  }
  joint->colliderA = joint->colliderB = NULL;

  World* world = joint->world;
  if (world) {
    if (joint->worldNode.prev) joint->worldNode.prev->worldNode.next = joint->worldNode.next;
    else world->joints = joint->worldNode.next;
    if (joint->worldNode.next) joint->worldNode.next->worldNode.prev = joint->worldNode.prev;
    world->jointCount--;
    joint->world = NULL;
    lovrRelease(world, lovrWorldDestroy);
  }
}

bool lovrJointIsDestroyed(Joint* joint) { return joint->destroyed; }
JointType lovrJointGetType(Joint* joint) { return joint->type; }
Collider* lovrJointGetColliderA(Joint* joint) { return joint->colliderA; }
Collider* lovrJointGetColliderB(Joint* joint) { return joint->colliderB; }
Joint* lovrJointGetNext(Joint* joint, Collider* collider) {
  return (joint->colliderA == collider) ? joint->a.next : joint->b.next;
}
uintptr_t lovrJointGetUserData(Joint* joint) { return joint->userdata; }
void lovrJointSetUserData(Joint* joint, uintptr_t userdata) {
  if (state.freeUserdata && joint->userdata) state.freeUserdata(joint, joint->userdata);
  joint->userdata = userdata;
}

void lovrJointGetAnchors(Joint* joint, float anchor1[3], float anchor2[3]) {
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId) && b3Joint_IsValid(joint->jointId)) {
    b3Transform fA = b3Joint_GetLocalFrameA(joint->jointId);
    b3Transform fB = b3Joint_GetLocalFrameB(joint->jointId);
    if (joint->colliderA) from_b3Pos(b3Body_GetWorldPoint(joint->colliderA->bodyId, fA.p), anchor1);
    else from_b3Vec3(fA.p, anchor1);
    if (joint->colliderB) from_b3Pos(b3Body_GetWorldPoint(joint->colliderB->bodyId, fB.p), anchor2);
    else from_b3Vec3(fB.p, anchor2);
    return;
  }
  memcpy(anchor1, joint->anchor1, 3 * sizeof(float));
  memcpy(anchor2, joint->anchor2, 3 * sizeof(float));
}

uint32_t lovrJointGetPriority(Joint* joint) { return joint->priority; }
void lovrJointSetPriority(Joint* joint, uint32_t priority) { joint->priority = priority; }
bool lovrJointIsEnabled(Joint* joint) { return !joint->destroyed && joint->enabled; }
void lovrJointSetEnabled(Joint* joint, bool enable) { joint->enabled = enable; }

float lovrJointGetForce(Joint* joint) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return 0.f;
  b3Vec3 f = b3Joint_GetConstraintForce(joint->jointId);
  return b3Length(f);
}

float lovrJointGetTorque(Joint* joint) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return 0.f;
  b3Vec3 t = b3Joint_GetConstraintTorque(joint->jointId);
  return b3Length(t);
}

// WeldJoint
WeldJoint* lovrWeldJointCreate(Collider* a, Collider* b) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3WeldJointDef def = b3DefaultWeldJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  def.base.localFrameA = b3Transform_identity;
  b3Pos posA = b3Body_GetPosition(a->bodyId);
  b3Quat rotA = b3Body_GetRotation(a->bodyId);
  b3Quat rotB = b3Body_GetRotation(b->bodyId);
  def.base.localFrameB.p = b3Body_GetLocalPoint(b->bodyId, posA);
  def.base.localFrameB.q = b3InvMulQuat(rotB, rotA);
  b3JointId jid = b3CreateWeldJoint(a->world->id, &def);
  return B3_IS_NON_NULL(jid) ? joint_alloc(JOINT_WELD, a, b, jid) : NULL;
}

// BallJoint
BallJoint* lovrBallJointCreate(Collider* a, Collider* b, float anchor[3]) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3SphericalJointDef def = b3DefaultSphericalJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  b3Pos wp = to_b3Pos(anchor);
  def.base.localFrameA = (b3Transform) { b3Body_GetLocalPoint(a->bodyId, wp), b3Quat_identity };
  def.base.localFrameB = (b3Transform) { b3Body_GetLocalPoint(b->bodyId, wp), b3Quat_identity };
  b3JointId jid = b3CreateSphericalJoint(a->world->id, &def);
  if (B3_IS_NULL(jid)) return NULL;
  Joint* j = joint_alloc(JOINT_BALL, a, b, jid);
  memcpy(j->anchor1, anchor, 3 * sizeof(float));
  memcpy(j->anchor2, anchor, 3 * sizeof(float));
  return j;
}

// ConeJoint
ConeJoint* lovrConeJointCreate(Collider* a, Collider* b, float anchor[3], float axis[3]) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3SphericalJointDef def = b3DefaultSphericalJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  b3Pos wp = to_b3Pos(anchor);
  b3Vec3 wAxis = to_b3Vec3(axis);
  b3Vec3 locAxisA = b3Body_GetLocalVector(a->bodyId, wAxis);
  b3Vec3 locAxisB = b3Body_GetLocalVector(b->bodyId, wAxis);
  def.base.localFrameA = (b3Transform) { b3Body_GetLocalPoint(a->bodyId, wp), quat_from_axis(locAxisA, 2) };
  def.base.localFrameB = (b3Transform) { b3Body_GetLocalPoint(b->bodyId, wp), quat_from_axis(locAxisB, 2) };
  def.enableConeLimit = true;
  def.coneAngle = (float) M_PI;
  b3JointId jid = b3CreateSphericalJoint(a->world->id, &def);
  if (B3_IS_NULL(jid)) return NULL;
  Joint* j = joint_alloc(JOINT_CONE, a, b, jid);
  memcpy(j->axis, axis, 3 * sizeof(float));
  j->limitMax = (float) M_PI;
  return j;
}

void lovrConeJointGetAxis(ConeJoint* joint, float axis[3]) { memcpy(axis, joint->axis, 3 * sizeof(float)); }
float lovrConeJointGetLimit(ConeJoint* joint) {
  return (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) ? b3SphericalJoint_GetConeLimit(joint->jointId) : joint->limitMax;
}
bool lovrConeJointSetLimit(ConeJoint* joint, float angle) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return false;
  angle = CLAMP(angle, 0.0f, (float) M_PI);
  joint->limitMax = angle;
  b3SphericalJoint_EnableConeLimit(joint->jointId, angle < (float) M_PI);
  b3SphericalJoint_SetConeLimit(joint->jointId, angle);
  return true;
}

// DistanceJoint
DistanceJoint* lovrDistanceJointCreate(Collider* a, Collider* b, float anchor1[3], float anchor2[3]) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3DistanceJointDef def = b3DefaultDistanceJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  b3Pos p1 = to_b3Pos(anchor1);
  b3Pos p2 = to_b3Pos(anchor2);
  def.base.localFrameA = (b3Transform) { b3Body_GetLocalPoint(a->bodyId, p1), b3Quat_identity };
  def.base.localFrameB = (b3Transform) { b3Body_GetLocalPoint(b->bodyId, p2), b3Quat_identity };
  float dx = anchor2[0] - anchor1[0], dy = anchor2[1] - anchor1[1], dz = anchor2[2] - anchor1[2];
  def.length = fmaxf(sqrtf(dx * dx + dy * dy + dz * dz), 1e-3f);
  def.minLength = def.length;
  def.maxLength = def.length;
  b3JointId jid = b3CreateDistanceJoint(a->world->id, &def);
  if (B3_IS_NULL(jid)) return NULL;
  Joint* j = joint_alloc(JOINT_DISTANCE, a, b, jid);
  j->limitMin = def.minLength;
  j->limitMax = def.maxLength;
  return j;
}

void lovrDistanceJointGetLimits(DistanceJoint* joint, float* min, float* max) {
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    *min = b3DistanceJoint_GetMinLength(joint->jointId);
    *max = b3DistanceJoint_GetMaxLength(joint->jointId);
  } else {
    *min = joint->limitMin; *max = joint->limitMax;
  }
}

bool lovrDistanceJointSetLimits(DistanceJoint* joint, float min, float max) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId) || min > max) return false;
  joint->limitMin = min;
  joint->limitMax = max;
  b3DistanceJoint_EnableLimit(joint->jointId, true);
  b3DistanceJoint_SetLengthRange(joint->jointId, fmaxf(min, 1e-4f), fmaxf(max, 1e-4f));
  return true;
}

void lovrDistanceJointGetSpring(DistanceJoint* joint, float* frequency, float* damping) {
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    *frequency = b3DistanceJoint_GetSpringHertz(joint->jointId);
    *damping = b3DistanceJoint_GetSpringDampingRatio(joint->jointId);
  } else {
    *frequency = joint->springFreq; *damping = joint->springDamp;
  }
}

void lovrDistanceJointSetSpring(DistanceJoint* joint, float frequency, float damping) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return;
  joint->springFreq = frequency;
  joint->springDamp = damping;
  b3DistanceJoint_EnableSpring(joint->jointId, frequency > 0.0f);
  b3DistanceJoint_SetSpringHertz(joint->jointId, fmaxf(frequency, 0.0f));
  b3DistanceJoint_SetSpringDampingRatio(joint->jointId, fmaxf(damping, 0.0f));
}

// HingeJoint (Box3D RevoluteJoint, local axis = X)
HingeJoint* lovrHingeJointCreate(Collider* a, Collider* b, float anchor[3], float axis[3]) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3RevoluteJointDef def = b3DefaultRevoluteJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  b3Pos wp = to_b3Pos(anchor);
  b3Vec3 wAxis = to_b3Vec3(axis);
  def.base.localFrameA = (b3Transform) { b3Body_GetLocalPoint(a->bodyId, wp), quat_from_axis(b3Body_GetLocalVector(a->bodyId, wAxis), 0) };
  def.base.localFrameB = (b3Transform) { b3Body_GetLocalPoint(b->bodyId, wp), quat_from_axis(b3Body_GetLocalVector(b->bodyId, wAxis), 0) };
  b3JointId jid = b3CreateRevoluteJoint(a->world->id, &def);
  if (B3_IS_NULL(jid)) return NULL;
  Joint* j = joint_alloc(JOINT_HINGE, a, b, jid);
  memcpy(j->axis, axis, 3 * sizeof(float));
  j->limitMin = -(float) M_PI;
  j->limitMax =  (float) M_PI;
  return j;
}

void lovrHingeJointGetAxis(HingeJoint* joint, float axis[3]) { memcpy(axis, joint->axis, 3 * sizeof(float)); }
float lovrHingeJointGetAngle(HingeJoint* joint) {
  return (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) ? b3RevoluteJoint_GetAngle(joint->jointId) : 0.f;
}
void lovrHingeJointGetLimits(HingeJoint* joint, float* min, float* max) { *min = joint->limitMin; *max = joint->limitMax; }
bool lovrHingeJointSetLimits(HingeJoint* joint, float min, float max) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId) || min > max) return false;
  joint->limitMin = min; joint->limitMax = max;
  b3RevoluteJoint_EnableLimit(joint->jointId, true);
  b3RevoluteJoint_SetLimits(joint->jointId, min, max);
  return true;
}
float lovrHingeJointGetFriction(HingeJoint* joint) { return joint->friction; }
void lovrHingeJointSetFriction(HingeJoint* joint, float friction) { joint->friction = friction; }
MotorMode lovrHingeJointGetMotorMode(HingeJoint* joint) { return joint->motorMode; }
void lovrHingeJointSetMotorMode(HingeJoint* joint, MotorMode mode) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return;
  joint->motorMode = mode;
  b3RevoluteJoint_EnableMotor(joint->jointId, mode == MOTOR_VELOCITY);
  b3RevoluteJoint_EnableSpring(joint->jointId, mode == MOTOR_POSITION || joint->springFreq > 0.f);
}
float lovrHingeJointGetMotorTarget(HingeJoint* joint) { return joint->motorTarget; }
void lovrHingeJointSetMotorTarget(HingeJoint* joint, float target) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return;
  joint->motorTarget = target;
  if (joint->motorMode == MOTOR_VELOCITY) b3RevoluteJoint_SetMotorSpeed(joint->jointId, target);
  else if (joint->motorMode == MOTOR_POSITION) b3RevoluteJoint_SetTargetAngle(joint->jointId, target);
}
void lovrHingeJointGetMotorSpring(HingeJoint* joint, float* frequency, float* damping) { *frequency = joint->motorFreq; *damping = joint->motorDamp; }
void lovrHingeJointSetMotorSpring(HingeJoint* joint, float frequency, float damping) {
  joint->motorFreq = frequency; joint->motorDamp = damping;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3RevoluteJoint_SetSpringHertz(joint->jointId, fmaxf(frequency, 0.f));
    b3RevoluteJoint_SetSpringDampingRatio(joint->jointId, fmaxf(damping, 0.f));
  }
}
void lovrHingeJointGetMaxMotorTorque(HingeJoint* joint, float* positive, float* negative) { *positive = joint->maxMotorPos; *negative = joint->maxMotorNeg; }
void lovrHingeJointSetMaxMotorTorque(HingeJoint* joint, float positive, float negative) {
  joint->maxMotorPos = positive; joint->maxMotorNeg = negative;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3RevoluteJoint_SetMaxMotorTorque(joint->jointId, fmaxf(fabsf(positive), fabsf(negative)));
  }
}
float lovrHingeJointGetMotorTorque(HingeJoint* joint) {
  return (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) ? b3RevoluteJoint_GetMotorTorque(joint->jointId) : 0.f;
}
void lovrHingeJointGetSpring(HingeJoint* joint, float* frequency, float* damping) { *frequency = joint->springFreq; *damping = joint->springDamp; }
void lovrHingeJointSetSpring(HingeJoint* joint, float frequency, float damping) {
  joint->springFreq = frequency; joint->springDamp = damping;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3RevoluteJoint_EnableSpring(joint->jointId, frequency > 0.f);
    b3RevoluteJoint_SetSpringHertz(joint->jointId, fmaxf(frequency, 0.f));
    b3RevoluteJoint_SetSpringDampingRatio(joint->jointId, fmaxf(damping, 0.f));
  }
}

// SliderJoint (Box3D PrismaticJoint, local axis = X)
SliderJoint* lovrSliderJointCreate(Collider* a, Collider* b, float axis[3]) {
  if (!a || !b || a->world != b->world || a->destroyed || b->destroyed) return NULL;
  b3PrismaticJointDef def = b3DefaultPrismaticJointDef();
  def.base.bodyIdA = a->bodyId;
  def.base.bodyIdB = b->bodyId;
  b3Vec3 wAxis = to_b3Vec3(axis);
  b3Pos posA = b3Body_GetPosition(a->bodyId);
  def.base.localFrameA = (b3Transform) { { 0.f, 0.f, 0.f }, quat_from_axis(b3Body_GetLocalVector(a->bodyId, wAxis), 0) };
  def.base.localFrameB = (b3Transform) { b3Body_GetLocalPoint(b->bodyId, posA), quat_from_axis(b3Body_GetLocalVector(b->bodyId, wAxis), 0) };
  b3JointId jid = b3CreatePrismaticJoint(a->world->id, &def);
  if (B3_IS_NULL(jid)) return NULL;
  Joint* j = joint_alloc(JOINT_SLIDER, a, b, jid);
  memcpy(j->axis, axis, 3 * sizeof(float));
  j->limitMin = -INFINITY;
  j->limitMax =  INFINITY;
  return j;
}

void lovrSliderJointGetAxis(SliderJoint* joint, float axis[3]) { memcpy(axis, joint->axis, 3 * sizeof(float)); }
float lovrSliderJointGetPosition(SliderJoint* joint) {
  return (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) ? b3PrismaticJoint_GetTranslation(joint->jointId) : 0.f;
}
void lovrSliderJointGetLimits(SliderJoint* joint, float* min, float* max) { *min = joint->limitMin; *max = joint->limitMax; }
bool lovrSliderJointSetLimits(SliderJoint* joint, float min, float max) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId) || min > max) return false;
  joint->limitMin = min; joint->limitMax = max;
  b3PrismaticJoint_EnableLimit(joint->jointId, isfinite(min) && isfinite(max));
  if (isfinite(min) && isfinite(max)) b3PrismaticJoint_SetLimits(joint->jointId, min, max);
  return true;
}
float lovrSliderJointGetFriction(SliderJoint* joint) { return joint->friction; }
void lovrSliderJointSetFriction(SliderJoint* joint, float friction) { joint->friction = friction; }
MotorMode lovrSliderJointGetMotorMode(SliderJoint* joint) { return joint->motorMode; }
void lovrSliderJointSetMotorMode(SliderJoint* joint, MotorMode mode) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return;
  joint->motorMode = mode;
  b3PrismaticJoint_EnableMotor(joint->jointId, mode == MOTOR_VELOCITY);
  b3PrismaticJoint_EnableSpring(joint->jointId, mode == MOTOR_POSITION || joint->springFreq > 0.f);
}
float lovrSliderJointGetMotorTarget(SliderJoint* joint) { return joint->motorTarget; }
void lovrSliderJointSetMotorTarget(SliderJoint* joint, float target) {
  if (joint->destroyed || B3_IS_NULL(joint->jointId)) return;
  joint->motorTarget = target;
  if (joint->motorMode == MOTOR_VELOCITY) b3PrismaticJoint_SetMotorSpeed(joint->jointId, target);
  else if (joint->motorMode == MOTOR_POSITION) b3PrismaticJoint_SetTargetTranslation(joint->jointId, target);
}
void lovrSliderJointGetMotorSpring(SliderJoint* joint, float* frequency, float* damping) { *frequency = joint->motorFreq; *damping = joint->motorDamp; }
void lovrSliderJointSetMotorSpring(SliderJoint* joint, float frequency, float damping) {
  joint->motorFreq = frequency; joint->motorDamp = damping;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3PrismaticJoint_SetSpringHertz(joint->jointId, fmaxf(frequency, 0.f));
    b3PrismaticJoint_SetSpringDampingRatio(joint->jointId, fmaxf(damping, 0.f));
  }
}
void lovrSliderJointGetMaxMotorForce(SliderJoint* joint, float* positive, float* negative) { *positive = joint->maxMotorPos; *negative = joint->maxMotorNeg; }
void lovrSliderJointSetMaxMotorForce(SliderJoint* joint, float positive, float negative) {
  joint->maxMotorPos = positive; joint->maxMotorNeg = negative;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3PrismaticJoint_SetMaxMotorForce(joint->jointId, fmaxf(fabsf(positive), fabsf(negative)));
  }
}
float lovrSliderJointGetMotorForce(SliderJoint* joint) {
  return (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) ? b3PrismaticJoint_GetMotorForce(joint->jointId) : 0.f;
}
void lovrSliderJointGetSpring(SliderJoint* joint, float* frequency, float* damping) { *frequency = joint->springFreq; *damping = joint->springDamp; }
void lovrSliderJointSetSpring(SliderJoint* joint, float frequency, float damping) {
  joint->springFreq = frequency; joint->springDamp = damping;
  if (!joint->destroyed && B3_IS_NON_NULL(joint->jointId)) {
    b3PrismaticJoint_EnableSpring(joint->jointId, frequency > 0.f);
    b3PrismaticJoint_SetSpringHertz(joint->jointId, fmaxf(frequency, 0.f));
    b3PrismaticJoint_SetSpringDampingRatio(joint->jointId, fmaxf(damping, 0.f));
  }
}
