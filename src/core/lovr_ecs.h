// lovr_ecs.h — Tiny Single-Header C17 Sparse-Set + Bitmask ECS
// Inspired by pico_ecs (https://github.com/empyreanx/pico_headers) and data-oriented sparse-set ECS design.
//
// Features:
//   - Single header, zero external dependencies, pure ISO C17
//   - 64-bit component bitmasks (up to 64 component types)
//   - Generational entity IDs (index + generation) preventing stale handle bugs
//   - O(1) entity create/destroy, O(1) component add/remove/get/has via dense sparse sets
//   - Cache-friendly contiguous component storage & system dispatch
//
// Usage:
//   In ONE .c file:
//     #define LOVR_ECS_IMPLEMENTATION
//     #include "core/lovr_ecs.h"

#ifndef LOVR_ECS_H
#define LOVR_ECS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef ECS_MAX_ENTITIES
#define ECS_MAX_ENTITIES 4096
#endif

#ifndef ECS_MAX_COMPONENTS
#define ECS_MAX_COMPONENTS 64
#endif

#ifndef ECS_MAX_SYSTEMS
#define ECS_MAX_SYSTEMS 32
#endif

typedef uint32_t ecs_entity_t;
typedef uint8_t  ecs_comp_t;
typedef uint8_t  ecs_sys_t;
typedef uint64_t ecs_mask_t;

#define ECS_INVALID_ENTITY 0u
#define ECS_INDEX_MASK     0x0000FFFFu
#define ECS_GEN_SHIFT      16u

static inline uint32_t ecs_entity_index(ecs_entity_t e) { return e & ECS_INDEX_MASK; }
static inline uint32_t ecs_entity_gen(ecs_entity_t e)   { return e >> ECS_GEN_SHIFT; }
static inline ecs_entity_t ecs_make_entity(uint32_t idx, uint32_t gen) {
  return (gen << ECS_GEN_SHIFT) | (idx & ECS_INDEX_MASK);
}
static inline ecs_mask_t ecs_bit(ecs_comp_t c) { return (ecs_mask_t) 1ULL << c; }

typedef struct ecs_t ecs_t;

typedef void (*ecs_system_fn)(ecs_t* ecs, const ecs_entity_t* entities, uint32_t count, float dt, void* udata);

typedef struct {
  uint8_t*      dense_data;   // tightly packed component structs
  ecs_entity_t* dense_ents;   // dense_idx -> entity
  uint32_t*     sparse;       // entity_idx -> dense_idx (UINT32_MAX if absent)
  uint32_t      count;
  uint32_t      capacity;
  size_t        elem_size;
  bool          registered;
} ecs_pool_t;

typedef struct {
  ecs_mask_t    require_mask;
  ecs_mask_t    exclude_mask;
  ecs_system_fn fn;
  void*         udata;
  bool          enabled;
} ecs_system_t;

struct ecs_t {
  uint32_t     entity_capacity;
  uint32_t     alive_count;
  uint32_t     free_count;
  uint16_t*    generations;   // generation per slot
  bool*        alive;         // alive flag per slot
  ecs_mask_t*  masks;         // component bitmask per slot
  uint32_t*    free_list;     // recycled slot indices
  ecs_entity_t* alive_list;   // dense list of currently alive entities
  uint32_t*    alive_sparse;  // entity_idx -> index in alive_list
  ecs_entity_t* query_scratch;// reusable scratch buffer for system dispatch

  ecs_pool_t   pools[ECS_MAX_COMPONENTS];
  uint8_t      comp_count;

  ecs_system_t systems[ECS_MAX_SYSTEMS];
  uint8_t      sys_count;
};

// Lifecycle
ecs_t*       ecs_new(uint32_t max_entities);
void         ecs_free(ecs_t* ecs);
void         ecs_reset(ecs_t* ecs);

// Entities
ecs_entity_t ecs_create(ecs_t* ecs);
void         ecs_destroy(ecs_t* ecs, ecs_entity_t e);
bool         ecs_is_alive(const ecs_t* ecs, ecs_entity_t e);
uint32_t     ecs_alive_count(const ecs_t* ecs);
const ecs_entity_t* ecs_alive_entities(const ecs_t* ecs, uint32_t* out_count);

// Components
ecs_comp_t   ecs_register_component(ecs_t* ecs, size_t size);
void*        ecs_add(ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp, const void* init_data);
void         ecs_remove(ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp);
void*        ecs_get(const ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp);
bool         ecs_has(const ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp);
bool         ecs_has_mask(const ecs_t* ecs, ecs_entity_t e, ecs_mask_t mask);

// Systems & Queries
ecs_sys_t    ecs_register_system(ecs_t* ecs, ecs_mask_t require_mask, ecs_mask_t exclude_mask, ecs_system_fn fn, void* udata);
void         ecs_set_system_enabled(ecs_t* ecs, ecs_sys_t sys, bool enabled);
void         ecs_run_system(ecs_t* ecs, ecs_sys_t sys, float dt);
void         ecs_run_all(ecs_t* ecs, float dt);
uint32_t     ecs_query(ecs_t* ecs, ecs_mask_t require_mask, ecs_mask_t exclude_mask, ecs_entity_t* out_entities, uint32_t max_out);

#endif // LOVR_ECS_H

// ============================================================================
// Implementation
// ============================================================================
#ifdef LOVR_ECS_IMPLEMENTATION

#include <stdlib.h>
#include <string.h>

ecs_t* ecs_new(uint32_t max_entities) {
  if (max_entities == 0 || max_entities > 65535u) max_entities = ECS_MAX_ENTITIES;
  ecs_t* ecs = (ecs_t*) calloc(1, sizeof(ecs_t));
  if (!ecs) return NULL;

  ecs->entity_capacity = max_entities;
  ecs->generations   = (uint16_t*) calloc(max_entities, sizeof(uint16_t));
  ecs->alive         = (bool*) calloc(max_entities, sizeof(bool));
  ecs->masks         = (ecs_mask_t*) calloc(max_entities, sizeof(ecs_mask_t));
  ecs->free_list     = (uint32_t*) malloc(max_entities * sizeof(uint32_t));
  ecs->alive_list    = (ecs_entity_t*) malloc(max_entities * sizeof(ecs_entity_t));
  ecs->alive_sparse  = (uint32_t*) malloc(max_entities * sizeof(uint32_t));
  ecs->query_scratch = (ecs_entity_t*) malloc(max_entities * sizeof(ecs_entity_t));

  // Populate free list in reverse so slot 1 is allocated first (slot 0 reserved as invalid)
  ecs->free_count = max_entities - 1u;
  for (uint32_t i = 0; i < ecs->free_count; i++) {
    ecs->free_list[i] = (max_entities - 1u) - i;
  }
  for (uint32_t i = 0; i < max_entities; i++) {
    ecs->generations[i] = 1u;
    ecs->alive_sparse[i] = UINT32_MAX;
  }
  return ecs;
}

void ecs_free(ecs_t* ecs) {
  if (!ecs) return;
  for (uint8_t c = 0; c < ecs->comp_count; c++) {
    free(ecs->pools[c].dense_data);
    free(ecs->pools[c].dense_ents);
    free(ecs->pools[c].sparse);
  }
  free(ecs->generations);
  free(ecs->alive);
  free(ecs->masks);
  free(ecs->free_list);
  free(ecs->alive_list);
  free(ecs->alive_sparse);
  free(ecs->query_scratch);
  free(ecs);
}

void ecs_reset(ecs_t* ecs) {
  if (!ecs) return;
  ecs->alive_count = 0;
  ecs->free_count = ecs->entity_capacity - 1u;
  for (uint32_t i = 0; i < ecs->free_count; i++) {
    ecs->free_list[i] = (ecs->entity_capacity - 1u) - i;
  }
  memset(ecs->alive, 0, ecs->entity_capacity * sizeof(bool));
  memset(ecs->masks, 0, ecs->entity_capacity * sizeof(ecs_mask_t));
  for (uint32_t i = 0; i < ecs->entity_capacity; i++) {
    ecs->generations[i]++;
    if (ecs->generations[i] == 0) ecs->generations[i] = 1u;
    ecs->alive_sparse[i] = UINT32_MAX;
  }
  for (uint8_t c = 0; c < ecs->comp_count; c++) {
    ecs->pools[c].count = 0;
    for (uint32_t i = 0; i < ecs->entity_capacity; i++) {
      ecs->pools[c].sparse[i] = UINT32_MAX;
    }
  }
}

ecs_entity_t ecs_create(ecs_t* ecs) {
  if (!ecs || ecs->free_count == 0) return ECS_INVALID_ENTITY;
  uint32_t idx = ecs->free_list[--ecs->free_count];
  ecs->alive[idx] = true;
  ecs->masks[idx] = 0ULL;
  ecs_entity_t e = ecs_make_entity(idx, ecs->generations[idx]);
  ecs->alive_sparse[idx] = ecs->alive_count;
  ecs->alive_list[ecs->alive_count++] = e;
  return e;
}

bool ecs_is_alive(const ecs_t* ecs, ecs_entity_t e) {
  if (!ecs || e == ECS_INVALID_ENTITY) return false;
  uint32_t idx = ecs_entity_index(e);
  if (idx == 0 || idx >= ecs->entity_capacity) return false;
  return ecs->alive[idx] && ecs->generations[idx] == (uint16_t) ecs_entity_gen(e);
}

void ecs_destroy(ecs_t* ecs, ecs_entity_t e) {
  if (!ecs_is_alive(ecs, e)) return;
  uint32_t idx = ecs_entity_index(e);

  // Remove all attached components
  ecs_mask_t mask = ecs->masks[idx];
  for (uint8_t c = 0; c < ecs->comp_count && mask; c++) {
    if (mask & ecs_bit(c)) {
      ecs_remove(ecs, e, c);
      mask &= ~ecs_bit(c);
    }
  }

  // Swap-remove from alive_list
  uint32_t dense_pos = ecs->alive_sparse[idx];
  uint32_t last_pos = --ecs->alive_count;
  if (dense_pos != last_pos) {
    ecs_entity_t moved = ecs->alive_list[last_pos];
    ecs->alive_list[dense_pos] = moved;
    ecs->alive_sparse[ecs_entity_index(moved)] = dense_pos;
  }
  ecs->alive_sparse[idx] = UINT32_MAX;
  ecs->alive[idx] = false;
  ecs->masks[idx] = 0ULL;
  ecs->generations[idx]++;
  if (ecs->generations[idx] == 0) ecs->generations[idx] = 1u;
  ecs->free_list[ecs->free_count++] = idx;
}

uint32_t ecs_alive_count(const ecs_t* ecs) {
  return ecs ? ecs->alive_count : 0u;
}

const ecs_entity_t* ecs_alive_entities(const ecs_t* ecs, uint32_t* out_count) {
  if (out_count) *out_count = ecs ? ecs->alive_count : 0u;
  return ecs ? ecs->alive_list : NULL;
}

ecs_comp_t ecs_register_component(ecs_t* ecs, size_t size) {
  if (!ecs || ecs->comp_count >= ECS_MAX_COMPONENTS || size == 0) return UINT8_MAX;
  ecs_comp_t id = ecs->comp_count++;
  ecs_pool_t* pool = &ecs->pools[id];
  pool->elem_size = size;
  pool->capacity = ecs->entity_capacity;
  pool->count = 0;
  pool->dense_data = (uint8_t*) calloc(pool->capacity, size);
  pool->dense_ents = (ecs_entity_t*) calloc(pool->capacity, sizeof(ecs_entity_t));
  pool->sparse = (uint32_t*) malloc(ecs->entity_capacity * sizeof(uint32_t));
  for (uint32_t i = 0; i < ecs->entity_capacity; i++) pool->sparse[i] = UINT32_MAX;
  pool->registered = true;
  return id;
}

void* ecs_add(ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp, const void* init_data) {
  if (!ecs_is_alive(ecs, e) || comp >= ecs->comp_count) return NULL;
  uint32_t idx = ecs_entity_index(e);
  ecs_pool_t* pool = &ecs->pools[comp];

  uint32_t d = pool->sparse[idx];
  if (d == UINT32_MAX) {
    d = pool->count++;
    pool->sparse[idx] = d;
    pool->dense_ents[d] = e;
    ecs->masks[idx] |= ecs_bit(comp);
  }
  void* dst = pool->dense_data + (size_t) d * pool->elem_size;
  if (init_data) memcpy(dst, init_data, pool->elem_size);
  else memset(dst, 0, pool->elem_size);
  return dst;
}

void ecs_remove(ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp) {
  if (!ecs_is_alive(ecs, e) || comp >= ecs->comp_count) return;
  uint32_t idx = ecs_entity_index(e);
  ecs_pool_t* pool = &ecs->pools[comp];
  uint32_t d = pool->sparse[idx];
  if (d == UINT32_MAX) return;

  uint32_t last = --pool->count;
  if (d != last) {
    memcpy(pool->dense_data + (size_t) d * pool->elem_size,
           pool->dense_data + (size_t) last * pool->elem_size,
           pool->elem_size);
    ecs_entity_t moved = pool->dense_ents[last];
    pool->dense_ents[d] = moved;
    pool->sparse[ecs_entity_index(moved)] = d;
  }
  pool->sparse[idx] = UINT32_MAX;
  ecs->masks[idx] &= ~ecs_bit(comp);
}

void* ecs_get(const ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp) {
  if (!ecs_is_alive(ecs, e) || comp >= ecs->comp_count) return NULL;
  uint32_t d = ecs->pools[comp].sparse[ecs_entity_index(e)];
  if (d == UINT32_MAX) return NULL;
  return ecs->pools[comp].dense_data + (size_t) d * ecs->pools[comp].elem_size;
}

bool ecs_has(const ecs_t* ecs, ecs_entity_t e, ecs_comp_t comp) {
  if (!ecs_is_alive(ecs, e) || comp >= ecs->comp_count) return false;
  return (ecs->masks[ecs_entity_index(e)] & ecs_bit(comp)) != 0ULL;
}

bool ecs_has_mask(const ecs_t* ecs, ecs_entity_t e, ecs_mask_t mask) {
  if (!ecs_is_alive(ecs, e)) return false;
  return (ecs->masks[ecs_entity_index(e)] & mask) == mask;
}

ecs_sys_t ecs_register_system(ecs_t* ecs, ecs_mask_t require_mask, ecs_mask_t exclude_mask, ecs_system_fn fn, void* udata) {
  if (!ecs || ecs->sys_count >= ECS_MAX_SYSTEMS || !fn) return UINT8_MAX;
  ecs_sys_t id = ecs->sys_count++;
  ecs->systems[id] = (ecs_system_t) {
    .require_mask = require_mask,
    .exclude_mask = exclude_mask,
    .fn = fn,
    .udata = udata,
    .enabled = true
  };
  return id;
}

void ecs_set_system_enabled(ecs_t* ecs, ecs_sys_t sys, bool enabled) {
  if (ecs && sys < ecs->sys_count) ecs->systems[sys].enabled = enabled;
}

uint32_t ecs_query(ecs_t* ecs, ecs_mask_t require_mask, ecs_mask_t exclude_mask, ecs_entity_t* out_entities, uint32_t max_out) {
  if (!ecs || !out_entities || max_out == 0) return 0u;
  uint32_t n = 0;
  for (uint32_t i = 0; i < ecs->alive_count && n < max_out; i++) {
    ecs_entity_t e = ecs->alive_list[i];
    ecs_mask_t m = ecs->masks[ecs_entity_index(e)];
    if ((m & require_mask) == require_mask && (m & exclude_mask) == 0ULL) {
      out_entities[n++] = e;
    }
  }
  return n;
}

void ecs_run_system(ecs_t* ecs, ecs_sys_t sys, float dt) {
  if (!ecs || sys >= ecs->sys_count) return;
  ecs_system_t* s = &ecs->systems[sys];
  if (!s->enabled || !s->fn) return;
  uint32_t count = ecs_query(ecs, s->require_mask, s->exclude_mask, ecs->query_scratch, ecs->entity_capacity);
  s->fn(ecs, ecs->query_scratch, count, dt, s->udata);
}

void ecs_run_all(ecs_t* ecs, float dt) {
  if (!ecs) return;
  for (uint8_t i = 0; i < ecs->sys_count; i++) {
    ecs_run_system(ecs, i, dt);
  }
}

#endif // LOVR_ECS_IMPLEMENTATION
