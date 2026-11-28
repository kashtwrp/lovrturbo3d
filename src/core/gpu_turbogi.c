// LÖVR GPU Backend — TurboGI Software/SIMD Renderer (replaces Vulkan/WebGPU)
// Implements the complete src/core/gpu.h interface backed by src/core/turbogi.c

#include "core/gpu.h"
#include "core/turbogi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Internal Backend Types
// ============================================================================

struct gpu_buffer {
  uint8_t* data;
  uint32_t size;
  gpu_buffer_type type;
};

struct gpu_tree {
  gpu_tree_level type;
  uint32_t capacity;
};

struct gpu_texture {
  uint8_t* data;
  uint32_t width;
  uint32_t height;
  uint32_t depth;
  uint32_t mipmaps;
  uint32_t bytesPerPixel;
  gpu_texture_type type;
  gpu_texture_format format;
  bool isView;
  bool isSurface;
};

struct gpu_sampler {
  gpu_sampler_info info;
};

struct gpu_layout {
  uint32_t count;
};

struct gpu_shader {
  uint32_t pushConstantSize;
};

struct gpu_bundle_pool {
  uint32_t count;
};

struct gpu_bundle {
  gpu_buffer* uniformBuffers[8];
  uint32_t uniformOffsets[8];
};

struct gpu_pipeline {
  gpu_pipeline_type type;
  gpu_draw_mode drawMode;
  gpu_vertex_format vertex;
  gpu_rasterizer_state rasterizer;
  gpu_depth_state depth;
};

struct gpu_tally {
  gpu_tally_type type;
  uint32_t count;
  uint64_t* values;
};

struct gpu_stream {
  gpu_canvas* activeCanvas;
  gpu_pipeline* activePipeline;
  gpu_buffer* vertexBuffers[16];
  uint32_t vertexOffsets[16];
  gpu_buffer* indexBuffer;
  uint32_t indexOffset;
  gpu_index_type indexType;
  gpu_bundle* bundles[4];
  uint32_t dynamicOffsets[16];
  uint8_t pushConstants[256];
  uint32_t pushConstantSize;
  float viewport[4];
  float depthRange[2];
  uint32_t scissor[4];
  bool inRenderPass;
  bool hasDraws;
};

static struct {
  bool initialized;
  gpu_config config;
  tgi_renderer tgi;
  gpu_texture surfaceTexture;
  gpu_stream mainStream;
  uint32_t completedTick;
  uint64_t bufferBytes;
  uint64_t textureBytes;
  char lastError[256];
} state;

static uint32_t format_bpp(gpu_texture_format fmt) {
  switch (fmt) {
    case GPU_FORMAT_R8: return 1;
    case GPU_FORMAT_RG8: case GPU_FORMAT_R16: case GPU_FORMAT_R16F: case GPU_FORMAT_D16: case GPU_FORMAT_RGB565: case GPU_FORMAT_RGB5A1: return 2;
    case GPU_FORMAT_RGBA8: case GPU_FORMAT_BGRA8: case GPU_FORMAT_RG16: case GPU_FORMAT_RG16F: case GPU_FORMAT_R32F:
    case GPU_FORMAT_RGB10A2: case GPU_FORMAT_RG11B10F: case GPU_FORMAT_D24: case GPU_FORMAT_D32F: case GPU_FORMAT_D24S8: return 4;
    case GPU_FORMAT_RGBA16: case GPU_FORMAT_RGBA16F: case GPU_FORMAT_RG32F: case GPU_FORMAT_D32FS8: return 8;
    case GPU_FORMAT_RGBA32F: return 16;
    default: return 4;
  }
}

static void* alloc_mem(size_t size) {
  return state.config.fnAlloc ? state.config.fnAlloc(size) : calloc(1, size);
}

static void free_mem(void* p) {
  if (!p) return;
  if (state.config.fnFree) state.config.fnFree(p);
  else free(p);
}

// ============================================================================
// Object Sizes
// ============================================================================

size_t gpu_sizeof_buffer(void) { return sizeof(gpu_buffer); }
size_t gpu_sizeof_tree(void) { return sizeof(gpu_tree); }
size_t gpu_sizeof_texture(void) { return sizeof(gpu_texture); }
size_t gpu_sizeof_sampler(void) { return sizeof(gpu_sampler); }
size_t gpu_sizeof_layout(void) { return sizeof(gpu_layout); }
size_t gpu_sizeof_shader(void) { return sizeof(gpu_shader); }
size_t gpu_sizeof_bundle_pool(void) { return sizeof(gpu_bundle_pool); }
size_t gpu_sizeof_bundle(void) { return sizeof(gpu_bundle); }
size_t gpu_sizeof_pass(void) { return 64; }
size_t gpu_sizeof_pipeline(void) { return sizeof(gpu_pipeline); }
size_t gpu_sizeof_tally(void) { return sizeof(gpu_tally); }

// ============================================================================
// Buffer
// ============================================================================

bool gpu_buffer_init(gpu_buffer* buffer, gpu_buffer_info* info) {
  memset(buffer, 0, sizeof(*buffer));
  buffer->size = info->size > 0 ? info->size : 16;
  buffer->type = info->type;
  buffer->data = (uint8_t*) alloc_mem(buffer->size);
  if (!buffer->data) return false;
  memset(buffer->data, 0, buffer->size);
  if (info->pointer) *info->pointer = buffer->data;
  state.bufferBytes += buffer->size;
  return true;
}

void gpu_buffer_destroy(gpu_buffer* buffer) {
  if (buffer->data) {
    state.bufferBytes = (state.bufferBytes >= buffer->size) ? (state.bufferBytes - buffer->size) : 0;
    free_mem(buffer->data);
    buffer->data = NULL;
  }
}

gpu_address gpu_buffer_get_address(gpu_buffer* buffer, uint32_t offset) {
  return (gpu_address) (uintptr_t) (buffer->data + offset);
}

void gpu_buffer_flush(gpu_buffer* buffer, uint32_t offset, uint32_t extent) {
  (void) buffer; (void) offset; (void) extent;
}

// ============================================================================
// Tree (Raytracing BVH stub)
// ============================================================================

bool gpu_tree_init(gpu_tree* tree, gpu_tree_info* info) {
  tree->type = info->type;
  tree->capacity = info->capacity;
  return true;
}

void gpu_tree_destroy(gpu_tree* tree) { (void) tree; }
gpu_address gpu_tree_get_address(gpu_tree* tree) { return (gpu_address) (uintptr_t) tree; }

// ============================================================================
// Texture
// ============================================================================

bool gpu_texture_init(gpu_texture* texture, gpu_texture_info* info) {
  memset(texture, 0, sizeof(*texture));
  texture->type = info->type;
  texture->format = info->format;
  texture->width = info->size[0] > 0 ? info->size[0] : 1;
  texture->height = info->size[1] > 0 ? info->size[1] : 1;
  texture->depth = info->size[2] > 0 ? info->size[2] : 1;
  texture->mipmaps = info->mipmaps > 0 ? info->mipmaps : 1;
  texture->bytesPerPixel = format_bpp(info->format);
  size_t bytes = (size_t) texture->width * texture->height * texture->depth * texture->bytesPerPixel;
  texture->data = (uint8_t*) alloc_mem(bytes);
  if (!texture->data) return false;
  memset(texture->data, 0, bytes);
  state.textureBytes += bytes;
  return true;
}

bool gpu_texture_init_view(gpu_texture* texture, gpu_texture_view_info* info) {
  *texture = *info->source;
  texture->isView = true;
  return true;
}

void gpu_texture_destroy(gpu_texture* texture) {
  if (!texture->isView && !texture->isSurface && texture->data) {
    size_t bytes = (size_t) texture->width * texture->height * texture->depth * texture->bytesPerPixel;
    state.textureBytes = (state.textureBytes >= bytes) ? (state.textureBytes - bytes) : 0;
    free_mem(texture->data);
    texture->data = NULL;
  }
}

bool gpu_texture_upload(gpu_texture* texture, gpu_upload_info* info) {
  if (!texture->data || !info || !info->layers || !info->layers[0]) return false;
  uint32_t w = info->extent[0] > 0 ? info->extent[0] : texture->width;
  uint32_t h = info->extent[1] > 0 ? info->extent[1] : texture->height;
  size_t bytes = (size_t) w * h * texture->bytesPerPixel;
  size_t maxBytes = (size_t) texture->width * texture->height * texture->bytesPerPixel;
  if (bytes > maxBytes) bytes = maxBytes;
  memcpy(texture->data, info->layers[0], bytes);
  return true;
}

// ============================================================================
// Surface (Backed by TurboGI Renderer Framebuffer)
// ============================================================================

bool gpu_surface_init(gpu_surface_info* info) {
  uint32_t w = (info && info->width > 0) ? info->width : 640;
  uint32_t h = (info && info->height > 0) ? info->height : 480;
  if (!tgi_resize(&state.tgi, (int) w, (int) h)) return false;

  if (state.surfaceTexture.data) free_mem(state.surfaceTexture.data);
  memset(&state.surfaceTexture, 0, sizeof(state.surfaceTexture));
  state.surfaceTexture.type = GPU_TEXTURE_2D;
  state.surfaceTexture.format = GPU_FORMAT_RGBA8;
  state.surfaceTexture.width = w;
  state.surfaceTexture.height = h;
  state.surfaceTexture.depth = 1;
  state.surfaceTexture.mipmaps = 1;
  state.surfaceTexture.bytesPerPixel = 4;
  state.surfaceTexture.isSurface = true;
  state.surfaceTexture.data = (uint8_t*) alloc_mem((size_t) w * h * 4);
  return state.surfaceTexture.data != NULL;
}

gpu_texture_format gpu_surface_get_format(void) { return GPU_FORMAT_RGBA8; }
bool gpu_surface_is_hdr(void) { return false; }

bool gpu_surface_resize(uint32_t width, uint32_t height) {
  gpu_surface_info info = { .width = width, .height = height };
  return gpu_surface_init(&info);
}

bool gpu_surface_acquire(gpu_texture** texture, uint32_t* width, uint32_t* height) {
  if (!state.surfaceTexture.data) {
    gpu_surface_info info = { .width = (uint32_t) state.tgi.width, .height = (uint32_t) state.tgi.height };
    if (!gpu_surface_init(&info)) return false;
  }
  *texture = &state.surfaceTexture;
  if (width) *width = state.surfaceTexture.width;
  if (height) *height = state.surfaceTexture.height;
  return true;
}

bool gpu_surface_present(void) {
  if (state.surfaceTexture.data) {
    tgi_copy_to_rgba8(&state.tgi, state.surfaceTexture.data, state.tgi.cfg.debug_gi_view);
  }
  return true;
}

// ============================================================================
// Sampler, Layout, Shader, Bundles, Pipeline, Tally
// ============================================================================

bool gpu_sampler_init(gpu_sampler* sampler, gpu_sampler_info* info) { sampler->info = *info; return true; }
void gpu_sampler_destroy(gpu_sampler* sampler) { (void) sampler; }

bool gpu_layout_init(gpu_layout* layout, gpu_layout_info* info) { layout->count = info->count; return true; }
void gpu_layout_destroy(gpu_layout* layout) { (void) layout; }

bool gpu_shader_init(gpu_shader* shader, gpu_shader_info* info) {
  shader->pushConstantSize = info ? info->pushConstantSize : 0;
  return true;
}
void gpu_shader_destroy(gpu_shader* shader) { (void) shader; }

bool gpu_bundle_pool_init(gpu_bundle_pool* pool, gpu_bundle_pool_info* info) {
  pool->count = info->count;
  if (info->bundles && info->contents) {
    for (uint32_t i = 0; i < info->count; i++) {
      gpu_bundle* b = &info->bundles[i];
      gpu_bundle_write(&b, &info->contents[i], 1);
    }
  }
  return true;
}

void gpu_bundle_pool_destroy(gpu_bundle_pool* pool) { (void) pool; }

void gpu_bundle_write(gpu_bundle** bundles, gpu_bundle_info* info, uint32_t count) {
  for (uint32_t i = 0; i < count; i++) {
    gpu_bundle* b = bundles[i];
    memset(b, 0, sizeof(*b));
    for (uint32_t j = 0; j < info[i].count; j++) {
      gpu_binding* bind = &info[i].bindings[j];
      if (bind->number < 8 &&
          (bind->type == GPU_SLOT_UNIFORM_BUFFER || bind->type == GPU_SLOT_UNIFORM_BUFFER_DYNAMIC ||
           bind->type == GPU_SLOT_STORAGE_BUFFER || bind->type == GPU_SLOT_STORAGE_BUFFER_DYNAMIC)) {
        b->uniformBuffers[bind->number] = bind->buffer.object;
        b->uniformOffsets[bind->number] = bind->buffer.offset;
      }
    }
  }
}

bool gpu_pipeline_init_graphics(gpu_pipeline* pipeline, gpu_pipeline_info* info, bool* slow) {
  memset(pipeline, 0, sizeof(*pipeline));
  pipeline->type = GPU_PIPELINE_GRAPHICS;
  pipeline->drawMode = info->drawMode;
  pipeline->vertex = info->vertex;
  pipeline->rasterizer = info->rasterizer;
  pipeline->depth = info->depth;
  if (slow) *slow = false;
  return true;
}

bool gpu_pipeline_init_compute(gpu_pipeline* pipeline, gpu_compute_pipeline_info* info) {
  (void) info;
  memset(pipeline, 0, sizeof(*pipeline));
  pipeline->type = GPU_PIPELINE_COMPUTE;
  return true;
}

void gpu_pipeline_destroy(gpu_pipeline* pipeline) { (void) pipeline; }
void gpu_pipeline_get_cache(void* data, size_t* size) { (void) data; if (size) *size = 0; }

bool gpu_tally_init(gpu_tally* tally, gpu_tally_info* info) {
  tally->type = info->type;
  tally->count = info->count;
  tally->values = (uint64_t*) alloc_mem(info->count * sizeof(uint64_t));
  return tally->values != NULL;
}

void gpu_tally_destroy(gpu_tally* tally) {
  free_mem(tally->values);
  tally->values = NULL;
}

// ============================================================================
// Stream & TurboGI Rasterization Execution
// ============================================================================

gpu_stream* gpu_stream_begin(const char* label) {
  (void) label;
  memset(&state.mainStream, 0, sizeof(state.mainStream));
  return &state.mainStream;
}

bool gpu_stream_end(gpu_stream* stream) { (void) stream; return true; }

void gpu_render_begin(gpu_stream* stream, gpu_canvas* canvas, gpu_timestamp_writes* timestamps) {
  (void) timestamps;
  stream->activeCanvas = canvas;
  stream->inRenderPass = true;
  stream->hasDraws = false;

  if (canvas && canvas->width > 0 && canvas->height > 0) {
    if ((int) canvas->width != state.tgi.width || (int) canvas->height != state.tgi.height) {
      tgi_resize(&state.tgi, (int) canvas->width, (int) canvas->height);
    }
    if (canvas->color[0].load == GPU_LOAD_OP_CLEAR) {
      const float* c = canvas->color[0].clear;
      tgi_clear(&state.tgi, c[0], c[1], c[2], c[3]);
    }
  }
}

void gpu_render_end(gpu_stream* stream, gpu_canvas* canvas, gpu_timestamp_writes* timestamps, int32_t* offsets, uint32_t offsetCount) {
  (void) timestamps; (void) offsets; (void) offsetCount;
  if (stream->hasDraws) {
    tgi_execute_post_pipeline(&state.tgi);
  }
  if (canvas && canvas->color[0].texture && canvas->color[0].texture->data) {
    gpu_texture* dst = canvas->color[0].texture;
    if (dst->format == GPU_FORMAT_RGBA8 && dst->width == (uint32_t) state.tgi.width && dst->height == (uint32_t) state.tgi.height) {
      tgi_copy_to_rgba8(&state.tgi, dst->data, state.tgi.cfg.debug_gi_view);
    }
  }
  stream->inRenderPass = false;
  stream->activeCanvas = NULL;
}

void gpu_compute_begin(gpu_stream* stream, gpu_timestamp_writes* timestamps) { (void) stream; (void) timestamps; }
void gpu_compute_end(gpu_stream* stream, gpu_timestamp_writes* timestamps) { (void) stream; (void) timestamps; }

void gpu_set_viewport(gpu_stream* stream, float viewport[4], float depthRange[2]) {
  memcpy(stream->viewport, viewport, 4 * sizeof(float));
  memcpy(stream->depthRange, depthRange, 2 * sizeof(float));
}

void gpu_set_scissor(gpu_stream* stream, uint32_t scissor[4]) {
  memcpy(stream->scissor, scissor, 4 * sizeof(uint32_t));
}

void gpu_push_constants(gpu_stream* stream, gpu_shader* shader, void* data, uint32_t size) {
  (void) shader;
  uint32_t n = size < sizeof(stream->pushConstants) ? size : (uint32_t) sizeof(stream->pushConstants);
  memcpy(stream->pushConstants, data, n);
  stream->pushConstantSize = n;
}

void gpu_bind_pipeline(gpu_stream* stream, gpu_pipeline* pipeline, gpu_pipeline_type type) {
  (void) type;
  stream->activePipeline = pipeline;
}

void gpu_bind_bundles(gpu_stream* stream, gpu_shader* shader, gpu_bundle** bundles, uint32_t first, uint32_t count, uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
  (void) shader;
  for (uint32_t i = 0; i < count && (first + i) < 4; i++) {
    stream->bundles[first + i] = bundles[i];
  }
  for (uint32_t i = 0; i < dynamicOffsetCount && i < 16; i++) {
    stream->dynamicOffsets[i] = dynamicOffsets[i];
  }
}

void gpu_bind_vertex_buffers(gpu_stream* stream, gpu_buffer** buffers, uint32_t* offsets, uint32_t first, uint32_t count) {
  for (uint32_t i = 0; i < count && (first + i) < 16; i++) {
    stream->vertexBuffers[first + i] = buffers[i];
    stream->vertexOffsets[first + i] = offsets ? offsets[i] : 0;
  }
}

void gpu_bind_index_buffer(gpu_stream* stream, gpu_buffer* buffer, uint32_t offset, gpu_index_type type) {
  stream->indexBuffer = buffer;
  stream->indexOffset = offset;
  stream->indexType = type;
}

// Helper: extract vertices from bound GPU vertex buffers and rasterize into TurboGI G-Buffer
static void execute_turbogi_draw(gpu_stream* stream, uint32_t count, uint32_t firstVertex, bool indexed, uint32_t firstIndex, int32_t baseVertex) {
  if (!stream->activePipeline || stream->activePipeline->drawMode != GPU_DRAW_TRIANGLES) return;
  gpu_buffer* vb = stream->vertexBuffers[0];
  if (!vb || !vb->data || count < 3) return;

  gpu_vertex_format* vf = &stream->activePipeline->vertex;
  uint32_t stride = vf->bufferStrides[0] ? vf->bufferStrides[0] : (uint32_t) sizeof(float) * 8;
  uint32_t maxVerts = (vb->size > stream->vertexOffsets[0]) ? ((vb->size - stream->vertexOffsets[0]) / stride) : 0;
  if (maxVerts == 0) return;

  // Build temporary tgi_vertex array from bound vertex stream (loc 0 = pos, loc 1 = normal, loc 3 = color)
  uint32_t posOff = 0, normOff = 12, colOff = 0;
  bool hasNorm = false, hasCol = false;
  for (uint32_t a = 0; a < vf->attributeCount; a++) {
    if (vf->attributes[a].buffer != 0) continue;
    if (vf->attributes[a].location == 0) posOff = vf->attributes[a].offset;
    else if (vf->attributes[a].location == 1) { normOff = vf->attributes[a].offset; hasNorm = true; }
    else if (vf->attributes[a].location == 3) { colOff = vf->attributes[a].offset; hasCol = true; }
  }

  tgi_vertex* verts = (tgi_vertex*) malloc(maxVerts * sizeof(tgi_vertex));
  if (!verts) return;
  const uint8_t* basePtr = vb->data + stream->vertexOffsets[0];
  for (uint32_t i = 0; i < maxVerts; i++) {
    const uint8_t* vptr = basePtr + i * stride;
    const float* p = (const float*) (vptr + posOff);
    verts[i].pos = (tgi_float3) {{ p[0], p[1], p[2] }};
    if (hasNorm && normOff + 12 <= stride) {
      const float* n = (const float*) (vptr + normOff);
      verts[i].normal = (tgi_float3) {{ n[0], n[1], n[2] }};
    } else {
      verts[i].normal = (tgi_float3) {{ 0.0f, 1.0f, 0.0f }};
    }
    if (hasCol && colOff + 12 <= stride) {
      const float* c = (const float*) (vptr + colOff);
      verts[i].albedo = (tgi_float3) {{ c[0], c[1], c[2] }};
    } else {
      verts[i].albedo = (tgi_float3) {{ 0.78f, 0.78f, 0.78f }};
    }
    verts[i].emissive = (tgi_float3) {{ 0.0f, 0.0f, 0.0f }};
  }

  uint32_t* indices = (uint32_t*) malloc(count * sizeof(uint32_t));
  if (!indices) { free(verts); return; }
  if (indexed && stream->indexBuffer && stream->indexBuffer->data) {
    const uint8_t* ib = stream->indexBuffer->data + stream->indexOffset;
    if (stream->indexType == GPU_INDEX_U16) {
      const uint16_t* s = (const uint16_t*) ib;
      for (uint32_t i = 0; i < count; i++) {
        int32_t idx = (int32_t) s[firstIndex + i] + baseVertex;
        indices[i] = (idx >= 0 && (uint32_t) idx < maxVerts) ? (uint32_t) idx : 0u;
      }
    } else {
      const uint32_t* s = (const uint32_t*) ib;
      for (uint32_t i = 0; i < count; i++) {
        int32_t idx = (int32_t) s[firstIndex + i] + baseVertex;
        indices[i] = (idx >= 0 && (uint32_t) idx < maxVerts) ? (uint32_t) idx : 0u;
      }
    }
  } else {
    for (uint32_t i = 0; i < count; i++) {
      uint32_t idx = firstVertex + i;
      indices[i] = idx < maxVerts ? idx : 0u;
    }
  }

  // Default identity MV + perspective projection if push constants don't supply matrices
  float mv[16] = {
    1,0,0,0,  0,1,0,0,  0,0,1,0,  0,0,-5.0f,1
  };
  float aspect = (float) state.tgi.width / (float) (state.tgi.height > 0 ? state.tgi.height : 1);
  float f = state.tgi.fl;
  float zn = 0.1f, zf = state.tgi.far_plane;
  float proj[16] = {
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (zf + zn) / (zn - zf), -1.0f,
    0, 0, (2.0f * zf * zn) / (zn - zf), 0
  };
  if (stream->pushConstantSize >= 128) {
    memcpy(mv, stream->pushConstants, 64);
    memcpy(proj, stream->pushConstants + 64, 64);
  }

  bool cull = (stream->activePipeline->rasterizer.cullMode == GPU_CULL_BACK);
  tgi_rasterize_triangles(&state.tgi, verts, indices, count, mv, proj, cull);
  stream->hasDraws = true;

  free(indices);
  free(verts);
}

void gpu_draw(gpu_stream* stream, uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t baseInstance) {
  (void) instanceCount; (void) baseInstance;
  execute_turbogi_draw(stream, vertexCount, firstVertex, false, 0, 0);
}

void gpu_draw_indexed(gpu_stream* stream, uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, uint32_t baseVertex, uint32_t baseInstance) {
  (void) instanceCount; (void) baseInstance;
  execute_turbogi_draw(stream, indexCount, 0, true, firstIndex, (int32_t) baseVertex);
}

void gpu_draw_indirect(gpu_stream* stream, gpu_buffer* buffer, uint32_t offset, uint32_t drawCount, uint32_t stride) {
  (void) stream; (void) buffer; (void) offset; (void) drawCount; (void) stride;
}

void gpu_draw_indirect_indexed(gpu_stream* stream, gpu_buffer* buffer, uint32_t offset, uint32_t drawCount, uint32_t stride) {
  (void) stream; (void) buffer; (void) offset; (void) drawCount; (void) stride;
}

void gpu_compute(gpu_stream* stream, uint32_t x, uint32_t y, uint32_t z) { (void) stream; (void) x; (void) y; (void) z; }
void gpu_compute_indirect(gpu_stream* stream, gpu_buffer* buffer, uint32_t offset) { (void) stream; (void) buffer; (void) offset; }

void gpu_copy_buffers(gpu_stream* stream, gpu_buffer* src, gpu_buffer* dst, uint32_t srcOffset, uint32_t dstOffset, uint32_t extent) {
  (void) stream;
  if (!src->data || !dst->data) return;
  if (srcOffset + extent <= src->size && dstOffset + extent <= dst->size) {
    memcpy(dst->data + dstOffset, src->data + srcOffset, extent);
  }
}

void gpu_copy_textures(gpu_stream* stream, gpu_texture* src, gpu_texture* dst, uint32_t srcOffset[4], uint32_t dstOffset[4], uint32_t extent[3]) {
  (void) stream; (void) srcOffset; (void) dstOffset;
  if (!src->data || !dst->data) return;
  size_t bytes = (size_t) extent[0] * extent[1] * src->bytesPerPixel;
  size_t sMax = (size_t) src->width * src->height * src->bytesPerPixel;
  size_t dMax = (size_t) dst->width * dst->height * dst->bytesPerPixel;
  if (bytes > sMax) bytes = sMax;
  if (bytes > dMax) bytes = dMax;
  memcpy(dst->data, src->data, bytes);
}

void gpu_copy_buffer_texture(gpu_stream* stream, gpu_buffer* src, gpu_texture* dst, uint32_t srcOffset, uint32_t dstOffset[4], uint32_t extent[3], uint32_t texelsPerRow) {
  (void) stream; (void) dstOffset; (void) texelsPerRow;
  if (!src->data || !dst->data) return;
  size_t bytes = (size_t) extent[0] * extent[1] * dst->bytesPerPixel;
  if (srcOffset + bytes <= src->size) {
    memcpy(dst->data, src->data + srcOffset, bytes);
  }
}

void gpu_copy_texture_buffer(gpu_stream* stream, gpu_texture* src, gpu_buffer* dst, uint32_t srcOffset[4], uint32_t dstOffset, uint32_t extent[3]) {
  (void) stream; (void) srcOffset;
  if (!src->data || !dst->data) return;
  size_t bytes = (size_t) extent[0] * extent[1] * src->bytesPerPixel;
  if (dstOffset + bytes <= dst->size) {
    memcpy(dst->data + dstOffset, src->data, bytes);
  }
}

void gpu_copy_tally_buffer(gpu_stream* stream, gpu_tally* src, gpu_buffer* dst, uint32_t srcIndex, uint32_t dstOffset, uint32_t count) {
  (void) stream;
  if (src->values && dst->data && dstOffset + count * sizeof(uint64_t) <= dst->size) {
    memcpy(dst->data + dstOffset, src->values + srcIndex, count * sizeof(uint64_t));
  }
}

void gpu_clear_buffer(gpu_stream* stream, gpu_buffer* buffer, uint32_t offset, uint32_t extent, uint32_t value) {
  (void) stream;
  if (!buffer->data || offset + extent > buffer->size) return;
  memset(buffer->data + offset, (int) (value & 0xFF), extent);
}

void gpu_clear_texture(gpu_stream* stream, gpu_texture* texture, float value[4], uint32_t layer, uint32_t layerCount, uint32_t level, uint32_t levelCount) {
  (void) stream; (void) layer; (void) layerCount; (void) level; (void) levelCount;
  if (!texture->data) return;
  if (texture->format == GPU_FORMAT_RGBA8) {
    uint8_t r = (uint8_t) (fminf(fmaxf(value[0], 0.f), 1.f) * 255.f + 0.5f);
    uint8_t g = (uint8_t) (fminf(fmaxf(value[1], 0.f), 1.f) * 255.f + 0.5f);
    uint8_t b = (uint8_t) (fminf(fmaxf(value[2], 0.f), 1.f) * 255.f + 0.5f);
    uint8_t a = (uint8_t) (fminf(fmaxf(value[3], 0.f), 1.f) * 255.f + 0.5f);
    size_t n = (size_t) texture->width * texture->height;
    for (size_t i = 0; i < n; i++) {
      texture->data[i * 4 + 0] = r;
      texture->data[i * 4 + 1] = g;
      texture->data[i * 4 + 2] = b;
      texture->data[i * 4 + 3] = a;
    }
  }
}

void gpu_clear_tally(gpu_stream* stream, gpu_tally* tally, uint32_t index, uint32_t count) {
  (void) stream;
  if (tally->values && index + count <= tally->count) {
    memset(tally->values + index, 0, count * sizeof(uint64_t));
  }
}

void gpu_blit(gpu_stream* stream, gpu_texture* src, gpu_texture* dst, uint32_t srcOffset[4], uint32_t dstOffset[4], uint32_t srcExtent[3], uint32_t dstExtent[3], gpu_filter filter) {
  (void) stream; (void) srcOffset; (void) dstOffset; (void) srcExtent; (void) dstExtent; (void) filter;
  if (src->data && dst->data && src->width == dst->width && src->height == dst->height && src->bytesPerPixel == dst->bytesPerPixel) {
    memcpy(dst->data, src->data, (size_t) src->width * src->height * src->bytesPerPixel);
  }
}

void gpu_build_tree(gpu_stream* stream, gpu_tree* tree, gpu_build_info* info) { (void) stream; (void) tree; (void) info; }
void gpu_sync(gpu_stream* stream, gpu_barrier* barriers, uint32_t count) { (void) stream; (void) barriers; (void) count; }
void gpu_tally_begin(gpu_stream* stream, gpu_tally* tally, uint32_t index) { (void) stream; (void) tally; (void) index; }
void gpu_tally_finish(gpu_stream* stream, gpu_tally* tally, uint32_t index) { (void) stream; (void) tally; (void) index; }
void gpu_xr_acquire(gpu_stream* stream, gpu_texture* texture) { (void) stream; (void) texture; }
void gpu_xr_release(gpu_stream* stream, gpu_texture* texture) { (void) stream; (void) texture; }

// ============================================================================
// Entry & Direct TurboGI Accessor
// ============================================================================

tgi_renderer* gpu_turbogi_get_renderer(void) {
  return &state.tgi;
}

bool gpu_init(gpu_config* config) {
  memset(&state, 0, sizeof(state));
  if (config) state.config = *config;

  tgi_config tcfg = tgi_default_config();
  if (!tgi_init(&state.tgi, 640, 480, &tcfg)) {
    snprintf(state.lastError, sizeof(state.lastError), "Failed to initialize TurboGI renderer");
    return false;
  }

  if (config && config->device) {
    memset(config->device, 0, sizeof(*config->device));
    config->device->discrete = false;
    config->device->deviceId = 0x54474901u; // "TGI1"
    config->device->vendorId = 0x4C4F5652u; // "LOVR"
    snprintf(config->device->deviceName, sizeof(config->device->deviceName),
             "TurboGI Software/SIMD Renderer (AVX2 + OpenMP)");
    config->device->renderer = "TurboGI";
    config->device->subgroupSize = 8;
    config->device->timestampScale = 1.0;
  }

  if (config && config->features) {
    memset(config->features, 0, sizeof(*config->features));
    config->features->sampleCounts = 1;
    for (int f = 0; f < GPU_FORMAT_COUNT; f++) {
      config->features->formats[f][0] = GPU_FEATURE_SAMPLE | GPU_FEATURE_RENDER | GPU_FEATURE_BLIT;
      config->features->formats[f][1] = GPU_FEATURE_SAMPLE | GPU_FEATURE_RENDER | GPU_FEATURE_BLIT;
    }
  }

  if (config && config->limits) {
    memset(config->limits, 0, sizeof(*config->limits));
    config->limits->textureSize2D = 4096;
    config->limits->textureSize3D = 256;
    config->limits->textureSizeCube = 4096;
    config->limits->textureLayers = 64;
    config->limits->renderSize[0] = 4096;
    config->limits->renderSize[1] = 4096;
    config->limits->renderSize[2] = 1;
    config->limits->uniformBuffersPerStage = 8;
    config->limits->storageBuffersPerStage = 8;
    config->limits->sampledTexturesPerStage = 16;
    config->limits->samplersPerStage = 16;
    config->limits->uniformBufferRange = 65536;
    config->limits->storageBufferRange = 16 * 1024 * 1024;
    config->limits->uniformBufferAlign = 16;
    config->limits->storageBufferAlign = 16;
    config->limits->vertexAttributes = 16;
    config->limits->vertexBuffers = 16;
    config->limits->vertexBufferStride = 2048;
    config->limits->vertexShaderOutputs = 16;
    config->limits->pushConstantSize = 256;
    config->limits->instances = 65536;
    config->limits->anisotropy = 1.0f;
    config->limits->pointSize = 1.0f;
  }

  state.initialized = true;
  return true;
}

void gpu_destroy(void) {
  if (!state.initialized) return;
  if (state.surfaceTexture.data) {
    free_mem(state.surfaceTexture.data);
    state.surfaceTexture.data = NULL;
  }
  tgi_destroy(&state.tgi);
  state.initialized = false;
}

char* gpu_get_error(void) {
  return state.lastError[0] ? state.lastError : NULL;
}

bool gpu_get_memory_info(uint64_t* budget, uint64_t* used) {
  if (budget) *budget = 512ULL * 1024 * 1024;
  if (used) *used = state.bufferBytes + state.textureBytes;
  return true;
}

bool gpu_submit(gpu_stream** streams, uint32_t count, uint32_t tick) {
  (void) streams; (void) count;
  state.completedTick = tick;
  return true;
}

bool gpu_is_complete(uint32_t tick) { return tick <= state.completedTick; }
bool gpu_wait_tick(uint32_t tick) { state.completedTick = tick; return true; }
bool gpu_wait_idle(void) { return true; }
