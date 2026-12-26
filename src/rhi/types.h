#pragma once
#include "core/types.h"
#include <variant>
#include <type_traits>

constexpr u32 RG_INVALID_ID = UINT32_MAX;

// Opaque handle to a raw GPU memory block allocated by IRHIAllocator.
struct RHIMemoryBlock {
  u32   id     = 0;
  u64   size   = 0;
  void* handle = nullptr;
};

// Pixel-space sub-rectangle.
struct RHIRect {
  u32 x      = 0;
  u32 y      = 0;
  u32 width  = 0;
  u32 height = 0;
};

// Backend-agnostic memory type. Maps to Vulkan memoryTypeIndex / D3D12 heap type / Metal storage mode.
// Declared per-resource at create() / import() time. plan() groups transient resources by type.
constexpr u32 MAX_RHI_MEMORY_TYPE_INDEX = 2;

enum RHIMemoryType : u32 {
  RHI_MEMORY_GPU_ONLY   = 0,  // device-local: render targets, depth, GPU-only buffers
  RHI_MEMORY_CPU_TO_GPU = 1,  // host-visible + coherent: staging buffers, per-frame uniforms
  RHI_MEMORY_GPU_TO_CPU = 2,  // host-visible + cached: readback buffers
};

// Whether a GPU resource is a texture or a buffer.
enum RHIResourceKind : u32 {
  RHI_RESOURCE_TEXTURE = 0,
  RHI_RESOURCE_BUFFER  = 1,
};

// GPU queue families. Each pass is assigned one; cross-queue resources need ownership transfers.
// RHI_QUEUE_IGNORED: no ownership transfer — maps to VK_QUEUE_FAMILY_IGNORED, ignored on Metal/D3D12.
enum RHIQueueType : u32 {
  RHI_QUEUE_GRAPHICS      = 0,
  RHI_QUEUE_COMPUTE       = 1,
  RHI_QUEUE_ASYNC_COMPUTE = 2,
  RHI_QUEUE_TRANSFER      = 3,
  RHI_QUEUE_IGNORED       = 0xFFFFFFFFu,
};

// Bitmask of RHIQueueType values — tracks which queues access a resource.
using RHIQueueMask = u32;
inline RHIQueueMask rhi_queue_bit(RHIQueueType q)      { return 1u << static_cast<u32>(q); }
inline bool         rhi_is_cross_queue(RHIQueueMask m)  { return m != 0 && (m & (m - 1)) != 0; }

// How a pass accesses a resource. Declared on every read/write; drives barrier generation.
enum RHIUsage : u32 {
  RHI_USAGE_NONE               = 0,
  RHI_USAGE_COLOR_ATTACHMENT   = 1 << 0,
  RHI_USAGE_DEPTH_ATTACHMENT   = 1 << 1,
  RHI_USAGE_SAMPLED_TEXTURE    = 1 << 2,
  RHI_USAGE_STORAGE_TEXTURE    = 1 << 3,
  RHI_USAGE_TRANSFER_SRC       = 1 << 4,
  RHI_USAGE_TRANSFER_DST       = 1 << 5,
  RHI_USAGE_VERTEX_BUFFER      = 1 << 6,
  RHI_USAGE_INDEX_BUFFER       = 1 << 7,
  RHI_USAGE_UNIFORM_BUFFER     = 1 << 8,
  RHI_USAGE_PRESENT_SRC        = 1 << 9,  // handed off to the presentation engine; terminal usage, nothing may follow it this frame
  RHI_USAGE_STORAGE_BUFFER     = 1 << 10,
  RHI_USAGE_STAGING_BUFFER     = 1 << 11,
};

// Transition: normal usage change. Aliasing: memory reuse — receiver starts from UNDEFINED layout.
enum RHIBarrierKind : u32 {
  RHI_BARRIER_TRANSITION = 0,
  RHI_BARRIER_ALIASING   = 1,
};

// Pass type forwarded to IRHIBackend::beginPass — lets the backend pick the right Vk call.
enum RHIPassType : u32 {
  RHI_PASS_RASTER  = 0,  // vkCmdBeginRendering
  RHI_PASS_COMPUTE = 1,  // debug marker or nothing
  RHI_PASS_COPY    = 2,  // debug marker or nothing
};

// Barrier description passed to IRHIBackend::emitBarrier(). Built by execute() from RGBarrier.
// src/dst_queue: use RHI_QUEUE_IGNORED for barriers with no queue ownership transfer.
// The backend translates RHIQueueType to its API-specific queue family index.
struct RHIBarrierInfo {
  void*           handle;        // VkImage or VkBuffer cast to void*
  u32             resource_id;   // for debug/logging
  RHIResourceKind resource_kind; // TEXTURE or BUFFER — determines which Vk barrier struct to fill
  RHIUsage        before_usage;
  RHIUsage        after_usage;
  RHIBarrierKind  kind;
  RHIQueueType    src_queue;     // RHI_QUEUE_IGNORED = no ownership transfer
  RHIQueueType    dst_queue;
};

enum RHITextureFormat : u32 {
  RHI_FORMAT_UNDEFINED = 0,
  RHI_FORMAT_RGBA8_UNORM,
  RHI_FORMAT_BGRA8_SRGB,
  RHI_FORMAT_RGBA16_FLOAT,
  RHI_FORMAT_D32_FLOAT,
};

struct RHITextureDesc {
  u32 width;
  u32 height;
  u32 depth;
  u32 mipLevels;
  u32 arrayLayers;
  RHITextureFormat format = RHI_FORMAT_RGBA8_UNORM;
  u32 usage = 0;
};

struct RHIBufferDesc {
  u64 size;
  u32 usage = 0;
};

struct RHIMemoryRequirements {
  u64 size;
  u64 alignment;
};

using RHIResourceDesc = std::variant<RHITextureDesc, RHIBufferDesc>;

// RHIResourceKind doubles as RHIResourceDesc's variant index. These assert the two stay in
// lockstep by construction — reordering the variant without updating the enum (or vice versa)
// fails to compile here instead of silently picking the wrong desc type at runtime.
static_assert(std::is_same_v<std::variant_alternative_t<RHI_RESOURCE_TEXTURE, RHIResourceDesc>, RHITextureDesc>,
              "RHI_RESOURCE_TEXTURE must match RHITextureDesc's position in RHIResourceDesc");
static_assert(std::is_same_v<std::variant_alternative_t<RHI_RESOURCE_BUFFER, RHIResourceDesc>, RHIBufferDesc>,
              "RHI_RESOURCE_BUFFER must match RHIBufferDesc's position in RHIResourceDesc");

inline RHIResourceKind rhi_kind_of(const RHIResourceDesc& desc) {
  return static_cast<RHIResourceKind>(desc.index());
}

enum RHIShaderStage : u32 {
  RHI_SHADER_STAGE_VERTEX   = 1 << 0,
  RHI_SHADER_STAGE_FRAGMENT = 1 << 1,
  RHI_SHADER_STAGE_COMPUTE  = 1 << 2,
};

// Per-channel format of one vertex attribute. Distinct from RHITextureFormat: these are
// raw shader-input channels (floats), not pixel formats.
enum RHIVertexFormat : u32 {
  RHI_VERTEX_FLOAT2,
  RHI_VERTEX_FLOAT3,
  RHI_VERTEX_FLOAT4,
};

struct RHIVertexAttribute {
  u32            location; // matches `layout(location = N)` in the vertex shader
  u32            offset;   // byte offset within one vertex
  RHIVertexFormat format;
};

constexpr u32 RHI_MAX_COLOR_ATTACHMENTS = 8;

enum RHICullMode : u32 {
  RHI_CULL_BACK  = 0,
  RHI_CULL_NONE  = 1,
  RHI_CULL_FRONT = 2,
};

// Describes a single raster pipeline.
struct RHIPipelineDesc {
  const char*                vertexShaderPath;
  const char*                fragmentShaderPath;
  RHITextureFormat           colorFormats[RHI_MAX_COLOR_ATTACHMENTS] = { RHI_FORMAT_UNDEFINED };
  u32                        colorAttachmentCount = 0;
  RHITextureFormat           depthFormat      = RHI_FORMAT_UNDEFINED; // UNDEFINED = no depth attachment
  u32                        pushConstantSize = 0;                    // vertex-stage push constant range
  const RHIVertexAttribute*  vertexAttributes = nullptr;
  u32                        vertexAttributeCount = 0;
  u32                        vertexStride         = 0;                // bytes per vertex
  void* descriptorSetLayout = nullptr;
  RHIShaderStage             pushConstantStages = RHI_SHADER_STAGE_VERTEX;
  RHICullMode                cullMode = RHI_CULL_BACK;
};

// Describes a single compute pipeline - shader, push constants, and one descriptor set.
struct RHIComputePipelineDesc {
  const char* shaderPath;
  u32         pushConstantSize    = 0;
  void*       descriptorSetLayout = nullptr;
};

enum RHIFilterMode : u32 {
  RHI_FILTER_NEAREST = 0,
  RHI_FILTER_LINEAR  = 1,
};

enum RHIAddressMode : u32 {
  RHI_ADDRESS_REPEAT          = 0,
  RHI_ADDRESS_MIRRORED_REPEAT = 1,
  RHI_ADDRESS_CLAMP_TO_EDGE   = 2,
};

struct RHISamplerDesc {
  RHIFilterMode  minFilter     = RHI_FILTER_LINEAR;
  RHIFilterMode  magFilter     = RHI_FILTER_LINEAR;
  RHIFilterMode  mipmapMode    = RHI_FILTER_LINEAR;
  RHIAddressMode addressMode   = RHI_ADDRESS_CLAMP_TO_EDGE;
  float          maxAnisotropy = 1.0f;
};

enum RHIDescriptorType : u32 {
  RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER = 0,
  RHI_DESCRIPTOR_UNIFORM_BUFFER         = 1,
  RHI_DESCRIPTOR_STORAGE_BUFFER         = 2,
};

struct RHIDescriptorBinding {
  u32               binding = 0;
  RHIDescriptorType type    = RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER;
  u32               count   = 1;
  u32               stages  = RHI_SHADER_STAGE_FRAGMENT;
};

struct RHIDescriptorWrite {
  u32               binding       = 0;
  RHIDescriptorType type          = RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER;
  void*             textureHandle = nullptr;
  void*             samplerHandle = nullptr;
  void*             bufferHandle  = nullptr;
  u64               bufferOffset  = 0;
  u64               bufferRange   = 0;
  u32               arrayElement  = 0; // index within binding's array, for RHIDescriptorBinding::count > 1
};