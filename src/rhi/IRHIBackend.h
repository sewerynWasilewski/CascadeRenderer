#pragma once
#include "core/types.h"
#include "rhi/types.h"

// TO DO: consider named void* aliases (RHICommandBuffer, RHIResourceHandle, RHISurfaceHandle...)
// for self-documenting signatures below - needs more thought, no compile-time safety gained.
//
// Backend interface the render graph calls into for all GPU operations.
// The concrete implementation (e.g. VkRHIBackend) owns its IRHIAllocator internally.
// The render graph stores one IRHIBackend* set via RenderGraph::setBackend().
struct IRHIBackend {
  IRHIBackend() = default;
  IRHIBackend(const IRHIBackend&) = delete;
  IRHIBackend& operator=(const IRHIBackend&) = delete;
  virtual ~IRHIBackend() = default;

  virtual void* createImage (const RHITextureDesc& desc) = 0;
  virtual void* createBuffer(const RHIBufferDesc&  desc) = 0;
  virtual void  destroyImage (void* handle) = 0;
  virtual void  destroyBuffer(void* handle) = 0;

  virtual RHIMemoryRequirements getMemoryRequirements(void* gpuHandle, RHIResourceKind kind) = 0;

  virtual RHIMemoryBlock allocatePool(u64 size, RHIMemoryType memoryType) = 0;
  virtual void           freePool(RHIMemoryBlock block) = 0;
  virtual void*          map(RHIMemoryBlock block) = 0;
  virtual void           unmap(RHIMemoryBlock block) = 0;

  // Bind a GPU resource handle to a memory block at a given offset - called by allocate().
  // gpuHandle is VkImage/VkBuffer (or equivalent) cast to void*.
  virtual void bindMemory(void* gpuHandle, RHIResourceKind kind, RHIMemoryBlock block, u64 offset) = 0;

  // Emit a pipeline barrier before a pass - called by execute(). See issue #11.
  virtual void emitBarrier(const RHIBarrierInfo& info, void* cmdBuf) = 0;

  // Pass framing - called by execute() around each pass executor. See issue #12.
  // renderArea restricts to a sub-rect of the attachments; nullptr = whole attachment.
  virtual void beginPass(void* cmdBuf, RHIPassType type, void* const* colorAttachments, u32 colorAttachmentCount, void* depthAttachment, const RHIRect* renderArea = nullptr) = 0;
  virtual void endPass(void* cmdBuf) = 0;

  // Callable multiple times within one beginPass()/endPass().
  virtual void setViewport(void* cmdBuf, RHIRect rect) = 0;

  // GPU debugger labels (Xcode GPU Frame Capture, RenderDoc, etc.) - no-ops if the backend
  // has no debug-label extension loaded (e.g. release builds without validation layers).
  virtual void pushDebugLabel(void* cmdBuf, const char* name) = 0;
  virtual void popDebugLabel(void* cmdBuf) = 0;
  virtual void* createSampler(const RHISamplerDesc& desc) = 0;
  virtual void  destroySampler(void* handle) = 0;

  // One-time CPU->GPU image upload for asset loading (e.g. textures decoded by stb_image):
  virtual void  uploadImageData(void* imageHandle, u32 width, u32 height, const void* pixels, u64 dataSize) = 0;

  // Pipeline and draw-call recording - void*/enum based, no concrete graphics API leaks upward.
  virtual void* createPipeline(const RHIPipelineDesc& desc) = 0;
  // destroyPipeline/bindPipeline/pushConstants are shared with compute pipelines below -
  // the backend tracks each pipeline handle's bind point internally.
  virtual void* createComputePipeline(const RHIComputePipelineDesc& desc) = 0;
  virtual void  destroyPipeline(void* handle) = 0;
  virtual void  bindPipeline(void* cmdBuf, void* pipelineHandle) = 0;
  virtual void  bindVertexBuffer(void* cmdBuf, void* bufferHandle, u64 offset) = 0;
  virtual void  bindIndexBuffer(void* cmdBuf, void* bufferHandle, u64 offset) = 0;
  virtual void  pushConstants(void* cmdBuf, void* pipelineHandle, u32 stageFlags,
                               u32 offset, u32 size, const void* data) = 0;
  virtual void  drawIndexed(void* cmdBuf, u32 indexCount, u32 instanceCount,
                             u32 firstIndex, i32 vertexOffset, u32 firstInstance) = 0;
  virtual void  draw(void* cmdBuf, u32 vertexCount, u32 instanceCount,
                      u32 firstVertex, u32 firstInstance) = 0;
  virtual void  dispatch(void* cmdBuf, u32 groupsX, u32 groupsY, u32 groupsZ) = 0;

  virtual void  createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight) = 0;
  virtual void  beginFrame() = 0;
  virtual void  endFrame() = 0;
  // Blocks until every frame-in-flight slot's GPU work has finished. For rare, one-off
  // events only (e.g. resizing a persistent memory pool) - never call this every frame.
  virtual void  waitIdle() = 0;
  virtual void* getCurrentCommandBuffer() const = 0;
  virtual void* getCurrentSwapchainTarget() const = 0;
  virtual void* getCurrentSwapchainImage() const = 0;
  virtual void  getSwapchainExtent(u32& width, u32& height) const = 0;
  virtual bool  swapchainStale() const = 0;
  virtual bool  frameValid() const = 0;

  // Which frame-in-flight slot is currently being recorded (see beginFrame()). Any resource
  // a caller updates every frame and binds into a command buffer (e.g. a descriptor set)
  // must exist once per slot - updating a single shared instance races the other slot's
  // still-pending GPU work.
  virtual u32 getCurrentFrameIndex() const = 0;
  virtual u32 getMaxFramesInFlight() const = 0;
  
  // Largest array a COMBINED_IMAGE_SAMPLER binding can hold on this device.
  virtual u32 getMaxSamplerArrayCount() const = 0;

  virtual void* createDescriptorSetLayout(const RHIDescriptorBinding* bindings, u32 bindingCount) = 0;
  virtual void  destroyDescriptorSetLayout(void* layoutHandle) = 0;

  virtual void* allocateDescriptorSet(void* layoutHandle) = 0;
  virtual void freeDescriptorSet(void* setHandle) = 0;
  virtual void  updateDescriptorSet(void* setHandle, const RHIDescriptorWrite* writes, u32 writeCount) = 0;
  virtual void  bindDescriptorSet(void* cmdBuf, void* pipelineHandle, u32 setIndex, void* setHandle) = 0;

  // Minimal GPU timestamp profiling - one pool shared across a frame's passes, two
  // queries (start/end) per pass. getTimestampResults() blocks (VK_QUERY_RESULT_WAIT_BIT
  // equivalent) until the requested range is ready, so callers should only read back a
  // pool from an already-submitted, long-finished frame (see RenderGraph::execute()).
  virtual void* createTimestampQueryPool(u32 queryCount) = 0;
  virtual void  destroyQueryPool(void* pool) = 0;
  virtual void  resetQueryPool(void* cmdBuf, void* pool, u32 firstQuery, u32 queryCount) = 0;
  virtual void  writeTimestamp(void* cmdBuf, void* pool, u32 query, bool isStart) = 0;
  virtual bool  getTimestampResults(void* pool, u32 firstQuery, u32 queryCount, u64* outTimestamps) = 0;
  virtual double getTimestampPeriodNs() const = 0;

  virtual const void* getNativeHandles() const = 0;
};
