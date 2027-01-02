#pragma once
#include <cstdint>
#include "rhi/IRHIBackend.h"

struct MockBackend : IRHIBackend {
  // RenderGraph tracks bindings per handle, so handles must be unique.
  void* createImage(const RHITextureDesc&)                         override { return nextHandle(); }
  void* createBuffer(const RHIBufferDesc&)                         override { return nextHandle(); }
  void  destroyImage(void*)                                        override {}
  void  destroyBuffer(void*)                                       override {}
  RHIMemoryRequirements getMemoryRequirements(void*, RHIResourceKind) override { return {1024, 256}; }
  RHIMemoryBlock allocatePool(u64, RHIMemoryType)                  override { return {}; }
  void           freePool(RHIMemoryBlock)                          override {}
  void*          map(RHIMemoryBlock)                               override { return nullptr; }
  void           unmap(RHIMemoryBlock)                             override {}
  void           bindMemory(void*, RHIResourceKind, RHIMemoryBlock, u64) override {}
  void           emitBarrier(const RHIBarrierInfo&, void*)         override {}
  void           beginPass(void*, RHIPassType, void* const*, u32, void*, const RHIRect* = nullptr) override {}
  void           endPass(void*)                                    override {}
  void           setViewport(void*, RHIRect)                       override {}
  void           pushDebugLabel(void*, const char*)                override {}
  void           popDebugLabel(void*)                              override {}
  void*          createPipeline(const RHIPipelineDesc&)            override { return reinterpret_cast<void*>(0xDEAD); }
  void*          createComputePipeline(const RHIComputePipelineDesc&) override { return reinterpret_cast<void*>(0xDEAD); }
  void           destroyPipeline(void*)                            override {}
  void           bindPipeline(void*, void*)                        override {}
  void           bindVertexBuffer(void*, void*, u64)                override {}
  void           bindIndexBuffer(void*, void*, u64)                 override {}
  void           pushConstants(void*, void*, u32, u32, u32, const void*) override {}
  void           drawIndexed(void*, u32, u32, u32, i32, u32)        override {}
  void           draw(void*, u32, u32, u32, u32)                    override {}
  void           dispatch(void*, u32, u32, u32)                     override {}
  void*          createSampler(const RHISamplerDesc&)              override { return reinterpret_cast<void*>(0xDEAD); }
  void           destroySampler(void*)                             override {}
  void           uploadImageData(void* imageHandle, u32 width, u32 height, const void* pixels, u64 dataSize) {}; 
  void           createSwapChain(void*, u32, u32)                   override {}
  void           beginFrame()                                      override {}
  void           endFrame()                                        override {}
  void           waitIdle()                                        override {}
  void*          getCurrentCommandBuffer()                    const override { return nullptr; }
  u32            getCurrentFrameIndex()                       const override { return 0; }
  u32            getMaxFramesInFlight()                       const override { return 1; }
  u32            getMaxSamplerArrayCount()                    const override { return 128; }
  void*          getCurrentSwapchainTarget()                  const override { return nullptr; }
  void*          getCurrentSwapchainImage()                   const override { return nullptr; }
  void           getSwapchainExtent(u32& w, u32& h)           const override { w = 0; h = 0; }
  bool           swapchainStale()                             const override { return false; }
  bool           frameValid()                                 const override { return true; }
  const void*    getNativeHandles()                           const override { return nullptr; }
  void*          createDescriptorSetLayout(const RHIDescriptorBinding*, u32) override { return reinterpret_cast<void*>(0xDEAD); }
  void           destroyDescriptorSetLayout(void*)                             override {}
  void*          allocateDescriptorSet(void*)                                override { return reinterpret_cast<void*>(0xDEAD); }
  void           freeDescriptorSet(void*)                                    override {}
  void           updateDescriptorSet(void*, const RHIDescriptorWrite*, u32)  override {}
  void           bindDescriptorSet(void*, void*, u32, void*)                 override {}
  void*          createTimestampQueryPool(u32)                              override { return reinterpret_cast<void*>(0xDEAD); }
  void           destroyQueryPool(void*)                                    override {}
  void           resetQueryPool(void*, void*, u32, u32)                     override {}
  void           writeTimestamp(void*, void*, u32, bool)                    override {}
  bool           getTimestampResults(void*, u32, u32, u64*)                 override { return false; }
  double         getTimestampPeriodNs()                                const override { return 1.0; }

private:
  uintptr_t mNextHandle = 0x10000;
  void* nextHandle() { mNextHandle += 0x100; return reinterpret_cast<void*>(mNextHandle); }
};