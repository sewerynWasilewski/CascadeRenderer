#pragma once
#include <volk.h>
#include "../IRHIBackend.h"
#include "VkRHIAllocator.h"
#include "../../rg/RGTypes.h"
#include <vector>
#include <algorithm>

struct VkRHINativeHandles {
  VkInstance       instance;
  VkPhysicalDevice physicalDevice;
  VkDevice         device;
  VkQueue          queue;
  u32              queueFamily;
  VkFormat         swapchainColorFormat;
};

// imageView is VK_NULL_HANDLE until bindMemory() creates it (needs bound memory first).
struct VkRHIImage {
  VkImage          image     = VK_NULL_HANDLE;
  VkImageView      imageView = VK_NULL_HANDLE;
  RHITextureFormat format    = RHI_FORMAT_UNDEFINED;
  VkExtent2D       extent    = {0, 0};
};

class VkRHIBackend final : public IRHIBackend {
public:
  VkRHIBackend();
  ~VkRHIBackend() override;

  void* createImage(const RHITextureDesc& desc) override;
  void* createBuffer(const RHIBufferDesc& desc) override;
  void  destroyImage(void* handle) override;
  void  destroyBuffer(void* handle) override;

  RHIMemoryRequirements getMemoryRequirements(void* gpuHandle, RHIResourceKind kind) override;

  RHIMemoryBlock allocatePool(u64 size, RHIMemoryType memoryType) override;
  void           freePool(RHIMemoryBlock block) override;
  void*          map(RHIMemoryBlock block) override;
  void           unmap(RHIMemoryBlock block) override;

  void bindMemory(void* gpuHandle, RHIResourceKind kind, RHIMemoryBlock block, u64 offset) override;
  void emitBarrier(const RHIBarrierInfo& info, void* cmdBuf) override;
  void beginPass(void* cmdBuf, RHIPassType type, void* const* colorAttachments, u32 colorAttachmentCount, void* depthAttachment, const RHIRect* renderArea = nullptr) override;
  void endPass(void* cmdBuf) override;
  void setViewport(void* cmdBuf, RHIRect rect) override;
  void pushDebugLabel(void* cmdBuf, const char* name) override;
  void popDebugLabel(void* cmdBuf) override;
  void* createSampler(const RHISamplerDesc& desc) override;
  void  destroySampler(void* handle) override;
  void  uploadImageData(void* imageHandle, u32 width, u32 height,
                         const void* pixels, u64 dataSize) override;

  void* createPipeline(const RHIPipelineDesc& desc) override;
  void* createComputePipeline(const RHIComputePipelineDesc& desc) override;
  void  destroyPipeline(void* handle) override;
  void  bindPipeline(void* cmdBuf, void* pipelineHandle) override;
  void  bindVertexBuffer(void* cmdBuf, void* bufferHandle, u64 offset) override;
  void  bindIndexBuffer(void* cmdBuf, void* bufferHandle, u64 offset) override;
  void  pushConstants(void* cmdBuf, void* pipelineHandle, u32 stageFlags,
                       u32 offset, u32 size, const void* data) override;
  void  drawIndexed(void* cmdBuf, u32 indexCount, u32 instanceCount,
                     u32 firstIndex, i32 vertexOffset, u32 firstInstance) override;
  void  draw(void* cmdBuf, u32 vertexCount, u32 instanceCount,
             u32 firstVertex, u32 firstInstance) override;
  void  dispatch(void* cmdBuf, u32 groupsX, u32 groupsY, u32 groupsZ) override;
  void beginFrame() override;
  void endFrame() override;
  void waitIdle() override { vkDeviceWaitIdle(mDevice); }
  void createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight) override;

  u32   getMaxSamplerArrayCount() const override { return mMaxSamplerArrayCount; }

  void* createDescriptorSetLayout(const RHIDescriptorBinding* bindings, u32 bindingCount) override;
  void  destroyDescriptorSetLayout(void* layoutHandle) override;
  void* allocateDescriptorSet(void* layoutHandle) override;
  void  freeDescriptorSet(void* setHandle) override;
  void  updateDescriptorSet(void* setHandle, const RHIDescriptorWrite* writes, u32 writeCount) override;
  void  bindDescriptorSet(void* cmdBuf, void* pipelineHandle, u32 setIndex, void* setHandle) override;

  void*  createTimestampQueryPool(u32 queryCount) override;
  void   destroyQueryPool(void* pool) override;
  void   resetQueryPool(void* cmdBuf, void* pool, u32 firstQuery, u32 queryCount) override;
  void   writeTimestamp(void* cmdBuf, void* pool, u32 query, bool isStart) override;
  bool   getTimestampResults(void* pool, u32 firstQuery, u32 queryCount, u64* outTimestamps) override;
  double getTimestampPeriodNs() const override;

  void* getCurrentCommandBuffer()    const override { return m_Frames[m_CurrentFrame].commandBuffer; }
  u32   getCurrentFrameIndex()       const override { return m_CurrentFrame; }
  u32   getMaxFramesInFlight()       const override { return kMaxFramesInFlight; }
  void* getCurrentSwapchainTarget()  const override;
  void* getCurrentSwapchainImage() const override;
  void  getSwapchainExtent(u32& width, u32& height) const override {
    width = m_SwapchainExtent.width;
    height = m_SwapchainExtent.height;
  }
  bool  swapchainStale() const override { return m_RecreateSwapchain; }
  bool  frameValid() const override { return m_FrameValid; }

  const void* getNativeHandles() const override { return &mNativeHandles; }
private:
  void destroySwapchainResources();
  bool m_RecreateSwapchain = false;
  bool m_FrameValid = false;
  void createInstance();
  void setupDebugMessenger();
  void pickPhysicalDevice();
  void createLogicalDevice();

  bool checkValidationLayerSupport();

  // Frames in flight: CPU can be recording slot (frameIndex % kMaxFramesInFlight) while
  // the GPU is still working through a previous slot's submission, instead of the whole
  // queue stalling every frame. See ideas.md #14.
  static constexpr u32 kMaxFramesInFlight = 2;
  u32 m_CurrentFrame = 0;

  struct FrameData {
    VkCommandBuffer commandBuffer        = VK_NULL_HANDLE;
    VkFence         inFlightFence        = VK_NULL_HANDLE;
    VkSemaphore     imageAvailableSemaphore = VK_NULL_HANDLE;
  };
  FrameData m_Frames[kMaxFramesInFlight];

  std::vector<VkSemaphore> m_RenderFinishedSemaphores;

  VkSurfaceKHR m_Surface          = VK_NULL_HANDLE;
  VkCommandPool m_CommandPool     = VK_NULL_HANDLE;
  VkInstance               mInstance       = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT mDebugMessenger = VK_NULL_HANDLE;
  VkPhysicalDevice         mPhysicalDevice = VK_NULL_HANDLE;
  VkDevice                 mDevice         = VK_NULL_HANDLE;
  VkQueue                  mGraphicsQueue  = VK_NULL_HANDLE;
  u32                      mGraphicsQueueFamily = RG_INVALID_ID;
  VkSwapchainKHR           m_Swapchain = VK_NULL_HANDLE;
  std::vector<VkSampler> m_Samplers;
  std::vector<VkImage>     m_SwapchainImages;
  std::vector<VkImageView> m_SwapchainImageViews;
  std::vector<VkRHIImage>  m_SwapchainRHIImages; // built once, no per-frame allocation
  uint32_t m_CurrentImageIndex = 0;
  VkFormat m_SwapchainImageFormat = VK_FORMAT_UNDEFINED;
  VkExtent2D m_SwapchainExtent = {0, 0};
  bool m_InRendering = false; // true between vkCmdBeginRendering and vkCmdEndRendering - passes with no color attachment skip both
  VkDescriptorPool m_DescriptorPool = VK_NULL_HANDLE;
  std::vector<VkDescriptorSetLayout> m_DescriptorSetLayouts;

  // Detected once in pickPhysicalDevice() - see notes.md.
  bool mSupportsUpdateAfterBindSamplers = false;
  u32  mMaxSamplerArrayCount = 1;

  VkRHINativeHandles mNativeHandles{};
  VkRHIAllocator mAllocator;
};

// Queue translation: RHI_QUEUE_IGNORED → VK_QUEUE_FAMILY_IGNORED (0xFFFFFFFF)
// Other RHIQueueType values map to the VkQueueFamilyIndex acquired during device init.
