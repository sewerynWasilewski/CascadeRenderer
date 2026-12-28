#pragma once
#include <memory>
#include <string>
#include <vector>

#include "rg/RenderGraph.h"
#include "scene.h"
#include "texture_atlas.h"
#include "texture_registry.h"
#include "model_registry.h"
#include "light_registry.h"

enum class RHIBackendType {
  Vulkan,
};

// Configuration for the renderer's GPU resources. Fields that change shader/descriptor shapes
// (tileSizePx, maxLightsPerTile) are fixed for the renderer's lifetime; the rest are initial
// values for settings that can later be changed through explicit setters.
struct RendererDesc {
  u32   tileSizePx       = 16;
  u32   maxLightsPerTile = 64; // must not exceed MAX_LIGHTS_PER_TILE (64) in cull_lights.comp

  u32   shadowAtlasGridSize  = 8;
  u32   shadowAtlasTileSize  = 512;
  u32   cascadeAtlasTileSize = 4096;
  float cascadeSplitLambda   = 0.5f;
  float exposure             = 1.0f;
};

class Renderer {
public:
  Renderer() = default;
  ~Renderer();
  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  // Creates and owns the backend. Convenience overload for applications that let the
  // renderer create the RHI backend.
  void init(RHIBackendType type, const RendererDesc& desc = {});
  // Uses an externally owned backend; the caller must keep it alive for Renderer's lifetime.
  // Primarily useful for embedding and tests.
  void init(IRHIBackend* backend, const RendererDesc& desc = {});

  void createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight);

  void beginFrame();
  void endFrame();

  RenderGraph& graph() { return mGraph; }
  const RenderGraph& graph() const { return mGraph; }

  u32 width() const { return mWidth; }
  u32 height() const { return mHeight; }

  IRHIBackend* backend() const { return mBackend; }

  // Builds and executes one frame's render graph for the application-owned world.
  // debugViewMode picks the Present pass's output (0 = lit, see kDebugViewModes in sandbox) -
  // a per-frame render parameter, not renderer state, so it's an argument rather than a setter.
  // TODO: temporary home - once render-graph strategies land, debugViewMode is specific to
  // the default deferred strategy's Present pass and should move there, off Renderer entirely.
  void renderFrame(const World& world, i32 debugViewMode = 0);
  float exposure() const { return mDesc.exposure; }
  void  setExposure(float exposure) { mDesc.exposure = exposure; }

  float cascadeSplitLambda() const { return mDesc.cascadeSplitLambda; }
  void  setCascadeSplitLambda(float lambda) { mDesc.cascadeSplitLambda = lambda; }

  u32  shadowAtlasGridSize() const { return mDesc.shadowAtlasGridSize; }
  u32  shadowAtlasTileSize() const { return mDesc.shadowAtlasTileSize; }
  void setShadowAtlas(u32 gridSize, u32 tileSize);

  u32  cascadeAtlasTileSize() const { return mDesc.cascadeAtlasTileSize; }
  void setCascadeAtlasTileSize(u32 tileSize);

  const std::vector<RGPassTiming>& passTimings() const { return mGraph.passTimings(); }
  float lastCpuRecordMs() const { return mLastCpuRecordMs; }
  void  dumpGraphJSON(const char* path) const { mGraph.dumpJSON(path); }

  // Scene data owned by the renderer. Model GPU-buffer changes are queued and applied at
  // the start of the next renderFrame(); the application never touches the registries.
  ModelHandle loadModel(const std::string& path, std::string* error = nullptr);
  ModelHandle addModel(Scene geometry, const std::string& sourcePath = {});
  ModelHandle addDefaultCube();
  void        removeModel(ModelHandle handle);
  const ModelAsset* model(ModelHandle handle) const;
  const std::vector<ModelAsset>& models() const { return mModels.assets(); }

  LightHandle addLight(LightType type, glm::vec3 position, glm::vec3 direction, glm::vec3 color,
                       float intensity = 1.0f, float range = 10.0f,
                       float innerConeAngleDeg = 20.0f, float outerConeAngleDeg = 30.0f);
  void        removeLight(LightHandle handle);
  const std::vector<Light>& lights() const { return mLights.lights(); }
  Light*      light(LightHandle handle);
  const Light* light(LightHandle handle) const;
  u32         lightCount() const { return mLights.count(); }

  const void* getNativeHandles()          const { return mBackend->getNativeHandles(); }
  void*       getCurrentCommandBuffer()   const { return mBackend->getCurrentCommandBuffer(); }
  void*       getCurrentSwapchainTarget() const { return mBackend->getCurrentSwapchainTarget(); }
  void        getSwapchainExtent(u32& width, u32& height) const { mBackend->getSwapchainExtent(width, height); }

private:
  void createResources();
  void shutdown();
  void processPendingModelChanges();

  struct GrowableBuffer {
    struct Slot {
      void*          handle   = nullptr;
      u32            capacity = 0;
      RHIMemoryBlock block{};
    };
    std::vector<Slot> slots;
    void* handle   = nullptr;
    u32   capacity = 0;
  };
  void uploadGrowable(GrowableBuffer& buf, const void* data, u32 size);
  void destroyGrowable(GrowableBuffer& buf);

  struct PendingModelAdd {
    ModelHandle handle;
    std::string sourcePath;
    Scene       geometry;
  };

  std::unique_ptr<IRHIBackend> mOwnedBackend;
  IRHIBackend*  mBackend = nullptr;
  RendererDesc  mDesc{};
  RenderGraph   mGraph;

  // Owned once at init and released in shutdown.
  // TODO: this pipeline/layout/sampler/set block, mShadowAtlas/mCascadeAtlas below, and
  // mShadowInfoBuffer/mCascadeDataBuffer/mObjectDataBuffer further down are all specific to
  // this one deferred pass graph - once render-graph strategies exist, they belong to
  // DefaultRenderGraphStrategy, not Renderer. mModels/mLights/mTextures do NOT move - they're
  // the scene-data substrate any strategy would need.
  void* mGbufferPipeline       = nullptr;
  void* mShadowPipeline        = nullptr;
  void* mCullPipeline          = nullptr;
  void* mLightingPipeline      = nullptr;
  void* mPresentPipeline       = nullptr;
  void* mBloomExtractPipeline  = nullptr;
  void* mBloomBlurPipeline     = nullptr;
  void* mCompositePipeline     = nullptr;

  void* mCullSetLayout         = nullptr;
  void* mGbufferSetLayout      = nullptr;
  void* mLightingSetLayout     = nullptr;
  void* mPresentSetLayout      = nullptr;
  void* mBloomExtractSetLayout = nullptr;
  void* mBloomBlurSetLayout    = nullptr;
  void* mCompositeSetLayout    = nullptr;

  void* mGbufferSampler = nullptr;
  void* mShadowSampler  = nullptr;
  void* mHdrSampler     = nullptr;

  std::vector<void*> mCullSets;
  std::vector<void*> mGbufferSets;
  std::vector<void*> mLightingSets;
  std::vector<void*> mPresentSets;
  std::vector<void*> mBloomExtractSets;
  std::vector<void*> mBloomBlurSets;
  std::vector<void*> mCompositeSets;

  TextureAtlas mShadowAtlas;
  TextureAtlas mCascadeAtlas;

  ModelRegistry mModels;
  LightRegistry mLights;
  TextureRegistry mTextures;
  std::vector<PendingModelAdd> mPendingModelAdds;
  std::vector<ModelHandle>     mPendingModelRemovals;
  GrowableBuffer mShadowInfoBuffer;
  GrowableBuffer mCascadeDataBuffer;
  GrowableBuffer mObjectDataBuffer;
  float          mLastCpuRecordMs = 0.0f;

  u32   mWidth            = 1280;
  u32   mHeight           = 720;
};
