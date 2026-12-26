#include "renderer.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "model_loader.h"
#include "push_constants.h"

#ifdef RENDERER_VULKAN
#include "rhi/vulkan/VkRHIBackend.h"
#endif

namespace {

std::vector<void*> allocatePerFrameSets(IRHIBackend* backend, void* layout, u32 count) {
  std::vector<void*> sets(count);
  for (void*& set : sets) set = backend->allocateDescriptorSet(layout);
  return sets;
}

void freePerFrameSets(IRHIBackend* backend, const std::vector<void*>& sets) {
  for (void* set : sets) backend->freeDescriptorSet(set);
}

std::array<Vertex, 24> cubeVertices() {
  auto face = [](glm::vec3 n, glm::vec3 u, glm::vec3 v, int base, std::array<Vertex, 24>& out) {
    const glm::vec3 c = n * 0.5f;
    const glm::vec2 uvs[4] = { {0, 0}, {1, 0}, {1, 1}, {0, 1} };
    const float s[4] = { -1, 1, 1, -1 };
    const float t[4] = { -1, -1, 1, 1 };
    for (int i = 0; i < 4; i++) {
      out[base + i] = Vertex{ c + u * (s[i] * 0.5f) + v * (t[i] * 0.5f), n, uvs[i] };
    }
  };

  std::array<Vertex, 24> verts{};
  face({ 1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0,  verts);
  face({-1, 0, 0}, {0, 0, 1}, {0, 1, 0}, 4,  verts);
  face({ 0, 1, 0}, {0, 0, 1}, {1, 0, 0}, 8,  verts);
  face({ 0,-1, 0}, {1, 0, 0}, {0, 0, 1}, 12, verts);
  face({ 0, 0, 1}, {1, 0, 0}, {0, 1, 0}, 16, verts);
  face({ 0, 0,-1}, {0, 1, 0}, {1, 0, 0}, 20, verts);
  return verts;
}

std::array<u32, 36> cubeIndices() {
  std::array<u32, 36> idx{};
  for (u32 face = 0; face < 6; face++) {
    const u32 base = face * 4;
    const u32 o = face * 6;
    idx[o + 0] = base + 0; idx[o + 1] = base + 1; idx[o + 2] = base + 2;
    idx[o + 3] = base + 0; idx[o + 4] = base + 2; idx[o + 5] = base + 3;
  }
  return idx;
}

Scene makeCubeScene() {
  const std::array<Vertex, 24> verts = cubeVertices();
  const std::array<u32, 36>    idx   = cubeIndices();

  Scene scene;
  scene.vertices.assign(verts.begin(), verts.end());
  scene.indices.assign(idx.begin(), idx.end());

  Mesh mesh;
  mesh.name       = "cube";
  mesh.firstIndex = 0;
  mesh.indexCount = static_cast<u32>(idx.size());
  scene.meshes.push_back(mesh);
  return scene;
}

} // namespace

Renderer::~Renderer() {
  shutdown();
}

void Renderer::init(RHIBackendType type, const RendererDesc& desc) {
  shutdown();

  std::unique_ptr<IRHIBackend> backend;
  switch (type) {
#ifdef RENDERER_VULKAN
    case RHIBackendType::Vulkan:
      backend = std::make_unique<VkRHIBackend>();
      break;
#endif
    default:
      throw std::runtime_error("Requested RHIBackendType was not compiled into this build.");
  }

  mOwnedBackend = std::move(backend);
  mBackend      = mOwnedBackend.get();
  mDesc         = desc;
  mGraph.setBackend(mBackend);
  createResources();
}

void Renderer::init(IRHIBackend* backend, const RendererDesc& desc) {
  if (!backend) throw std::invalid_argument("Renderer::init: backend must not be null");

  shutdown();
  mBackend = backend;
  mDesc    = desc;
  mGraph.setBackend(mBackend);
  createResources();
}

void Renderer::createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight) {
  mBackend->createSwapChain(nativeSurface, framebufferWidth, framebufferHeight);
}

void Renderer::beginFrame() { mBackend->beginFrame(); }
void Renderer::endFrame()   { mBackend->endFrame(); }

ModelHandle Renderer::loadModel(const std::string& path, std::string* error) {
  Scene scene;
  const ModelLoadResult result = loadOBJ(path, scene);
  if (!result.ok) {
    if (error) *error = result.error;
    return ModelHandle{};
  }
  if (error) error->clear();
  return addModel(std::move(scene), path);
}

ModelHandle Renderer::addModel(Scene geometry, const std::string& sourcePath) {
  PendingModelAdd pending;
  pending.handle     = mModels.reserveHandle();
  pending.sourcePath = sourcePath;
  pending.geometry   = std::move(geometry);
  const ModelHandle handle = pending.handle;
  mPendingModelAdds.push_back(std::move(pending));
  return handle;
}

ModelHandle Renderer::addDefaultCube() {
  return addModel(makeCubeScene(), "");
}

void Renderer::removeModel(ModelHandle handle) {
  if (!handle.valid()) return;

  // Not uploaded yet: cancel the queued add instead of queuing a removal.
  auto pending = std::find_if(mPendingModelAdds.begin(), mPendingModelAdds.end(),
    [&](const PendingModelAdd& add) { return add.handle == handle; });
  if (pending != mPendingModelAdds.end()) {
    mPendingModelAdds.erase(pending);
    return;
  }

  if (std::find(mPendingModelRemovals.begin(), mPendingModelRemovals.end(), handle)
      == mPendingModelRemovals.end()) {
    mPendingModelRemovals.push_back(handle);
  }
}

const ModelAsset* Renderer::model(ModelHandle handle) const {
  return mModels.find(handle);
}

LightHandle Renderer::addLight(LightType type, glm::vec3 position, glm::vec3 direction, glm::vec3 color,
                               float intensity, float range,
                               float innerConeAngleDeg, float outerConeAngleDeg) {
  return mLights.add(type, position, direction, color, intensity, range,
                     innerConeAngleDeg, outerConeAngleDeg);
}

void Renderer::removeLight(LightHandle handle) {
  mLights.remove(handle);
}

Light* Renderer::light(LightHandle handle) {
  for (Light& l : mLights.lights()) {
    if (l.handle == handle) return &l;
  }
  return nullptr;
}

const Light* Renderer::light(LightHandle handle) const {
  return mLights.find(handle);
}

void Renderer::processPendingModelChanges() {
  if (!mBackend) return;

  if (!mPendingModelRemovals.empty()) {
    mBackend->waitIdle(); // destroying buffers the GPU may still be reading
    for (ModelHandle handle : mPendingModelRemovals) {
      mModels.remove(mBackend, handle);
    }
    mPendingModelRemovals.clear();
  }

  for (PendingModelAdd& pending : mPendingModelAdds) {
    mModels.addWithHandle(mBackend, pending.handle, pending.sourcePath, std::move(pending.geometry));
  }
  mPendingModelAdds.clear();
}

void Renderer::createResources() {
  if (mDesc.tileSizePx == 0)
    throw std::invalid_argument("RendererDesc::tileSizePx must be > 0");
  if (mDesc.maxLightsPerTile == 0 || mDesc.maxLightsPerTile > 64)
    throw std::invalid_argument("RendererDesc::maxLightsPerTile must be in [1, 64]");
  if (mDesc.shadowAtlasGridSize == 0 || mDesc.shadowAtlasTileSize == 0)
    throw std::invalid_argument("RendererDesc::shadowAtlas* must be > 0");
  if (mDesc.cascadeAtlasTileSize == 0)
    throw std::invalid_argument("RendererDesc::cascadeAtlasTileSize must be > 0");

  mShadowAtlas  = TextureAtlas(mDesc.shadowAtlasGridSize, mDesc.shadowAtlasTileSize);
  mCascadeAtlas = TextureAtlas(2, mDesc.cascadeAtlasTileSize);

  const RHIVertexAttribute cubeAttributes[3] = {
    { 0, offsetof(Vertex, position), RHI_VERTEX_FLOAT3 },
    { 1, offsetof(Vertex, normal),   RHI_VERTEX_FLOAT3 },
    { 2, offsetof(Vertex, uv),       RHI_VERTEX_FLOAT2 },
  };

  // GBuffer pass: writes albedo + normal (MRT) + depth.
  RHIPipelineDesc gbufferPipelineDesc{};
  gbufferPipelineDesc.vertexShaderPath      = SHADER_DIR "/gbuffer.vert.spv";
  gbufferPipelineDesc.fragmentShaderPath    = SHADER_DIR "/gbuffer.frag.spv";
  gbufferPipelineDesc.colorFormats[0]       = RHI_FORMAT_RGBA8_UNORM;  // albedo
  gbufferPipelineDesc.colorFormats[1]       = RHI_FORMAT_RGBA16_FLOAT; // normal
  gbufferPipelineDesc.colorAttachmentCount  = 2;
  gbufferPipelineDesc.depthFormat           = RHI_FORMAT_D32_FLOAT;
  gbufferPipelineDesc.pushConstantSize      = sizeof(GbufferPC);
  gbufferPipelineDesc.vertexAttributes      = cubeAttributes;
  gbufferPipelineDesc.vertexAttributeCount  = 3;
  gbufferPipelineDesc.vertexStride          = sizeof(Vertex);
  mGbufferPipeline = mBackend->createPipeline(gbufferPipelineDesc);

  // Shadow pass: depth-only, renders every instance from a light's view.
  const RHIVertexAttribute shadowAttributes[1] = {
    { 0, offsetof(Vertex, position), RHI_VERTEX_FLOAT3 },
  };
  RHIPipelineDesc shadowPipelineDesc{};
  shadowPipelineDesc.vertexShaderPath     = SHADER_DIR "/shadow.vert.spv";
  shadowPipelineDesc.fragmentShaderPath   = SHADER_DIR "/shadow.frag.spv";
  shadowPipelineDesc.depthFormat          = RHI_FORMAT_D32_FLOAT;
  shadowPipelineDesc.pushConstantSize     = sizeof(ShadowPC);
  shadowPipelineDesc.vertexAttributes     = shadowAttributes;
  shadowPipelineDesc.vertexAttributeCount = 1;
  shadowPipelineDesc.vertexStride         = sizeof(Vertex);
  mShadowPipeline = mBackend->createPipeline(shadowPipelineDesc);

  // Light cull pass: one compute invocation per screen tile.
  RHIDescriptorBinding cullBindings[3] = {
    { 0, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // lights
    { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // light counts
    { 2, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // light indices
  };
  mCullSetLayout = mBackend->createDescriptorSetLayout(cullBindings, 3);

  RHIComputePipelineDesc cullPipelineDesc{};
  cullPipelineDesc.shaderPath          = SHADER_DIR "/cull_lights.comp.spv";
  cullPipelineDesc.pushConstantSize    = sizeof(LightCullPC);
  cullPipelineDesc.descriptorSetLayout = mCullSetLayout;
  mCullPipeline = mBackend->createComputePipeline(cullPipelineDesc);

  // Lighting pass: fullscreen triangle, samples the GBuffer + shadow maps, writes HDR color.
  RHIDescriptorBinding lightingBindings[10] = {
    { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // albedo
    { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // normal
    { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // depth
    { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // shadow cascades
    { 4, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // shadow atlas
    { 5, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // lights
    { 6, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // shadow info
    { 7, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // light counts
    { 8, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // light indices
    { 9, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // cascade data
  };
  mLightingSetLayout = mBackend->createDescriptorSetLayout(lightingBindings, 10);

  RHIPipelineDesc lightingPipelineDesc{};
  lightingPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
  lightingPipelineDesc.fragmentShaderPath   = SHADER_DIR "/lighting.frag.spv";
  lightingPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
  lightingPipelineDesc.colorAttachmentCount = 1;
  lightingPipelineDesc.pushConstantSize     = sizeof(LightingPC);
  lightingPipelineDesc.pushConstantStages   = RHI_SHADER_STAGE_FRAGMENT;
  lightingPipelineDesc.descriptorSetLayout  = mLightingSetLayout;
  lightingPipelineDesc.cullMode             = RHI_CULL_NONE;
  mLightingPipeline = mBackend->createPipeline(lightingPipelineDesc);

  const u32 framesInFlight = mBackend->getMaxFramesInFlight();
  mLightingSets = allocatePerFrameSets(mBackend, mLightingSetLayout, framesInFlight);
  mCullSets     = allocatePerFrameSets(mBackend, mCullSetLayout, framesInFlight);

  // Point sampling for the GBuffer reads.
  mGbufferSampler = mBackend->createSampler(RHISamplerDesc{
    RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
  });

  // Bilinear sampling for shadow depth reads.
  mShadowSampler = mBackend->createSampler(RHISamplerDesc{
    RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
  });

  // Present pass: fullscreen triangle, tonemaps HDR color onto the backbuffer.
  RHIDescriptorBinding presentBindings[1] = {
    { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
  };
  mPresentSetLayout = mBackend->createDescriptorSetLayout(presentBindings, 1);

  RHIPipelineDesc presentPipelineDesc{};
  presentPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
  presentPipelineDesc.fragmentShaderPath   = SHADER_DIR "/present.frag.spv";
  presentPipelineDesc.colorFormats[0]      = RHI_FORMAT_BGRA8_SRGB;
  presentPipelineDesc.colorAttachmentCount = 1;
  presentPipelineDesc.pushConstantSize     = sizeof(PresentPC);
  presentPipelineDesc.pushConstantStages   = RHI_SHADER_STAGE_FRAGMENT;
  presentPipelineDesc.descriptorSetLayout  = mPresentSetLayout;
  presentPipelineDesc.cullMode             = RHI_CULL_NONE;
  mPresentPipeline = mBackend->createPipeline(presentPipelineDesc);
  mPresentSets     = allocatePerFrameSets(mBackend, mPresentSetLayout, framesInFlight);

  mHdrSampler = mBackend->createSampler(RHISamplerDesc{
    RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
  });

  // Bloom: extract -> blur -> composite into hdrFinal.
  RHIDescriptorBinding bloomExtractBindings[1] = {
    { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
  };
  mBloomExtractSetLayout = mBackend->createDescriptorSetLayout(bloomExtractBindings, 1);
  RHIPipelineDesc bloomExtractPipelineDesc{};
  bloomExtractPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
  bloomExtractPipelineDesc.fragmentShaderPath   = SHADER_DIR "/bloom_extract.frag.spv";
  bloomExtractPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
  bloomExtractPipelineDesc.colorAttachmentCount = 1;
  bloomExtractPipelineDesc.descriptorSetLayout  = mBloomExtractSetLayout;
  bloomExtractPipelineDesc.cullMode             = RHI_CULL_NONE;
  mBloomExtractPipeline = mBackend->createPipeline(bloomExtractPipelineDesc);
  mBloomExtractSets = allocatePerFrameSets(mBackend, mBloomExtractSetLayout, framesInFlight);

  RHIDescriptorBinding bloomBlurBindings[1] = {
    { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
  };
  mBloomBlurSetLayout = mBackend->createDescriptorSetLayout(bloomBlurBindings, 1);
  RHIPipelineDesc bloomBlurPipelineDesc{};
  bloomBlurPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
  bloomBlurPipelineDesc.fragmentShaderPath   = SHADER_DIR "/bloom_blur.frag.spv";
  bloomBlurPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
  bloomBlurPipelineDesc.colorAttachmentCount = 1;
  bloomBlurPipelineDesc.descriptorSetLayout  = mBloomBlurSetLayout;
  bloomBlurPipelineDesc.cullMode             = RHI_CULL_NONE;
  mBloomBlurPipeline = mBackend->createPipeline(bloomBlurPipelineDesc);
  mBloomBlurSets = allocatePerFrameSets(mBackend, mBloomBlurSetLayout, framesInFlight);

  RHIDescriptorBinding compositeBindings[2] = {
    { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
    { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
  };
  mCompositeSetLayout = mBackend->createDescriptorSetLayout(compositeBindings, 2);
  RHIPipelineDesc compositePipelineDesc{};
  compositePipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
  compositePipelineDesc.fragmentShaderPath   = SHADER_DIR "/composite.frag.spv";
  compositePipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
  compositePipelineDesc.colorAttachmentCount = 1;
  compositePipelineDesc.descriptorSetLayout  = mCompositeSetLayout;
  compositePipelineDesc.cullMode             = RHI_CULL_NONE;
  mCompositePipeline = mBackend->createPipeline(compositePipelineDesc);
  mCompositeSets = allocatePerFrameSets(mBackend, mCompositeSetLayout, framesInFlight);
}

void Renderer::shutdown() {
  if (!mBackend) {
    mPendingModelAdds.clear();
    mPendingModelRemovals.clear();
    return;
  }

  mBackend->waitIdle();

  freePerFrameSets(mBackend, mPresentSets);
  freePerFrameSets(mBackend, mCompositeSets);
  freePerFrameSets(mBackend, mBloomBlurSets);
  freePerFrameSets(mBackend, mBloomExtractSets);
  freePerFrameSets(mBackend, mLightingSets);
  freePerFrameSets(mBackend, mCullSets);
  mPresentSets.clear();
  mCompositeSets.clear();
  mBloomBlurSets.clear();
  mBloomExtractSets.clear();
  mLightingSets.clear();
  mCullSets.clear();

  if (mHdrSampler)     { mBackend->destroySampler(mHdrSampler);     mHdrSampler = nullptr; }
  if (mShadowSampler)  { mBackend->destroySampler(mShadowSampler);  mShadowSampler = nullptr; }
  if (mGbufferSampler) { mBackend->destroySampler(mGbufferSampler); mGbufferSampler = nullptr; }

  if (mPresentPipeline)      { mBackend->destroyPipeline(mPresentPipeline);      mPresentPipeline = nullptr; }
  if (mCompositePipeline)    { mBackend->destroyPipeline(mCompositePipeline);    mCompositePipeline = nullptr; }
  if (mBloomBlurPipeline)    { mBackend->destroyPipeline(mBloomBlurPipeline);    mBloomBlurPipeline = nullptr; }
  if (mBloomExtractPipeline) { mBackend->destroyPipeline(mBloomExtractPipeline); mBloomExtractPipeline = nullptr; }
  if (mLightingPipeline)     { mBackend->destroyPipeline(mLightingPipeline);     mLightingPipeline = nullptr; }
  if (mGbufferPipeline)      { mBackend->destroyPipeline(mGbufferPipeline);      mGbufferPipeline = nullptr; }
  if (mShadowPipeline)       { mBackend->destroyPipeline(mShadowPipeline);       mShadowPipeline = nullptr; }
  if (mCullPipeline)         { mBackend->destroyPipeline(mCullPipeline);         mCullPipeline = nullptr; }

  if (mPresentSetLayout)      { mBackend->destroyDescriptorSetLayout(mPresentSetLayout);      mPresentSetLayout = nullptr; }
  if (mCompositeSetLayout)    { mBackend->destroyDescriptorSetLayout(mCompositeSetLayout);    mCompositeSetLayout = nullptr; }
  if (mBloomBlurSetLayout)    { mBackend->destroyDescriptorSetLayout(mBloomBlurSetLayout);    mBloomBlurSetLayout = nullptr; }
  if (mBloomExtractSetLayout) { mBackend->destroyDescriptorSetLayout(mBloomExtractSetLayout); mBloomExtractSetLayout = nullptr; }
  if (mLightingSetLayout)     { mBackend->destroyDescriptorSetLayout(mLightingSetLayout);     mLightingSetLayout = nullptr; }
  if (mCullSetLayout)         { mBackend->destroyDescriptorSetLayout(mCullSetLayout);         mCullSetLayout = nullptr; }

  mGraph.destroy();
  mModels.destroyAll(mBackend);
  mLights.destroyAll(mBackend);
  mPendingModelAdds.clear();
  mPendingModelRemovals.clear();
  mBackend = nullptr;
  mOwnedBackend.reset();
}

void Renderer::setBackbuffer(void* gpuHandle, u32 width, u32 height) {
  mBackbufferHandle = gpuHandle;
  mWidth            = width;
  mHeight           = height;
}

void Renderer::buildGraph(RenderGraph& rg, const Scene& scene) {
  (void)scene;

  constexpr u32 kSampledColor = static_cast<u32>(RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE);
  constexpr u32 kSampledDepth = static_cast<u32>(RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE);
  constexpr u32 kColorOnly    = static_cast<u32>(RHI_USAGE_COLOR_ATTACHMENT);

  const RHITextureDesc albedoDesc  { mWidth, mHeight, 1, 1, 1, RHI_FORMAT_RGBA8_UNORM,   kSampledColor };
  const RHITextureDesc normalDesc  { mWidth, mHeight, 1, 1, 1, RHI_FORMAT_RGBA16_FLOAT,  kSampledColor };
  const RHITextureDesc depthDesc   { mWidth, mHeight, 1, 1, 1, RHI_FORMAT_D32_FLOAT,     kSampledDepth };
  const RHITextureDesc hdrDesc     { mWidth, mHeight, 1, 1, 1, RHI_FORMAT_RGBA16_FLOAT,  kSampledColor };
  const RHITextureDesc backbufferDesc{ mWidth, mHeight, 1, 1, 1, RHI_FORMAT_RGBA8_UNORM, kColorOnly };

  RGResourceHandle gbufferAlbedo = rg.createImage("gbuffer_albedo", RHI_MEMORY_GPU_ONLY, albedoDesc);
  RGResourceHandle gbufferNormal = rg.createImage("gbuffer_normal", RHI_MEMORY_GPU_ONLY, normalDesc);
  RGResourceHandle gbufferDepth  = rg.createImage("gbuffer_depth",  RHI_MEMORY_GPU_ONLY, depthDesc);
  RGResourceHandle hdrColor      = rg.createImage("hdr_color",      RHI_MEMORY_GPU_ONLY, hdrDesc);

  RGResourceHandle backbuffer = rg.importImage("backbuffer", RHI_MEMORY_GPU_ONLY, backbufferDesc, mBackbufferHandle);

  rg.addPass("GBuffer", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      gbufferAlbedo = b.write(gbufferAlbedo, RHI_USAGE_COLOR_ATTACHMENT);
      gbufferNormal = b.write(gbufferNormal, RHI_USAGE_COLOR_ATTACHMENT);
      gbufferDepth  = b.write(gbufferDepth,  RHI_USAGE_DEPTH_ATTACHMENT);
    },
    [](RGResources&, void*) {
    });

  rg.addPass("Lighting", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      b.read(gbufferAlbedo, RHI_USAGE_SAMPLED_TEXTURE);
      b.read(gbufferNormal, RHI_USAGE_SAMPLED_TEXTURE);
      b.read(gbufferDepth,  RHI_USAGE_SAMPLED_TEXTURE);
      hdrColor = b.write(hdrColor, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [](RGResources&, void*) {
    });

  rg.addPass("Present", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      b.read(hdrColor, RHI_USAGE_SAMPLED_TEXTURE);
      backbuffer = b.write(backbuffer, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [](RGResources&, void*) {
    });
}
