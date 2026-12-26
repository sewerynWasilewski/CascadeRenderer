#include "renderer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "frame_constants.h"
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

float maxBasisVectorLength(const glm::mat4& m) {
  const float lx = glm::length(glm::vec3(m[0]));
  const float ly = glm::length(glm::vec3(m[1]));
  const float lz = glm::length(glm::vec3(m[2]));
  return std::max({ lx, ly, lz });
}

RHIRect atlasRectToRHIRect(u32 atlasSizePx, const AtlasRect& r) {
  return RHIRect{
    static_cast<u32>(r.u * atlasSizePx), static_cast<u32>(r.v * atlasSizePx),
    static_cast<u32>(r.uSize * atlasSizePx), static_cast<u32>(r.vSize * atlasSizePx),
  };
}

void resolveMaterialTextures(IRHIBackend* backend, TextureRegistry& textures, Scene& scene) {
  for (Material& mat : scene.materials) {
    mat.textureIndex = mat.diffuseTexturePath.empty()
      ? Material::kNoTexture
      : textures.loadTexture(backend, mat.diffuseTexturePath);
    mat.normalTextureIndex = mat.normalTexturePath.empty()
      ? Material::kNoTexture
      : textures.loadTexture(backend, mat.normalTexturePath);
  }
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
  mGraph.setProfilingEnabled(true);
  createResources();
}

void Renderer::init(IRHIBackend* backend, const RendererDesc& desc) {
  if (!backend) throw std::invalid_argument("Renderer::init: backend must not be null");

  shutdown();
  mBackend = backend;
  mDesc    = desc;
  mGraph.setBackend(mBackend);
  mGraph.setProfilingEnabled(true);
  createResources();
}

void Renderer::createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight) {
  mWidth  = framebufferWidth;
  mHeight = framebufferHeight;
  mBackend->createSwapChain(nativeSurface, framebufferWidth, framebufferHeight);
}

void Renderer::beginFrame() { mBackend->beginFrame(); }
void Renderer::endFrame()   { mGraph.reset(); mBackend->endFrame(); }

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

  bool added = false;
  for (PendingModelAdd& pending : mPendingModelAdds) {
    resolveMaterialTextures(mBackend, mTextures, pending.geometry);
    mModels.addWithHandle(mBackend, pending.handle, pending.sourcePath, std::move(pending.geometry));
    added = true;
  }
  mPendingModelAdds.clear();

  if (added) {
    for (void* set : mGbufferSets) mTextures.writeDescriptors(mBackend, set);
  }
}

void Renderer::uploadGrowable(GrowableBuffer& buf, const void* data, u32 size) {
  if (buf.slots.empty()) buf.slots.resize(mBackend->getMaxFramesInFlight());
  GrowableBuffer::Slot& slot = buf.slots[mBackend->getCurrentFrameIndex()];

  const u32 required = std::max(size, 1u);
  if (required > slot.capacity) {
    const u32 newCapacity = std::max(required, slot.capacity * 2);
    if (slot.handle) mBackend->destroyBuffer(slot.handle);
    if (slot.capacity > 0) mBackend->freePool(slot.block);
    slot.handle = mBackend->createBuffer(RHIBufferDesc{ newCapacity, RHI_USAGE_STORAGE_BUFFER });
    const RHIMemoryRequirements req = mBackend->getMemoryRequirements(slot.handle, RHI_RESOURCE_BUFFER);
    slot.block = mBackend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
    mBackend->bindMemory(slot.handle, RHI_RESOURCE_BUFFER, slot.block, 0);
    slot.capacity = newCapacity;
  }

  if (size > 0) {
    void* mapped = mBackend->map(slot.block);
    std::memcpy(mapped, data, size);
    mBackend->unmap(slot.block);
  }

  buf.handle = slot.handle;
  buf.capacity = slot.capacity;
}

void Renderer::destroyGrowable(GrowableBuffer& buf) {
  if (mBackend) {
    for (GrowableBuffer::Slot& slot : buf.slots) {
      if (slot.handle) mBackend->destroyBuffer(slot.handle);
      if (slot.capacity > 0) mBackend->freePool(slot.block);
    }
  }
  buf.slots.clear();
  buf.handle = nullptr;
  buf.capacity = 0;
}

void Renderer::renderFrame(const World& world) {
  assert(mBackend);
  RenderGraph& rg = mGraph;
  IRHIBackend* backend = mBackend;

  rg.reset();
  processPendingModelChanges();

  u32 fbWidth = 0, fbHeight = 0;
  backend->getSwapchainExtent(fbWidth, fbHeight);
  if (fbWidth == 0 || fbHeight == 0) { fbWidth = mWidth; fbHeight = mHeight; }

  const u32 kTileSizePx       = mDesc.tileSizePx;
  const u32 kMaxLightsPerTile = mDesc.maxLightsPerTile;
  const i32 debugViewMode     = mDesc.debugViewMode;

  void* cmdBuf = backend->getCurrentCommandBuffer();

  RGResourceHandle backbuffer = rg.importImage("backbuffer", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1, RHI_FORMAT_BGRA8_SRGB},
    backend->getCurrentSwapchainImage(), RHI_USAGE_COLOR_ATTACHMENT);

  RGResourceHandle gAlbedo = rg.createImage("gAlbedo", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1,
                   RHI_FORMAT_RGBA8_UNORM, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
  RGResourceHandle gNormal = rg.createImage("gNormal", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1,
                   RHI_FORMAT_RGBA16_FLOAT, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
  RGResourceHandle gDepth = rg.createImage("gDepth", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1,
                   RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
  RGResourceHandle hdrColor = rg.createImage("hdrColor", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1,
                   RHI_FORMAT_RGBA16_FLOAT, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

  const u32 halfWidth  = std::max<u32>(static_cast<u32>(fbWidth)  / 2, 1);
  const u32 halfHeight = std::max<u32>(static_cast<u32>(fbHeight) / 2, 1);
  RGResourceHandle bloomBright = rg.createImage("bloomBright", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{halfWidth, halfHeight, 1, 1, 1,
                   RHI_FORMAT_RGBA16_FLOAT, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
  RGResourceHandle bloomBlur = rg.createImage("bloomBlur", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{halfWidth, halfHeight, 1, 1, 1,
                   RHI_FORMAT_RGBA16_FLOAT, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
  RGResourceHandle hdrFinal = rg.createImage("hdrFinal", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1,
                   RHI_FORMAT_RGBA16_FLOAT, RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

  mLights.upload(backend);

  const u32 tilesX    = (static_cast<u32>(fbWidth)  + kTileSizePx - 1) / kTileSizePx;
  const u32 tilesY    = (static_cast<u32>(fbHeight) + kTileSizePx - 1) / kTileSizePx;
  const u32 tileCount = tilesX * tilesY;

  RGResourceHandle lightsBuf = rg.importBuffer("lights", RHI_MEMORY_CPU_TO_GPU,
    RHIBufferDesc{mLights.bufferSize(), RHI_USAGE_STORAGE_BUFFER}, mLights.buffer());
  RGResourceHandle lightCounts = rg.createBuffer("lightCounts", RHI_MEMORY_GPU_ONLY,
    RHIBufferDesc{tileCount * sizeof(u32), RHI_USAGE_STORAGE_BUFFER});
  RGResourceHandle lightIndices = rg.createBuffer("lightIndices", RHI_MEMORY_GPU_ONLY,
    RHIBufferDesc{tileCount * kMaxLightsPerTile * sizeof(u32), RHI_USAGE_STORAGE_BUFFER});

  rg.addPass("LightCull", RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      lightsBuf    = b.read(lightsBuf, RHI_USAGE_STORAGE_BUFFER);
      lightCounts  = b.write(lightCounts, RHI_USAGE_STORAGE_BUFFER);
      lightIndices = b.write(lightIndices, RHI_USAGE_STORAGE_BUFFER);
    },
    [&](RGResources& res, void* cmd) {
      void* cullSet = mCullSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite writes[3] = {
        { 0, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightsBuf),    0, mLights.bufferSize() },
        { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightCounts),  0, tileCount * sizeof(u32) },
        { 2, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightIndices), 0, tileCount * kMaxLightsPerTile * sizeof(u32) },
      };
      backend->updateDescriptorSet(cullSet, writes, 3);

      backend->bindPipeline(cmd, mCullPipeline);
      backend->bindDescriptorSet(cmd, mCullPipeline, 0, cullSet);

      LightCullPC pc{};
      pc.invViewProj     = glm::inverse(world.camera.viewProjection());
      pc.cameraPosition  = glm::vec4(world.camera.position(), 1.0f);
      pc.tileGrid        = glm::uvec4(tilesX, tilesY, kTileSizePx, kMaxLightsPerTile);
      pc.screenAndLights = glm::uvec4(static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), mLights.count(), 0u);
      backend->pushConstants(cmd, mCullPipeline, RHI_SHADER_STAGE_COMPUTE, 0, sizeof(pc), &pc);

      const u32 groupsX = (tilesX + 7) / 8;
      const u32 groupsY = (tilesY + 7) / 8;
      backend->dispatch(cmd, groupsX, groupsY, 1);
    }
  );

  struct ShadowCastTask {
    glm::mat4 viewProj;
    RHIRect   rect;
  };

  auto drawShadowTasks = [&](void* cmd, const std::vector<ShadowCastTask>& tasks) {
    backend->bindPipeline(cmd, mShadowPipeline);

    for (const ShadowCastTask& task : tasks) {
      backend->setViewport(cmd, task.rect);
      const Frustum frustum = extractFrustum(task.viewProj);

      for (const ModelInstance& instance : world.instances) {
        const ModelAsset* asset = mModels.find(instance.handle);
        if (!asset) continue;

        const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
        const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
        if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

        backend->bindVertexBuffer(cmd, asset->vertexBuffer, 0);
        backend->bindIndexBuffer(cmd, asset->indexBuffer, 0);

        for (const Mesh& mesh : asset->submeshes) {
          ShadowPC pc{ task.viewProj * (instance.transform * mesh.transform) };
          backend->pushConstants(cmd, mShadowPipeline, RHI_SHADER_STAGE_VERTEX, 0, sizeof(pc), &pc);
          backend->drawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
        }
      }
    }
  };

  mShadowAtlas.reset();
  std::vector<ShadowCastTask> shadowTasks;
  shadowTasks.reserve(mShadowAtlas.capacity());
  const u32 atlasSizePx = mShadowAtlas.textureSize();

  std::vector<GPUShadowInfo> shadowInfos(mLights.lights().size());
  for (GPUShadowInfo& info : shadowInfos) {
    for (int face = 0; face < 6; ++face) {
      info.viewProj[face]  = glm::mat4(1.0f);
      info.atlasRect[face] = glm::vec4(0.0f);
    }
  }

  size_t lightIdx = 0;
  for (const Light& light : mLights.lights()) {
    GPUShadowInfo& info = shadowInfos[lightIdx++];
    if (light.type == LightType::Point) {
      const std::array<glm::mat4, 6> faces = computePointLightViewProj(light);
      for (u32 face = 0; face < 6; ++face) {
        const std::optional<AtlasRect> rect = mShadowAtlas.allocate();
        if (!rect) break;
        info.viewProj[face]  = faces[face];
        info.atlasRect[face] = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
        shadowTasks.push_back({ faces[face], atlasRectToRHIRect(atlasSizePx, *rect) });
      }
    } else if (light.type == LightType::Spot) {
      const std::optional<AtlasRect> rect = mShadowAtlas.allocate();
      if (rect) {
        info.viewProj[0]  = computeSpotLightViewProj(light);
        info.atlasRect[0] = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
        shadowTasks.push_back({ info.viewProj[0], atlasRectToRHIRect(atlasSizePx, *rect) });
      }
    }
  }

  uploadGrowable(mShadowInfoBuffer, shadowInfos.data(),
                 static_cast<u32>(shadowInfos.size() * sizeof(GPUShadowInfo)));
  RGResourceHandle shadowInfoBuf = rg.importBuffer("shadowInfo", RHI_MEMORY_CPU_TO_GPU,
    RHIBufferDesc{mShadowInfoBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, mShadowInfoBuffer.handle);

  RGResourceHandle shadowAtlasTex = rg.createImage("shadowAtlasTex", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{atlasSizePx, atlasSizePx, 1, 1, 1,
                   RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

  rg.addPass("ShadowAtlas", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      shadowAtlasTex = b.write(shadowAtlasTex, RHI_USAGE_DEPTH_ATTACHMENT);
    },
    [&](RGResources&, void* cmd) {
      drawShadowTasks(cmd, shadowTasks);
    }
  );

  mCascadeAtlas.reset();
  const std::array<float, kNumCascades + 1> cascadeSplits =
    computeCascadeSplits(world.camera.nearPlane(), world.camera.farPlane(), mDesc.cascadeSplitLambda);

  GPUCascadeData cascadeData{};
  std::vector<ShadowCastTask> cascadeTasks;
  cascadeTasks.reserve(kNumCascades);

  const u32 cascadeAtlasSizePx = mCascadeAtlas.textureSize();
  for (u32 cascade = 0; cascade < kNumCascades; ++cascade) {
    const SceneBounds cascadeBounds = computeCascadeBounds(
      world.camera, cascadeSplits[cascade], cascadeSplits[cascade + 1],
      world.sun, mCascadeAtlas.tileSize());
    const glm::mat4 cascadeViewProj = computeDirectionalLightViewProj(world.sun, cascadeBounds);
    const std::optional<AtlasRect> rect = mCascadeAtlas.allocate();
    if (!rect) break;

    cascadeData.viewProj[cascade]    = cascadeViewProj;
    cascadeData.atlasRect[cascade]   = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
    cascadeData.splitDepths[cascade] = cascadeSplits[cascade + 1];

    cascadeTasks.push_back({ cascadeViewProj, atlasRectToRHIRect(cascadeAtlasSizePx, *rect) });
  }

  uploadGrowable(mCascadeDataBuffer, &cascadeData, sizeof(GPUCascadeData));
  RGResourceHandle cascadeDataBuf = rg.importBuffer("cascadeData", RHI_MEMORY_CPU_TO_GPU,
    RHIBufferDesc{mCascadeDataBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, mCascadeDataBuffer.handle);

  RGResourceHandle shadowCascadeTex = rg.createImage("shadowCascadeTex", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{cascadeAtlasSizePx, cascadeAtlasSizePx, 1, 1, 1,
                   RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

  rg.addPass("ShadowCascades", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      shadowCascadeTex = b.write(shadowCascadeTex, RHI_USAGE_DEPTH_ATTACHMENT);
    },
    [&](RGResources&, void* cmd) {
      drawShadowTasks(cmd, cascadeTasks);
    }
  );

  struct GBufferDrawCmd {
    void* vertexBuffer;
    void* indexBuffer;
    u32   firstIndex;
    u32   indexCount;
  };
  std::vector<ObjectData>     objectData;
  std::vector<GBufferDrawCmd> gbufferDraws;
  {
    const glm::mat4 viewProjection = world.camera.viewProjection();
    const Frustum   frustum        = extractFrustum(viewProjection);

    for (const ModelInstance& instance : world.instances) {
      const ModelAsset* asset = mModels.find(instance.handle);
      if (!asset) continue;

      const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
      const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
      if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

      for (const Mesh& mesh : asset->submeshes) {
        const glm::mat4 model = instance.transform * mesh.transform;
        ObjectData obj{};
        obj.mvp   = viewProjection * model;
        obj.model = model;
        if (mesh.materialIndex != Mesh::kNoMaterial && mesh.materialIndex < asset->materials.size()) {
          const Material& mat    = asset->materials[mesh.materialIndex];
          obj.textureIndex       = mat.textureIndex;
          obj.normalTextureIndex = mat.normalTextureIndex;
          obj.diffuseColor       = mat.diffuseColor;
        } else {
          obj.textureIndex       = Material::kNoTexture;
          obj.normalTextureIndex = Material::kNoTexture;
          obj.diffuseColor       = glm::vec3(1.0f);
        }
        objectData.push_back(obj);
        gbufferDraws.push_back({ asset->vertexBuffer, asset->indexBuffer, mesh.firstIndex, mesh.indexCount });
      }
    }
  }

  uploadGrowable(mObjectDataBuffer, objectData.data(),
                 static_cast<u32>(objectData.size() * sizeof(ObjectData)));
  RGResourceHandle objectDataBuf = rg.importBuffer("objectData", RHI_MEMORY_CPU_TO_GPU,
    RHIBufferDesc{mObjectDataBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, mObjectDataBuffer.handle);

  rg.addPass("GBuffer", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      gAlbedo = b.write(gAlbedo, RHI_USAGE_COLOR_ATTACHMENT);
      gNormal = b.write(gNormal, RHI_USAGE_COLOR_ATTACHMENT);
      gDepth  = b.write(gDepth,  RHI_USAGE_DEPTH_ATTACHMENT);
      objectDataBuf = b.read(objectDataBuf, RHI_USAGE_STORAGE_BUFFER);
    },
    [&](RGResources& res, void* cmd) {
      void* gbufferSet = mGbufferSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite objectWrite{
        .binding = 1,
        .type = RHI_DESCRIPTOR_STORAGE_BUFFER,
        .bufferHandle = res.get(objectDataBuf),
        .bufferOffset = 0,
        .bufferRange = mObjectDataBuffer.capacity,
      };
      backend->updateDescriptorSet(gbufferSet, &objectWrite, 1);

      backend->bindPipeline(cmd, mGbufferPipeline);
      backend->bindDescriptorSet(cmd, mGbufferPipeline, 0, gbufferSet);

      for (u32 i = 0; i < gbufferDraws.size(); ++i) {
        const GBufferDrawCmd& draw = gbufferDraws[i];
        backend->bindVertexBuffer(cmd, draw.vertexBuffer, 0);
        backend->bindIndexBuffer(cmd, draw.indexBuffer, 0);
        backend->drawIndexed(cmd, draw.indexCount, 1, draw.firstIndex, 0, i);
      }
    }
  );

  rg.addPass("Lighting", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      gAlbedo          = b.read(gAlbedo,          RHI_USAGE_SAMPLED_TEXTURE);
      gNormal          = b.read(gNormal,          RHI_USAGE_SAMPLED_TEXTURE);
      gDepth           = b.read(gDepth,           RHI_USAGE_SAMPLED_TEXTURE);
      shadowCascadeTex = b.read(shadowCascadeTex, RHI_USAGE_SAMPLED_TEXTURE);
      shadowAtlasTex   = b.read(shadowAtlasTex,   RHI_USAGE_SAMPLED_TEXTURE);
      lightsBuf        = b.read(lightsBuf,        RHI_USAGE_STORAGE_BUFFER);
      shadowInfoBuf    = b.read(shadowInfoBuf,    RHI_USAGE_STORAGE_BUFFER);
      cascadeDataBuf   = b.read(cascadeDataBuf,   RHI_USAGE_STORAGE_BUFFER);
      lightCounts      = b.read(lightCounts,      RHI_USAGE_STORAGE_BUFFER);
      lightIndices     = b.read(lightIndices,     RHI_USAGE_STORAGE_BUFFER);
      hdrColor         = b.write(hdrColor, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [&](RGResources& res, void* cmd) {
      void* lightingSet = mLightingSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite writes[10] = {
        { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gAlbedo),          mGbufferSampler, nullptr, 0, 0 },
        { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gNormal),          mGbufferSampler, nullptr, 0, 0 },
        { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gDepth),           mGbufferSampler, nullptr, 0, 0 },
        { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(shadowCascadeTex), mShadowSampler,  nullptr, 0, 0 },
        { 4, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(shadowAtlasTex),   mShadowSampler,  nullptr, 0, 0 },
        { 5, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightsBuf),      0, mLights.bufferSize() },
        { 6, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(shadowInfoBuf),  0, mShadowInfoBuffer.capacity },
        { 7, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightCounts),    0, tileCount * sizeof(u32) },
        { 8, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightIndices),   0, tileCount * kMaxLightsPerTile * sizeof(u32) },
        { 9, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(cascadeDataBuf), 0, mCascadeDataBuffer.capacity },
      };
      backend->updateDescriptorSet(lightingSet, writes, 10);

      backend->bindPipeline(cmd, mLightingPipeline);
      backend->bindDescriptorSet(cmd, mLightingPipeline, 0, lightingSet);

      LightingPC pc = makeLightingConstants(world);
      pc.tileGrid = glm::uvec4(tilesX, kTileSizePx, kMaxLightsPerTile, 0u);
      backend->pushConstants(cmd, mLightingPipeline, RHI_SHADER_STAGE_FRAGMENT, 0, sizeof(pc), &pc);
      backend->draw(cmd, 3, 1, 0, 0);
    }
  );

  rg.addPass("BloomExtract", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      hdrColor    = b.read(hdrColor, RHI_USAGE_SAMPLED_TEXTURE);
      bloomBright = b.write(bloomBright, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [&](RGResources& res, void* cmd) {
      void* set = mBloomExtractSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(hdrColor), mHdrSampler, nullptr, 0, 0 };
      backend->updateDescriptorSet(set, &write, 1);

      backend->bindPipeline(cmd, mBloomExtractPipeline);
      backend->bindDescriptorSet(cmd, mBloomExtractPipeline, 0, set);
      backend->draw(cmd, 3, 1, 0, 0);
    }
  );

  rg.addPass("BloomBlur", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      bloomBright = b.read(bloomBright, RHI_USAGE_SAMPLED_TEXTURE);
      bloomBlur   = b.write(bloomBlur, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [&](RGResources& res, void* cmd) {
      void* set = mBloomBlurSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(bloomBright), mHdrSampler, nullptr, 0, 0 };
      backend->updateDescriptorSet(set, &write, 1);

      backend->bindPipeline(cmd, mBloomBlurPipeline);
      backend->bindDescriptorSet(cmd, mBloomBlurPipeline, 0, set);
      backend->draw(cmd, 3, 1, 0, 0);
    }
  );

  rg.addPass("Composite", RG_PASS_RASTER,
    [&](RenderGraph::PassBuilder& b) {
      hdrColor  = b.read(hdrColor, RHI_USAGE_SAMPLED_TEXTURE);
      bloomBlur = b.read(bloomBlur, RHI_USAGE_SAMPLED_TEXTURE);
      hdrFinal  = b.write(hdrFinal, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [&](RGResources& res, void* cmd) {
      void* set = mCompositeSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite writes[2] = {
        { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(hdrColor),  mHdrSampler, nullptr, 0, 0 },
        { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(bloomBlur), mHdrSampler, nullptr, 0, 0 },
      };
      backend->updateDescriptorSet(set, writes, 2);

      backend->bindPipeline(cmd, mCompositePipeline);
      backend->bindDescriptorSet(cmd, mCompositePipeline, 0, set);
      backend->draw(cmd, 3, 1, 0, 0);
    }
  );

  rg.addPass("Present", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      switch (debugViewMode) {
        case 1:  gAlbedo          = b.read(gAlbedo,          RHI_USAGE_SAMPLED_TEXTURE); break;
        case 2:  gNormal          = b.read(gNormal,          RHI_USAGE_SAMPLED_TEXTURE); break;
        case 3:  gDepth           = b.read(gDepth,           RHI_USAGE_SAMPLED_TEXTURE); break;
        case 4:  bloomBright      = b.read(bloomBright,      RHI_USAGE_SAMPLED_TEXTURE); break;
        case 5:  bloomBlur        = b.read(bloomBlur,        RHI_USAGE_SAMPLED_TEXTURE); break;
        case 6:  shadowCascadeTex = b.read(shadowCascadeTex, RHI_USAGE_SAMPLED_TEXTURE); break;
        case 7:  shadowAtlasTex   = b.read(shadowAtlasTex,   RHI_USAGE_SAMPLED_TEXTURE); break;
        default: hdrFinal         = b.read(hdrFinal,         RHI_USAGE_SAMPLED_TEXTURE); break;
      }
      backbuffer = b.write(backbuffer, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [&](RGResources& res, void* cmd) {
      void* source  = nullptr;
      void* sampler = nullptr;
      switch (debugViewMode) {
        case 1:  source = res.get(gAlbedo);          sampler = mGbufferSampler; break;
        case 2:  source = res.get(gNormal);          sampler = mGbufferSampler; break;
        case 3:  source = res.get(gDepth);           sampler = mGbufferSampler; break;
        case 4:  source = res.get(bloomBright);      sampler = mHdrSampler;     break;
        case 5:  source = res.get(bloomBlur);        sampler = mHdrSampler;     break;
        case 6:  source = res.get(shadowCascadeTex); sampler = mShadowSampler;  break;
        case 7:  source = res.get(shadowAtlasTex);   sampler = mShadowSampler;  break;
        default: source = res.get(hdrFinal);         sampler = mHdrSampler;     break;
      }

      void* presentSet = mPresentSets[backend->getCurrentFrameIndex()];
      RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, source, sampler, nullptr, 0, 0 };
      backend->updateDescriptorSet(presentSet, &write, 1);

      backend->bindPipeline(cmd, mPresentPipeline);
      backend->bindDescriptorSet(cmd, mPresentPipeline, 0, presentSet);

      PresentPC pc = makePresentConstants(mDesc.exposure, debugViewMode);
      backend->pushConstants(cmd, mPresentPipeline, RHI_SHADER_STAGE_FRAGMENT, 0, sizeof(pc), &pc);
      backend->draw(cmd, 3, 1, 0, 0);
    }
  );

  const auto recordStart = std::chrono::high_resolution_clock::now();
  rg.compile();
  rg.plan();
  rg.allocate();
  rg.execute(cmdBuf);
  mLastCpuRecordMs = std::chrono::duration<float, std::milli>(
    std::chrono::high_resolution_clock::now() - recordStart).count();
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

  const u32 framesInFlight = mBackend->getMaxFramesInFlight();
  if (mBackend->getMaxSamplerArrayCount() < TextureRegistry::kShaderArrayCapacity)
    throw std::runtime_error("Device's sampler array limit is below TextureRegistry::kShaderArrayCapacity");

  // binding 0: texture array (TextureRegistry). binding 1: per-object SSBO (gl_InstanceIndex).
  RHIDescriptorBinding gbufferBindings[2] = {
    { TextureRegistry::kTextureSetBinding, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER,
      TextureRegistry::kShaderArrayCapacity, RHI_SHADER_STAGE_FRAGMENT },
    { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, 1,
      static_cast<u32>(RHI_SHADER_STAGE_VERTEX | RHI_SHADER_STAGE_FRAGMENT) },
  };
  mGbufferSetLayout = mBackend->createDescriptorSetLayout(gbufferBindings, 2);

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
  gbufferPipelineDesc.vertexAttributes      = cubeAttributes;
  gbufferPipelineDesc.vertexAttributeCount  = 3;
  gbufferPipelineDesc.vertexStride          = sizeof(Vertex);
  gbufferPipelineDesc.descriptorSetLayout   = mGbufferSetLayout;
  mGbufferPipeline = mBackend->createPipeline(gbufferPipelineDesc);

  mGbufferSets = allocatePerFrameSets(mBackend, mGbufferSetLayout, framesInFlight);
  for (void* set : mGbufferSets) mTextures.writeDescriptors(mBackend, set);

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
  freePerFrameSets(mBackend, mGbufferSets);
  freePerFrameSets(mBackend, mCullSets);
  mPresentSets.clear();
  mCompositeSets.clear();
  mBloomBlurSets.clear();
  mBloomExtractSets.clear();
  mLightingSets.clear();
  mGbufferSets.clear();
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
  if (mGbufferSetLayout)      { mBackend->destroyDescriptorSetLayout(mGbufferSetLayout);      mGbufferSetLayout = nullptr; }
  if (mCullSetLayout)         { mBackend->destroyDescriptorSetLayout(mCullSetLayout);         mCullSetLayout = nullptr; }

  mGraph.destroy();
  mModels.destroyAll(mBackend);
  mLights.destroyAll(mBackend);
  mTextures.destroyAll(mBackend);
  destroyGrowable(mShadowInfoBuffer);
  destroyGrowable(mCascadeDataBuffer);
  destroyGrowable(mObjectDataBuffer);
  mPendingModelAdds.clear();
  mPendingModelRemovals.clear();
  mLastCpuRecordMs = 0.0f;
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
