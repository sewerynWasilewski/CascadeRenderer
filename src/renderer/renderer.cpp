#include "renderer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <vector>

#include "model_loader.h"

#ifdef RENDERER_VULKAN
#include "rhi/vulkan/VkRHIBackend.h"
#endif

namespace {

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
  mStrategies.initialize(*this);
}

void Renderer::init(IRHIBackend* backend, const RendererDesc& desc) {
  if (!backend) throw std::invalid_argument("Renderer::init: backend must not be null");

  shutdown();
  mBackend = backend;
  mDesc    = desc;
  mGraph.setBackend(mBackend);
  mGraph.setProfilingEnabled(true);
  mStrategies.initialize(*this);
}

void Renderer::createSwapChain(void* nativeSurface, u32 framebufferWidth, u32 framebufferHeight) {
  mWidth  = framebufferWidth;
  mHeight = framebufferHeight;
  mBackend->createSwapChain(nativeSurface, framebufferWidth, framebufferHeight);
}

void Renderer::setShadowAtlas(u32 gridSize, u32 tileSize) {
  if (gridSize == 0 || tileSize == 0)
    throw std::invalid_argument("Renderer::setShadowAtlas: gridSize and tileSize must be > 0");
  mDesc.shadowAtlasGridSize = gridSize;
  mDesc.shadowAtlasTileSize = tileSize;
}

void Renderer::setCascadeAtlasTileSize(u32 tileSize) {
  if (tileSize == 0)
    throw std::invalid_argument("Renderer::setCascadeAtlasTileSize: tileSize must be > 0");
  mDesc.cascadeAtlasTileSize = tileSize;
}

void Renderer::beginFrame() { mBackend->beginFrame(); }
void Renderer::endFrame()   {
  if (!mBackend->frameValid()) return;
  mGraph.reset();
  mBackend->endFrame();
}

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

  if (added) ++mMaterialRevision;
}

void Renderer::renderFrame(const World& world, i32 debugViewMode) {
  assert(mBackend);
  if (!mBackend->frameValid()) return;
  RenderGraph& rg = mGraph;
  IRHIBackend* backend = mBackend;

  rg.reset();
  processPendingModelChanges();

  u32 fbWidth = 0, fbHeight = 0;
  backend->getSwapchainExtent(fbWidth, fbHeight);
  if (fbWidth == 0 || fbHeight == 0) { fbWidth = mWidth; fbHeight = mHeight; }

  void* cmdBuf = backend->getCurrentCommandBuffer();

  RGResourceHandle backbuffer = rg.importImage("backbuffer", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), 1, 1, 1, RHI_FORMAT_BGRA8_SRGB},
    backend->getCurrentSwapchainImage(), RHI_USAGE_COLOR_ATTACHMENT);

  mLights.upload(backend);
  mStrategies.build(*this, world, backbuffer, fbWidth, fbHeight, debugViewMode);

  executeGraph(cmdBuf);
}

void Renderer::executeGraph(void* cmdBuf) {
  RenderGraph& rg = mGraph;
  const auto recordStart = std::chrono::high_resolution_clock::now();
  rg.compile();
  rg.plan();
  rg.allocate();
  rg.execute(cmdBuf);
  mLastCpuRecordMs = std::chrono::duration<float, std::milli>(
    std::chrono::high_resolution_clock::now() - recordStart).count();
}

void Renderer::shutdown() {
  if (!mBackend) {
    mPendingModelAdds.clear();
    mPendingModelRemovals.clear();
    return;
  }

  mGraph.destroy();
  mStrategies.shutdown();
  mMaterialRevision = 0;
  mModels.destroyAll(mBackend);
  mLights.destroyAll(mBackend);
  mTextures.destroyAll(mBackend);
  mPendingModelAdds.clear();
  mPendingModelRemovals.clear();
  mLastCpuRecordMs = 0.0f;
  mBackend = nullptr;
  mOwnedBackend.reset();
}
