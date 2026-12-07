#include "model_registry.h"
#include "frame_constants.h"

#include <algorithm>
#include <cstring>

namespace {

void* uploadBuffer(IRHIBackend* backend, const void* data, u64 size, u32 usage) {
  void* buffer = backend->createBuffer(RHIBufferDesc{ size, usage });
  const RHIMemoryRequirements req = backend->getMemoryRequirements(buffer, RHI_RESOURCE_BUFFER);
  const RHIMemoryBlock block = backend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
  backend->bindMemory(buffer, RHI_RESOURCE_BUFFER, block, 0);

  void* mapped = backend->map(block);
  std::memcpy(mapped, data, size);
  backend->unmap(block);

  return buffer;
}

} // namespace

ModelHandle ModelRegistry::add(IRHIBackend* backend, const std::string& sourcePath, Scene geometry) {
  ModelAsset asset;
  asset.handle       = ModelHandle{ mNextId++ };
  asset.sourcePath   = sourcePath;
  asset.bounds       = computeSceneBounds(geometry);
  asset.vertexCount  = static_cast<u32>(geometry.vertices.size());
  asset.indexCount   = static_cast<u32>(geometry.indices.size());
  asset.submeshes    = std::move(geometry.meshes);
  asset.vertexBuffer = uploadBuffer(backend, geometry.vertices.data(),
    geometry.vertices.size() * sizeof(Vertex), RHI_USAGE_VERTEX_BUFFER);
  asset.indexBuffer  = uploadBuffer(backend, geometry.indices.data(),
    geometry.indices.size() * sizeof(u32), RHI_USAGE_INDEX_BUFFER);

  mAssets.push_back(std::move(asset));
  return mAssets.back().handle;
}

void ModelRegistry::remove(IRHIBackend* backend, ModelHandle handle) {
  auto it = std::find_if(mAssets.begin(), mAssets.end(),
    [&](const ModelAsset& a) { return a.handle == handle; });
  if (it == mAssets.end()) return;

  backend->destroyBuffer(it->vertexBuffer);
  backend->destroyBuffer(it->indexBuffer);
  mAssets.erase(it);
}

void ModelRegistry::destroyAll(IRHIBackend* backend) {
  for (const ModelAsset& asset : mAssets) {
    backend->destroyBuffer(asset.vertexBuffer);
    backend->destroyBuffer(asset.indexBuffer);
  }
  mAssets.clear();
}

const ModelAsset* ModelRegistry::find(ModelHandle handle) const {
  auto it = std::find_if(mAssets.begin(), mAssets.end(),
    [&](const ModelAsset& a) { return a.handle == handle; });
  return it != mAssets.end() ? &*it : nullptr;
}
