#include "model_registry.h"
#include "frame_constants.h"

#include <algorithm>
#include <cstring>

namespace {

struct BufferData { 
  void* buffer = nullptr;
  RHIMemoryBlock memoryBlock = {.id = 0, .size = 0, .handle = nullptr}; 
};

BufferData uploadBuffer(IRHIBackend* backend, const void* data, u64 size, u32 usage) {
  BufferData bufferData; 
  bufferData.buffer = backend->createBuffer(RHIBufferDesc{ size, usage });
  const RHIMemoryRequirements req = backend->getMemoryRequirements(bufferData.buffer, RHI_RESOURCE_BUFFER);
  bufferData.memoryBlock = backend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
  backend->bindMemory(bufferData.buffer, RHI_RESOURCE_BUFFER, bufferData.memoryBlock, 0);

  void* mapped = backend->map(bufferData.memoryBlock);
  std::memcpy(mapped, data, size);
  backend->unmap(bufferData.memoryBlock);

  return bufferData;
}

} // namespace

ModelHandle ModelRegistry::reserveHandle() {
  return ModelHandle{ mNextId++ };
}

ModelHandle ModelRegistry::add(IRHIBackend* backend, const std::string& sourcePath, Scene geometry) {
  const ModelHandle handle = reserveHandle();
  return addWithHandle(backend, handle, sourcePath, std::move(geometry));
}

ModelHandle ModelRegistry::addWithHandle(IRHIBackend* backend, ModelHandle handle,
                                         const std::string& sourcePath, Scene geometry) {
  const BufferData vertexBufData = uploadBuffer(backend, geometry.vertices.data(),
    geometry.vertices.size() * sizeof(Vertex), RHI_USAGE_VERTEX_BUFFER);
  const BufferData indexBufData = uploadBuffer(backend, geometry.indices.data(),
    geometry.indices.size() * sizeof(u32), RHI_USAGE_INDEX_BUFFER);

  ModelAsset asset;
  asset.handle       = handle;
  if (handle.id >= mNextId) mNextId = handle.id + 1;
  asset.sourcePath   = sourcePath;
  asset.bounds       = computeSceneBounds(geometry);
  asset.vertexCount  = static_cast<u32>(geometry.vertices.size());
  asset.indexCount   = static_cast<u32>(geometry.indices.size());
  asset.submeshes    = std::move(geometry.meshes);
  asset.materials    = std::move(geometry.materials);
  asset.vertexBuffer = vertexBufData.buffer;
  asset.vertexMemBlock = vertexBufData.memoryBlock;
  asset.indexBuffer  = indexBufData.buffer;
  asset.indexMemBlock = indexBufData.memoryBlock;
  mAssets.push_back(std::move(asset));
  return mAssets.back().handle;
}

void ModelRegistry::remove(IRHIBackend* backend, ModelHandle handle) {
  auto it = std::find_if(mAssets.begin(), mAssets.end(),
    [&](const ModelAsset& a) { return a.handle == handle; });
  if (it == mAssets.end()) return;

  backend->destroyBuffer(it->vertexBuffer);
  backend->destroyBuffer(it->indexBuffer);
  backend->freePool(it->vertexMemBlock);
  backend->freePool(it->indexMemBlock);
  mAssets.erase(it);
}

void ModelRegistry::destroyAll(IRHIBackend* backend) {
  for (const ModelAsset& asset : mAssets) {
    backend->destroyBuffer(asset.vertexBuffer);
    backend->destroyBuffer(asset.indexBuffer);
    backend->freePool(asset.vertexMemBlock);
    backend->freePool(asset.indexMemBlock);
  }
  mAssets.clear();
}

const ModelAsset* ModelRegistry::find(ModelHandle handle) const {
  auto it = std::find_if(mAssets.begin(), mAssets.end(),
    [&](const ModelAsset& a) { return a.handle == handle; });
  return it != mAssets.end() ? &*it : nullptr;
}
