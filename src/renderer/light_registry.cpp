#include "light_registry.h"

#include <algorithm>
#include <cstring>

#include <glm/glm.hpp>

LightHandle LightRegistry::add(LightType type, glm::vec3 position, glm::vec3 direction, glm::vec3 color, float intensity, float range, float innerConeAngleDeg, float outerConeAngleDeg) { 
  const Light light = { 
    .handle = { .id = mNextId++ },
    .type              = type,
    .position          = position, 
    .direction         = direction, 
    .color             = color, 
    .intensity         = intensity,
    .range             = range,
    .innerConeAngleDeg = innerConeAngleDeg,
    .outerConeAngleDeg = outerConeAngleDeg,
  }; 

  mLights.push_back(light);
  return  light.handle; 
}

void LightRegistry::remove(LightHandle handle){ 
  auto it = std::find_if(mLights.begin(), mLights.end(),
    [&](const Light& a) { return a.handle == handle; });
  if (it == mLights.end()) return;

  mLights.erase(it);
}

void LightRegistry::upload(IRHIBackend* backend){
  std::vector<GPULightData> lightData;
  lightData.reserve(mLights.size());

  for(const Light& l : mLights) {
    lightData.push_back({
      .positionAndRange  = glm::vec4(l.position, l.range),
      .directionAndType  = glm::vec4(l.direction, static_cast<u32>(l.type)),
      .colorAndIntensity = glm::vec4(l.color, l.intensity),
      .coneAngles = glm::vec4(glm::cos(glm::radians(l.innerConeAngleDeg)), glm::cos(glm::radians(l.outerConeAngleDeg)), 0, 0),
    });
  }

  // TO DO: model_registry.cpp uses similar code to upload buffer think about utility file

  // Keep at least one slot allocated (even with zero lights) so buffer()/bufferSize() are
  // never null - RenderGraph import and descriptor bindings always need a valid buffer.
  const u32 requiredSize = static_cast<u32>(std::max<size_t>(lightData.size(), 1) * sizeof(GPULightData));

  if(requiredSize > mBufferSize){
    backend->destroyBuffer(mBuffer);
    mBuffer = backend->createBuffer(RHIBufferDesc{.size = requiredSize, .usage = RHI_USAGE_STORAGE_BUFFER});
    mBufferSize = requiredSize;
    const RHIMemoryRequirements req = backend->getMemoryRequirements(mBuffer, RHI_RESOURCE_BUFFER);
    mMemoryBlock = backend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
    backend->bindMemory(mBuffer, RHI_RESOURCE_BUFFER, mMemoryBlock, 0);
  }

  if (!lightData.empty()) {
    void* mapped = backend->map(mMemoryBlock);
    std::memcpy(mapped, lightData.data(), lightData.size() * sizeof(GPULightData));
    backend->unmap(mMemoryBlock);
  }
}

void LightRegistry::destroyAll(IRHIBackend* backend){ 
  backend->destroyBuffer(mBuffer);
  backend->freePool(mMemoryBlock);
  mLights.clear();
  mBuffer = nullptr;
  mBufferSize = 0;
  mMemoryBlock = {.id = 0, .size = 0, .handle = nullptr}; 
}

const Light* LightRegistry::find(LightHandle handle) const { 
  auto it = std::find_if(mLights.begin(), mLights.end(),
    [&](const Light& a) { return a.handle == handle; });
  return it != mLights.end() ? &*it : nullptr;
}
