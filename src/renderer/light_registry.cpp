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

  // Frames are pipelined (CPU can be recording frame N+1 while the GPU is still reading frame
  // N's data), so this buffer must have one copy per frame-in-flight: writing into a single
  // shared buffer every frame would race with whichever frame the GPU hasn't finished with yet,
  // worse the more the light data changes between frames. beginFrame() already fences-waits for
  // the frame that last used slot `getCurrentFrameIndex()`, so once that index is current it's
  // safe to grow/overwrite this slot without any extra wait.
  if (mSlots.empty()) mSlots.resize(backend->getMaxFramesInFlight());
  mCurrentSlot = backend->getCurrentFrameIndex();
  Slot& slot = mSlots[mCurrentSlot];

  if (requiredSize > slot.size) {
    // Double instead of growing to exactly requiredSize - growing by exactly one light's worth
    // of data every single time a light is added would regrow on every add instead of amortizing.
    const u32 newSize = std::max(requiredSize, slot.size * 2);

    if (slot.buffer) backend->destroyBuffer(slot.buffer);
    if (slot.size > 0) backend->freePool(slot.block);
    slot.buffer = backend->createBuffer(RHIBufferDesc{.size = newSize, .usage = RHI_USAGE_STORAGE_BUFFER});
    slot.size   = newSize;
    const RHIMemoryRequirements req = backend->getMemoryRequirements(slot.buffer, RHI_RESOURCE_BUFFER);
    slot.block = backend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
    backend->bindMemory(slot.buffer, RHI_RESOURCE_BUFFER, slot.block, 0);
  }

  if (!lightData.empty()) {
    void* mapped = backend->map(slot.block);
    std::memcpy(mapped, lightData.data(), lightData.size() * sizeof(GPULightData));
    backend->unmap(slot.block);
  }
}

void LightRegistry::destroyAll(IRHIBackend* backend){
  for (Slot& slot : mSlots) {
    if (slot.buffer) backend->destroyBuffer(slot.buffer);
    if (slot.size > 0) backend->freePool(slot.block);
  }
  mLights.clear();
  mSlots.clear();
  mCurrentSlot = 0;
}

const Light* LightRegistry::find(LightHandle handle) const { 
  auto it = std::find_if(mLights.begin(), mLights.end(),
    [&](const Light& a) { return a.handle == handle; });
  return it != mLights.end() ? &*it : nullptr;
}
