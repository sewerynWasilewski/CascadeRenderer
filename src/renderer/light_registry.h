#pragma once
#include <vector>

#include "scene.h"
#include "lights.h"
#include "rhi/IRHIBackend.h"
#include "push_constants.h"

class LightRegistry {
public:
  LightHandle add(LightType type, glm::vec3 position, glm::vec3 direction, glm::vec3 color, float intensity = 1.0f, float range = 10.0f, float innerConeAngleDeg = 20.0f, float outerConeAngleDeg = 30.0f);
  void        remove(LightHandle handle);
  void        upload(IRHIBackend* backend);
  void        destroyAll(IRHIBackend* backend);

  // TO DO: Shrinking buffer fucntion

  const Light* find(LightHandle handle) const;
  const std::vector<Light>& lights() const { return mLights; }
  std::vector<Light>&       lights()       { return mLights; }

  void* buffer() const { return mSlots.empty() ? nullptr : mSlots[mCurrentSlot].buffer; }
  u32   bufferSize() const { return mSlots.empty() ? 0 : mSlots[mCurrentSlot].size; }
  u32   count() const { return static_cast<u32>(mLights.size()); }

private:
  // One slot per frame-in-flight: a single shared buffer written directly from the CPU every
  // frame would race with the GPU, which may still be reading last frame's contents while this
  // frame's upload() overwrites it (frames are pipelined) - see upload()'s comment.
  struct Slot {
    void*          buffer = nullptr;
    u32            size   = 0;
    RHIMemoryBlock block  = {.id = 0, .size = 0, .handle = nullptr};
  };

  std::vector<Light> mLights;
  u32                mNextId = 1;
  std::vector<Slot>  mSlots;
  u32                mCurrentSlot = 0;
};
