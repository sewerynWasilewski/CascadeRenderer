#pragma once
#include <string>
#include <vector>
#include <unordered_map>

#include "core/types.h"
#include "rhi/IRHIBackend.h"

class TextureRegistry {
public:
  // REPEAT, not RHISamplerDesc{}'s own CLAMP_TO_EDGE - loaded textures (brick, floor, ...) tile past [0,1] UV.
  static RHISamplerDesc defaultSamplerDesc() {
    RHISamplerDesc desc;
    desc.addressMode = RHI_ADDRESS_REPEAT;
    return desc;
  }

  u32 loadTexture(IRHIBackend* backend, const std::string& path, RHISamplerDesc samplerDesc = defaultSamplerDesc());

  void setTextureSampler(IRHIBackend* backend, u32 textureIndex, RHISamplerDesc samplerDesc);

  // Fills every slot up to kShaderArrayCapacity, used or not, with a dummy texture - without
  // descriptor_indexing's partial-binding support every element must be valid.
  void writeDescriptors(IRHIBackend* backend, void* descriptorSet);

  void destroyAll(IRHIBackend* backend);

  // Must match sampler2D textures[N] in gbuffer.frag - SPIR-V bakes this in as a fixed size.
  static constexpr u32 kShaderArrayCapacity = 128;
  static constexpr u32 kTextureSetBinding = 0;

private:
  struct TextureSlot {
    u32            index   = 0;
    void*          image   = nullptr;
    RHIMemoryBlock memoryBlock{};
    void*          sampler = nullptr;
  };

  struct SamplerEntry {
    RHISamplerDesc desc;
    void*          sampler = nullptr;
  };

  void* getOrCreateSampler(IRHIBackend* backend, const RHISamplerDesc& desc);
  void  ensureDummyTexture(IRHIBackend* backend);

  u32   mNextIndex = 0;

  void*          mDummyImage  = nullptr;
  RHIMemoryBlock mDummyMemoryBlock{};
  void*          mDummySampler = nullptr;

  std::vector<TextureSlot>             mTextures;
  std::vector<SamplerEntry>            mSamplers;
  std::unordered_map<std::string, u32> mPathToIndex;
};
