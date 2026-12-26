#include "texture_registry.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <stdexcept>

u32 TextureRegistry::loadTexture(IRHIBackend* backend, const std::string& path, RHISamplerDesc samplerDesc) {
  auto existing = mPathToIndex.find(path);
  if (existing != mPathToIndex.end()) {
    return existing->second;
  }

  if (mNextIndex >= kShaderArrayCapacity) {
    throw std::runtime_error("TextureRegistry::loadTexture: exceeded kShaderArrayCapacity");
  }

  int texWidth = 0, texHeight = 0, texChannels = 0;
  stbi_uc* pixels = stbi_load(path.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
  if (!pixels) {
    throw std::runtime_error("TextureRegistry::loadTexture: failed to load '" + path + "'");
  }

  const u64 dataSize = static_cast<u64>(texWidth) * static_cast<u64>(texHeight) * 4;

  TextureSlot tex;
  tex.index = mNextIndex++;
  tex.image = backend->createImage(RHITextureDesc{
    .width = static_cast<u32>(texWidth),
    .height = static_cast<u32>(texHeight),
    .depth = 1,
    .mipLevels = 1,
    .arrayLayers = 1,
    .format = RHI_FORMAT_RGBA8_UNORM,
    .usage = RHI_USAGE_SAMPLED_TEXTURE | RHI_USAGE_TRANSFER_DST,
  });

  const RHIMemoryRequirements req = backend->getMemoryRequirements(tex.image, RHI_RESOURCE_TEXTURE);
  tex.memoryBlock = backend->allocatePool(req.size, RHI_MEMORY_GPU_ONLY);
  backend->bindMemory(tex.image, RHI_RESOURCE_TEXTURE, tex.memoryBlock, 0);

  backend->uploadImageData(tex.image, static_cast<u32>(texWidth), static_cast<u32>(texHeight), pixels, dataSize);
  stbi_image_free(pixels);

  tex.sampler = getOrCreateSampler(backend, samplerDesc);

  const u32 index = tex.index;
  mTextures.push_back(tex);
  mPathToIndex[path] = index;
  return index;
}

void TextureRegistry::setTextureSampler(IRHIBackend* backend, u32 textureIndex, RHISamplerDesc samplerDesc) {
  auto it = std::find_if(mTextures.begin(), mTextures.end(),
    [&](const TextureSlot& slot) { return slot.index == textureIndex; });
  if (it == mTextures.end()) return;

  it->sampler = getOrCreateSampler(backend, samplerDesc);
}

void* TextureRegistry::getOrCreateSampler(IRHIBackend* backend, const RHISamplerDesc& desc) {
  for (const SamplerEntry& entry : mSamplers) {
    if (entry.desc.minFilter == desc.minFilter &&
        entry.desc.magFilter == desc.magFilter &&
        entry.desc.mipmapMode == desc.mipmapMode &&
        entry.desc.addressMode == desc.addressMode &&
        entry.desc.maxAnisotropy == desc.maxAnisotropy) {
      return entry.sampler;
    }
  }

  void* sampler = backend->createSampler(desc);
  mSamplers.push_back(SamplerEntry{desc, sampler});
  return sampler;
}

void TextureRegistry::ensureDummyTexture(IRHIBackend* backend) {
  if (mDummyImage != nullptr) return;

  static constexpr unsigned char kMagenta[4] = {255, 0, 255, 255};

  mDummyImage = backend->createImage(RHITextureDesc{
    .width = 1, .height = 1, .depth = 1, .mipLevels = 1, .arrayLayers = 1,
    .format = RHI_FORMAT_RGBA8_UNORM,
    .usage = RHI_USAGE_SAMPLED_TEXTURE | RHI_USAGE_TRANSFER_DST,
  });

  const RHIMemoryRequirements req = backend->getMemoryRequirements(mDummyImage, RHI_RESOURCE_TEXTURE);
  mDummyMemoryBlock = backend->allocatePool(req.size, RHI_MEMORY_GPU_ONLY);
  backend->bindMemory(mDummyImage, RHI_RESOURCE_TEXTURE, mDummyMemoryBlock, 0);
  backend->uploadImageData(mDummyImage, 1, 1, kMagenta, sizeof(kMagenta));

  mDummySampler = getOrCreateSampler(backend, defaultSamplerDesc());
}

void TextureRegistry::writeDescriptors(IRHIBackend* backend, void* descriptorSet) {
  ensureDummyTexture(backend);

  // Fill every slot with the dummy first, then overwrite loaded ones.
  std::vector<RHIDescriptorWrite> writes(kShaderArrayCapacity);
  for (u32 i = 0; i < kShaderArrayCapacity; ++i) {
    writes[i] = RHIDescriptorWrite{
      .binding = kTextureSetBinding,
      .type = RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER,
      .textureHandle = mDummyImage,
      .samplerHandle = mDummySampler,
      .arrayElement = i,
    };
  }

  for (const TextureSlot& slot : mTextures) {
    writes[slot.index] = RHIDescriptorWrite{
      .binding = kTextureSetBinding,
      .type = RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER,
      .textureHandle = slot.image,
      .samplerHandle = slot.sampler,
      .arrayElement = slot.index,
    };
  }

  backend->updateDescriptorSet(descriptorSet, writes.data(), static_cast<u32>(writes.size()));
}

void TextureRegistry::destroyAll(IRHIBackend* backend) {
  for (const TextureSlot& slot : mTextures) {
    backend->destroyImage(slot.image);
    backend->freePool(slot.memoryBlock);
  }
  mTextures.clear();
  mPathToIndex.clear();
  mNextIndex = 0;

  if (mDummyImage != nullptr) {
    backend->destroyImage(mDummyImage);
    backend->freePool(mDummyMemoryBlock);
    mDummyImage = nullptr;
  }

  for (const SamplerEntry& entry : mSamplers) {
    backend->destroySampler(entry.sampler);
  }
  mSamplers.clear();
  mDummySampler = nullptr;
}
