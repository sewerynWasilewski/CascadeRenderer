// Exercises the real VkRHIBackend (no mock) to verify that RenderGraph::allocate()
// actually creates/binds GPU memory correctly and that aliasing barriers are only
// generated between transient resources whose lifetimes do not overlap.
// Compiled out entirely when Vulkan isn't available (see tests/CMakeLists.txt).
#ifdef RENDERER_VULKAN

#include "doctest/doctest.h"
#include "rg/RenderGraph.h"
#include "renderer/push_constants.h"
#include "rhi/vulkan/VkRHIBackend.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cstring>

namespace {

RHITextureDesc colorImageDesc() {
  return RHITextureDesc{64, 64, 1, 1, 1, RHI_FORMAT_RGBA8_UNORM, RHI_USAGE_COLOR_ATTACHMENT};
}

RHIBufferDesc uniformBufferDesc() {
  return RHIBufferDesc{256, RHI_USAGE_UNIFORM_BUFFER};
}

} // namespace

TEST_CASE("VkRHIBackend creates and binds a transient image through RenderGraph::allocate()") {
  VkRHIBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle img = rg.createImage("img", RHI_MEMORY_GPU_ONLY, colorImageDesc());
  rg.addPass("Write", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { img = b.write(img, RHI_USAGE_COLOR_ATTACHMENT); },
    [](RGResources&, void*) {});

  rg.compile();
  rg.plan();
  rg.allocate(); // real vkCreateImage + vkGetImageMemoryRequirements + vkBindImageMemory

  REQUIRE(rg.resources()[img.id].first_pass != RG_INVALID_ID);
  CHECK(rg.resources()[img.id].physical_range.size > 0);
}

TEST_CASE("VkRHIBackend creates and binds a transient buffer through RenderGraph::allocate()") {
  VkRHIBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle buf = rg.createBuffer("buf", RHI_MEMORY_CPU_TO_GPU, uniformBufferDesc());
  rg.addPass("Write", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { buf = b.write(buf, RHI_USAGE_UNIFORM_BUFFER); },
    [](RGResources&, void*) {});

  rg.compile();
  rg.plan();
  rg.allocate(); // real vkCreateBuffer + vkGetBufferMemoryRequirements + vkBindBufferMemory

  REQUIRE(rg.resources()[buf.id].first_pass != RG_INVALID_ID);
  CHECK(rg.resources()[buf.id].physical_range.size >= 256);
}

TEST_CASE("Non-overlapping transient images alias the same memory range") {
  VkRHIBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle imgA = rg.createImage("imgA", RHI_MEMORY_GPU_ONLY, colorImageDesc());
  RGResourceHandle imgB = rg.createImage("imgB", RHI_MEMORY_GPU_ONLY, colorImageDesc());

  rg.addPass("PassA", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { imgA = b.write(imgA, RHI_USAGE_COLOR_ATTACHMENT); },
    [](RGResources&, void*) {});

  rg.addPass("PassB", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { imgB = b.write(imgB, RHI_USAGE_COLOR_ATTACHMENT); },
    [](RGResources&, void*) {});

  rg.compile();

  REQUIRE(rg.resources()[imgA.id].last_pass  == 0);
  REQUIRE(rg.resources()[imgB.id].first_pass == 1);

  rg.plan();
  rg.allocate();

  const auto& rangeA = rg.resources()[imgA.id].physical_range;
  const auto& rangeB = rg.resources()[imgB.id].physical_range;
  CHECK(rangeA.offset == rangeB.offset); // A's lifetime ends before B's starts - must be reused

  bool foundAliasingBarrier = false;
  for (const auto& barrier : rg.barriers()) {
    if (barrier.kind == RHI_BARRIER_ALIASING && barrier.resource_id == imgB.id &&
        barrier.src_pass == 0 && barrier.dst_pass == 1)
      foundAliasingBarrier = true;
  }
  CHECK(foundAliasingBarrier);
}

TEST_CASE("Transient images with overlapping lifetimes do not alias") {
  VkRHIBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle imgC = rg.createImage("imgC", RHI_MEMORY_GPU_ONLY, colorImageDesc());
  RGResourceHandle imgD = rg.createImage("imgD", RHI_MEMORY_GPU_ONLY, colorImageDesc());

  rg.addPass("Produce", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      imgC = b.write(imgC, RHI_USAGE_COLOR_ATTACHMENT);
      imgD = b.write(imgD, RHI_USAGE_COLOR_ATTACHMENT);
    },
    [](RGResources&, void*) {});

  rg.addPass("Consume", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      b.read(imgC, RHI_USAGE_SAMPLED_TEXTURE);
      b.read(imgD, RHI_USAGE_SAMPLED_TEXTURE);
    },
    [](RGResources&, void*) {});

  rg.compile();

  REQUIRE(rg.resources()[imgC.id].first_pass == 0);
  REQUIRE(rg.resources()[imgC.id].last_pass  == 1);
  REQUIRE(rg.resources()[imgD.id].first_pass == 0);
  REQUIRE(rg.resources()[imgD.id].last_pass  == 1);

  rg.plan();
  rg.allocate();

  const auto& rangeC = rg.resources()[imgC.id].physical_range;
  const auto& rangeD = rg.resources()[imgD.id].physical_range;
  const bool overlap = rangeC.offset + rangeC.size > rangeD.offset &&
                        rangeD.offset + rangeD.size > rangeC.offset;
  CHECK_FALSE(overlap); // both live across the same two passes - must not share memory

  for (const auto& barrier : rg.barriers())
    CHECK(!(barrier.kind == RHI_BARRIER_ALIASING &&
            ((barrier.resource_id == imgC.id) || (barrier.resource_id == imgD.id))));
}

// Drives the compute pipeline path end to end: storage buffer upload, compute-stage push
// constant, dispatch, and readback - bypasses beginFrame()/endFrame() (swapchain-only) and
// submits the command buffer directly, since compute work needs neither.
TEST_CASE("VkRHIBackend runs a compute pipeline that scales a storage buffer") {
  VkRHIBackend backend;

  constexpr u32 kCount = 16;
  constexpr u64 kSize  = kCount * sizeof(float);

  void* buffer = backend.createBuffer(RHIBufferDesc{kSize, RHI_USAGE_STORAGE_BUFFER});
  const RHIMemoryRequirements req = backend.getMemoryRequirements(buffer, RHI_RESOURCE_BUFFER);
  const RHIMemoryBlock block = backend.allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
  backend.bindMemory(buffer, RHI_RESOURCE_BUFFER, block, 0);

  float input[kCount];
  for (u32 i = 0; i < kCount; ++i) input[i] = static_cast<float>(i);

  void* mapped = backend.map(block);
  std::memcpy(mapped, input, kSize);
  backend.unmap(block);

  RHIDescriptorBinding binding{0, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE};
  void* setLayout = backend.createDescriptorSetLayout(&binding, 1);

  RHIComputePipelineDesc pipelineDesc{};
  pipelineDesc.shaderPath         = SHADER_DIR "/test_compute_scale.comp.spv";
  pipelineDesc.pushConstantSize   = sizeof(float);
  pipelineDesc.descriptorSetLayout = setLayout;
  void* pipeline = backend.createComputePipeline(pipelineDesc);

  void* set = backend.allocateDescriptorSet(setLayout);
  RHIDescriptorWrite write{0, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, buffer, 0, kSize};
  backend.updateDescriptorSet(set, &write, 1);

  VkCommandBuffer cmd = static_cast<VkCommandBuffer>(backend.getCurrentCommandBuffer());
  VkCommandBufferBeginInfo beginInfo{};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS);

  backend.bindPipeline(cmd, pipeline);
  backend.bindDescriptorSet(cmd, pipeline, 0, set);
  const float multiplier = 2.0f;
  backend.pushConstants(cmd, pipeline, RHI_SHADER_STAGE_COMPUTE, 0, sizeof(multiplier), &multiplier);
  backend.dispatch(cmd, 1, 1, 1); // one workgroup of 16 - matches local_size_x and kCount

  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  const auto* handles = static_cast<const VkRHINativeHandles*>(backend.getNativeHandles());
  VkSubmitInfo submitInfo{};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.commandBufferCount = 1;
  submitInfo.pCommandBuffers    = &cmd;
  REQUIRE(vkQueueSubmit(handles->queue, 1, &submitInfo, VK_NULL_HANDLE) == VK_SUCCESS);
  vkQueueWaitIdle(handles->queue); // coherent host-visible memory: queue-idle alone makes writes visible, no barrier needed

  float output[kCount];
  void* readback = backend.map(block);
  std::memcpy(output, readback, kSize);
  backend.unmap(block);

  for (u32 i = 0; i < kCount; ++i)
    CHECK(output[i] == doctest::Approx(input[i] * multiplier));

  backend.freeDescriptorSet(set);
  backend.destroyPipeline(pipeline);
  backend.destroyDescriptorSetLayout(setLayout);
  backend.freePool(block);
  backend.destroyBuffer(buffer);
}

// Verifies the light-culling design's two load-bearing assumptions about RenderGraph before
// any culling shader gets written: (1) a transient buffer whose declared size grows between
// frames (tile count changes with resolution) actually gets reallocated bigger, not silently
// reused at its old, too-small size; (2) an imported buffer written by a compute pass gets the
// same automatic barrier before a later pass reads it that created/transient resources get.

TEST_CASE("RenderGraph reallocates a transient buffer when its declared size grows") {
  VkRHIBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle smallBuf = rg.createBuffer("tileBuf", RHI_MEMORY_GPU_ONLY, RHIBufferDesc{256, RHI_USAGE_STORAGE_BUFFER});
  rg.addPass("Write", RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { smallBuf = b.write(smallBuf, RHI_USAGE_STORAGE_BUFFER); },
    [](RGResources&, void*) {});

  rg.compile();
  rg.plan();
  rg.allocate();

  const u64 smallSize = rg.resources()[smallBuf.id].physical_range.size;
  REQUIRE(smallSize >= 256);

  rg.reset();

  RGResourceHandle bigBuf = rg.createBuffer("tileBuf", RHI_MEMORY_GPU_ONLY, RHIBufferDesc{65536, RHI_USAGE_STORAGE_BUFFER});
  rg.addPass("Write", RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { bigBuf = b.write(bigBuf, RHI_USAGE_STORAGE_BUFFER); },
    [](RGResources&, void*) {});

  rg.compile();
  rg.plan();
  rg.allocate();

  const u64 bigSize = rg.resources()[bigBuf.id].physical_range.size;
  CHECK(bigSize >= 65536);
  CHECK(bigSize > smallSize); // proves the pool actually grew, not just kept the old, too-small block
}

TEST_CASE("RenderGraph barriers an imported buffer between a compute write and a later read") {
  VkRHIBackend backend;

  constexpr u32 kCount = 16;
  constexpr u64 kSize  = kCount * sizeof(float);

  void* buffer = backend.createBuffer(RHIBufferDesc{kSize, RHI_USAGE_STORAGE_BUFFER});
  const RHIMemoryRequirements req = backend.getMemoryRequirements(buffer, RHI_RESOURCE_BUFFER);
  const RHIMemoryBlock block = backend.allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
  backend.bindMemory(buffer, RHI_RESOURCE_BUFFER, block, 0);

  float input[kCount];
  for (u32 i = 0; i < kCount; ++i) input[i] = static_cast<float>(i);
  void* mapped = backend.map(block);
  std::memcpy(mapped, input, kSize);
  backend.unmap(block);

  RHIDescriptorBinding binding{0, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE};
  void* setLayout = backend.createDescriptorSetLayout(&binding, 1);

  RHIComputePipelineDesc pipelineDesc{};
  pipelineDesc.shaderPath          = SHADER_DIR "/test_compute_scale.comp.spv";
  pipelineDesc.pushConstantSize    = sizeof(float);
  pipelineDesc.descriptorSetLayout = setLayout;
  void* pipeline = backend.createComputePipeline(pipelineDesc);

  void* set = backend.allocateDescriptorSet(setLayout);
  RHIDescriptorWrite write{0, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, buffer, 0, kSize};
  backend.updateDescriptorSet(set, &write, 1);

  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle buf = rg.importBuffer("lightListBuf", RHI_MEMORY_CPU_TO_GPU,
                                          RHIBufferDesc{kSize, RHI_USAGE_STORAGE_BUFFER}, buffer);

  const float multiplier = 3.0f;
  rg.addPass("Cull", RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { buf = b.write(buf, RHI_USAGE_STORAGE_BUFFER); },
    [&](RGResources&, void* cmd) {
      backend.bindPipeline(cmd, pipeline);
      backend.bindDescriptorSet(cmd, pipeline, 0, set);
      backend.pushConstants(cmd, pipeline, RHI_SHADER_STAGE_COMPUTE, 0, sizeof(multiplier), &multiplier);
      backend.dispatch(cmd, 1, 1, 1);
    });

  rg.addPass("Consume", RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) { b.read(buf, RHI_USAGE_STORAGE_BUFFER); },
    [](RGResources&, void*) {});

  rg.compile();

  bool foundBarrier = false;
  for (const auto& barrier : rg.barriers()) {
    if (barrier.resource_id == buf.id && barrier.kind == RHI_BARRIER_TRANSITION &&
        barrier.src_pass == 0 && barrier.dst_pass == 1)
      foundBarrier = true;
  }
  CHECK(foundBarrier); // the read in "Consume" must be ordered after the write in "Cull"

  rg.plan();
  rg.allocate();

  VkCommandBuffer cmd = static_cast<VkCommandBuffer>(backend.getCurrentCommandBuffer());
  VkCommandBufferBeginInfo beginInfo{};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS);

  rg.execute(cmd);

  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  const auto* handles = static_cast<const VkRHINativeHandles*>(backend.getNativeHandles());
  VkSubmitInfo submitInfo{};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.commandBufferCount = 1;
  submitInfo.pCommandBuffers    = &cmd;
  REQUIRE(vkQueueSubmit(handles->queue, 1, &submitInfo, VK_NULL_HANDLE) == VK_SUCCESS);
  vkQueueWaitIdle(handles->queue);

  float output[kCount];
  void* readback = backend.map(block);
  std::memcpy(output, readback, kSize);
  backend.unmap(block);

  for (u32 i = 0; i < kCount; ++i)
    CHECK(output[i] == doctest::Approx(input[i] * multiplier));

  backend.freeDescriptorSet(set);
  backend.destroyPipeline(pipeline);
  backend.destroyDescriptorSetLayout(setLayout);
  backend.freePool(block);
  backend.destroyBuffer(buffer);
}

namespace {

struct TestBuffer {
  void*          handle = nullptr;
  RHIMemoryBlock block;
};

TestBuffer createHostVisibleBuffer(VkRHIBackend& backend, u64 size, u32 usage) {
  TestBuffer buf;
  buf.handle = backend.createBuffer(RHIBufferDesc{size, usage});
  const RHIMemoryRequirements req = backend.getMemoryRequirements(buf.handle, RHI_RESOURCE_BUFFER);
  buf.block = backend.allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
  backend.bindMemory(buf.handle, RHI_RESOURCE_BUFFER, buf.block, 0);
  return buf;
}

} // namespace

// Validates cull_lights.comp's frustum-plane test directly, independent of RenderGraph: one
// tile sized to cover the whole screen, so the tile's frustum equals the camera's full
// frustum. A point light deep on-axis must be included, one 180 degrees behind the camera
// (well outside any FOV < 180) must be excluded, and a directional light at the exact same
// in-frustum position as the included light must still be skipped (see ideas.md #20).
TEST_CASE("cull_lights.comp includes in-frustum lights and skips out-of-frustum/directional ones") {
  VkRHIBackend backend;

  constexpr u32 kScreenSize       = 64;
  constexpr u32 kTileSize         = 64; // one tile == the whole screen
  constexpr u32 kTilesX = 1, kTilesY = 1;
  constexpr u32 kMaxLightsPerTile = 8;
  constexpr u32 kLightCount       = 3;

  const glm::vec3 eye(0.0f, 0.0f, 0.0f);
  const glm::mat4 view = glm::lookAt(eye, glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 proj = glm::perspective(glm::radians(90.0f), 1.0f, 0.1f, 100.0f);
  proj[1][1] *= -1.0f; // same Vulkan NDC-Y correction PerspectiveCamera applies
  const glm::mat4 invViewProj = glm::inverse(proj * view);

  GPULightData lights[kLightCount] = {
    { glm::vec4(0.0f, 0.0f, -10.0f, 5.0f), glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), glm::vec4(1.0f), glm::vec4(1.0f, 0.0f, 0.0f, 0.0f) }, // 0: on-axis, in front - include
    { glm::vec4(0.0f, 0.0f,  10.0f, 5.0f), glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), glm::vec4(1.0f), glm::vec4(1.0f, 0.0f, 0.0f, 0.0f) }, // 1: behind the camera - exclude
    { glm::vec4(0.0f, 0.0f, -10.0f, 5.0f), glm::vec4(0.0f,-1.0f, 0.0f, 0.0f), glm::vec4(1.0f), glm::vec4(1.0f, 0.0f, 0.0f, 0.0f) }, // 2: directional, same spot as #0 - skipped by type
  };

  TestBuffer lightsBuf  = createHostVisibleBuffer(backend, sizeof(lights), RHI_USAGE_STORAGE_BUFFER);
  void* mappedLights = backend.map(lightsBuf.block);
  std::memcpy(mappedLights, lights, sizeof(lights));
  backend.unmap(lightsBuf.block);

  const u32 tileCount = kTilesX * kTilesY;
  TestBuffer countsBuf  = createHostVisibleBuffer(backend, tileCount * sizeof(u32), RHI_USAGE_STORAGE_BUFFER);
  TestBuffer indicesBuf = createHostVisibleBuffer(backend, tileCount * kMaxLightsPerTile * sizeof(u32), RHI_USAGE_STORAGE_BUFFER);

  RHIDescriptorBinding bindings[3] = {
    {0, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE},
    {1, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE},
    {2, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE},
  };
  void* setLayout = backend.createDescriptorSetLayout(bindings, 3);

  RHIComputePipelineDesc pipelineDesc{};
  pipelineDesc.shaderPath          = SHADER_DIR "/cull_lights.comp.spv";
  pipelineDesc.pushConstantSize    = sizeof(LightCullPC);
  pipelineDesc.descriptorSetLayout = setLayout;
  void* pipeline = backend.createComputePipeline(pipelineDesc);

  void* set = backend.allocateDescriptorSet(setLayout);
  RHIDescriptorWrite writes[3] = {
    {0, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, lightsBuf.handle,  0, sizeof(lights)},
    {1, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, countsBuf.handle,  0, tileCount * sizeof(u32)},
    {2, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, indicesBuf.handle, 0, tileCount * kMaxLightsPerTile * sizeof(u32)},
  };
  backend.updateDescriptorSet(set, writes, 3);

  LightCullPC pc{};
  pc.invViewProj    = invViewProj;
  pc.cameraPosition = glm::vec4(eye, 1.0f);
  pc.tileGrid        = glm::uvec4(kTilesX, kTilesY, kTileSize, kMaxLightsPerTile);
  pc.screenAndLights = glm::uvec4(kScreenSize, kScreenSize, kLightCount, 0u);

  VkCommandBuffer cmd = static_cast<VkCommandBuffer>(backend.getCurrentCommandBuffer());
  VkCommandBufferBeginInfo beginInfo{};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS);

  backend.bindPipeline(cmd, pipeline);
  backend.bindDescriptorSet(cmd, pipeline, 0, set);
  backend.pushConstants(cmd, pipeline, RHI_SHADER_STAGE_COMPUTE, 0, sizeof(pc), &pc);
  backend.dispatch(cmd, 1, 1, 1); // ceil(1/8) groups of local_size 8x8 covers the single tile

  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  const auto* handles = static_cast<const VkRHINativeHandles*>(backend.getNativeHandles());
  VkSubmitInfo submitInfo{};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.commandBufferCount = 1;
  submitInfo.pCommandBuffers    = &cmd;
  REQUIRE(vkQueueSubmit(handles->queue, 1, &submitInfo, VK_NULL_HANDLE) == VK_SUCCESS);
  vkQueueWaitIdle(handles->queue);

  u32 count = 0;
  void* mappedCounts = backend.map(countsBuf.block);
  std::memcpy(&count, mappedCounts, sizeof(u32));
  backend.unmap(countsBuf.block);
  CHECK(count == 1u);

  u32 indices[kMaxLightsPerTile] = {};
  void* mappedIndices = backend.map(indicesBuf.block);
  std::memcpy(indices, mappedIndices, sizeof(indices));
  backend.unmap(indicesBuf.block);
  CHECK(indices[0] == 0u); // only light #0 (in-frustum point light) should be present

  backend.freeDescriptorSet(set);
  backend.destroyPipeline(pipeline);
  backend.destroyDescriptorSetLayout(setLayout);
  backend.freePool(lightsBuf.block);
  backend.destroyBuffer(lightsBuf.handle);
  backend.freePool(countsBuf.block);
  backend.destroyBuffer(countsBuf.handle);
  backend.freePool(indicesBuf.block);
  backend.destroyBuffer(indicesBuf.handle);
}

#endif // RENDERER_VULKAN
