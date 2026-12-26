#include "renderer/renderer.h"
#include "rhi/vulkan/VkRHIBackend.h"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>

#include "rg/RenderGraph.h"
#include "renderer/frame_constants.h"
#include "renderer/light_registry.h"
#include "renderer/model_loader.h"
#include "renderer/model_registry.h"
#include "renderer/texture_atlas.h"
#include "renderer/texture_registry.h"

#include "app/debug_ui.h"
#include "app/gpu_profiler_ui.h"
#include "app/memory_graph_ui.h"
#include <imgui.h>

namespace {

void printSceneStats(const char* path, const Scene& scene) {
  printf("[model] %s\n", path);
  printf("  meshes:   %u\n", static_cast<unsigned>(scene.meshes.size()));
  printf("  vertices: %u\n", static_cast<unsigned>(scene.vertices.size()));
  printf("  indices:  %u\n", static_cast<unsigned>(scene.indices.size()));
  for (const Mesh& m : scene.meshes) {
    printf("    '%s' firstIndex=%u indexCount=%u\n",
           m.name.c_str(), static_cast<unsigned>(m.firstIndex),
           static_cast<unsigned>(m.indexCount));
  }
}

// Conservative world-space scale for a bounding sphere under a (possibly non-uniform) transform:
// the longest of the transform's basis vectors.
float maxBasisVectorLength(const glm::mat4& m) {
  const float lx = glm::length(glm::vec3(m[0]));
  const float ly = glm::length(glm::vec3(m[1]));
  const float lz = glm::length(glm::vec3(m[2]));
  return std::max({ lx, ly, lz });
}

SceneBounds computeWorldBounds(const World& world, const ModelRegistry& registry) {
  glm::vec3 lo(std::numeric_limits<float>::max());
  glm::vec3 hi(std::numeric_limits<float>::lowest());
  bool any = false;

  for (const ModelInstance& instance : world.instances) {
    const ModelAsset* asset = registry.find(instance.handle);
    if (!asset) continue;

    const glm::vec3 center = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
    const float radius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
    lo = glm::min(lo, center - glm::vec3(radius));
    hi = glm::max(hi, center + glm::vec3(radius));
    any = true;
  }

  if (!any) return SceneBounds{};

  SceneBounds bounds;
  bounds.center = (lo + hi) * 0.5f;
  bounds.radius = glm::length(hi - lo) * 0.5f;
  if (bounds.radius < 1e-4f) bounds.radius = 1e-4f;
  return bounds;
}

void frameCamera(World& world, const ModelRegistry& registry) {
  const SceneBounds bounds = computeWorldBounds(world, registry);
  const float tanHalfFov = std::tan(glm::radians(world.camera.fovY() * 0.5f));
  const float distance   = bounds.radius / std::max(tanHalfFov, 1e-3f) * 1.5f;

  // OBJ units vary (Sponza is ~3700 wide), so a fixed far plane can clip the whole model.
  world.camera.setPerspective(world.camera.fovY(), bounds.radius * 1e-3f, distance + bounds.radius * 2.0f);
  world.camera.setPosition(bounds.center + glm::vec3(0.0f, 0.0f, distance));
  world.camera.setRotation(-90.0f, 0.0f);
}

void drawScenePanel(World& world, ModelRegistry& registry, std::vector<ModelHandle>& removeRequested) {
  ImGui::Text("Models: %u", static_cast<unsigned>(world.instances.size()));
  if (ImGui::Button("Frame scene")) frameCamera(world, registry);

  ImGui::Separator();
  for (size_t i = 0; i < world.instances.size(); ++i) {
    const ModelInstance& instance = world.instances[i];
    const ModelAsset* asset = registry.find(instance.handle);

    ImGui::PushID(static_cast<int>(i));
    ImGui::Text("%s", asset && !asset->sourcePath.empty() ? asset->sourcePath.c_str() : "(cube)");
    if (asset) {
      ImGui::SameLine();
      ImGui::TextDisabled("verts=%u tris=%u", asset->vertexCount, asset->indexCount / 3);
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove")) removeRequested.push_back(instance.handle);
    ImGui::PopID();
  }

  if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
    glm::vec3 position = world.camera.position();
    if (ImGui::DragFloat3("Position", &position.x, 0.05f)) world.camera.setPosition(position);

    float yaw   = world.camera.yaw();
    float pitch = world.camera.pitch();
    bool changed = ImGui::DragFloat("Yaw", &yaw, 0.5f);
    changed |= ImGui::DragFloat("Pitch", &pitch, 0.5f);
    if (changed) world.camera.setRotation(yaw, pitch);

    float fov = world.camera.fovY();
    if (ImGui::DragFloat("FOV", &fov, 0.1f, 1.0f, 179.0f))
      world.camera.setPerspective(fov, world.camera.nearPlane(), world.camera.farPlane());

    ImGui::Text("Aspect: %.3f", world.camera.aspect());
  }

  if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
    glm::vec3 direction = world.sun.direction;
    if (ImGui::DragFloat3("Direction", &direction.x, 0.01f)) {
      // Avoid a zero vector: directionToLight() normalizes it.
      if (glm::dot(direction, direction) > 1e-8f) world.sun.direction = direction;
    }
    ImGui::ColorEdit3("Color", &world.sun.color.x);
    ImGui::DragFloat("Intensity", &world.sun.intensity, 0.01f, 0.0f, 100.0f);
    ImGui::ColorEdit3("Ambient", &world.ambient.x);
  }
}

void drawLightPanel(LightRegistry& lightRegistry, std::vector<LightHandle>& removeRequested) {
  ImGui::Text("Lights: %u", lightRegistry.count());

  if (ImGui::Button("Add Point")) {
    lightRegistry.add(LightType::Point, glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                       glm::vec3(1.0f, 1.0f, 1.0f), 1.0f, 8.0f);
  }
  ImGui::SameLine();
  if (ImGui::Button("Add Spot")) {
    lightRegistry.add(LightType::Spot, glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                       glm::vec3(1.0f, 1.0f, 1.0f), 1.0f, 8.0f, 20.0f, 30.0f);
  }

  ImGui::Separator();
  for (Light& light : lightRegistry.lights()) {
    ImGui::PushID(static_cast<int>(light.handle.id));

    const char* typeName = light.type == LightType::Point ? "Point" : light.type == LightType::Spot ? "Spot" : "Directional";
    ImGui::Text("%s #%u", typeName, light.handle.id);
    ImGui::SameLine();
    if (ImGui::Button("Remove")) removeRequested.push_back(light.handle);

    ImGui::DragFloat3("Position", &light.position.x, 0.05f);
    ImGui::ColorEdit3("Color", &light.color.x);
    ImGui::DragFloat("Intensity", &light.intensity, 0.01f, 0.0f, 100.0f);
    ImGui::DragFloat("Range", &light.range, 0.05f, 0.01f, 1000.0f);

    if (light.type == LightType::Spot) {
      // Yaw/pitch, same convention as PerspectiveCamera::forward() - aim it like a flashlight
      // instead of typing a raw direction vector.
      const glm::vec3 dirNorm = glm::normalize(light.direction);
      float yaw   = glm::degrees(std::atan2(dirNorm.z, dirNorm.x));
      float pitch = glm::degrees(std::asin(glm::clamp(dirNorm.y, -1.0f, 1.0f)));

      bool aimChanged = ImGui::DragFloat("Yaw", &yaw, 0.5f);
      aimChanged |= ImGui::DragFloat("Pitch", &pitch, 0.5f, -89.0f, 89.0f);
      if (aimChanged) {
        const float yawRad   = glm::radians(yaw);
        const float pitchRad = glm::radians(pitch);
        const float cosPitch = std::cos(pitchRad);
        light.direction = glm::normalize(glm::vec3(std::cos(yawRad) * cosPitch,
                                                     std::sin(pitchRad),
                                                     std::sin(yawRad) * cosPitch));
      }

      ImGui::DragFloat("Inner cone (deg)", &light.innerConeAngleDeg, 0.5f, 0.0f, 89.0f);
      ImGui::DragFloat("Outer cone (deg)", &light.outerConeAngleDeg, 0.5f, 0.0f, 89.0f);
    }

    ImGui::Separator();
    ImGui::PopID();
  }
}

// One quad (4 vertices, CCW as seen from outside) per cube face, with a correct
// per-face normal - dedicated vertices per face (24, not 8) so each face gets flat
// shading instead of blended corner normals.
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
  face({ 1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0,  verts); // +X
  face({-1, 0, 0}, {0, 0, 1}, {0, 1, 0}, 4,  verts); // -X
  face({ 0, 1, 0}, {0, 0, 1}, {1, 0, 0}, 8,  verts); // +Y
  face({ 0,-1, 0}, {1, 0, 0}, {0, 0, 1}, 12, verts); // -Y
  face({ 0, 0, 1}, {1, 0, 0}, {0, 1, 0}, 16, verts); // +Z
  face({ 0, 0,-1}, {0, 1, 0}, {1, 0, 0}, 20, verts); // -Z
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

// One descriptor set per frame-in-flight slot - see lightingSets/presentSets below.
std::vector<void*> allocatePerFrameSets(IRHIBackend* backend, void* layout, u32 count) {
  std::vector<void*> sets(count);
  for (void*& set : sets) set = backend->allocateDescriptorSet(layout);
  return sets;
}

void freePerFrameSets(IRHIBackend* backend, const std::vector<void*>& sets) {
  for (void* set : sets) backend->freeDescriptorSet(set);
}

// Loads each material's textures (if any) and stores the resulting GPU array indices on the
// material, so the draw loop never has to re-resolve a texture path -> index itself. One
// resolution per Material, not per Mesh - meshes sharing a material share the result.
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

// Grow-only storage buffer rebuilt from CPU data every frame - same pattern as LightRegistry's
// own buffer, for data (like per-light shadow matrices) that isn't owned by a registry.
//
// One slot per frame-in-flight: frames are pipelined (CPU can be recording frame N+1 while the
// GPU is still reading frame N's data), so a single shared buffer written directly from the CPU
// every frame would race with whichever frame the GPU hasn't finished with yet - visible as the
// sampled shadow/light data subtly lagging or tearing, worse the faster that data changes from
// frame to frame (e.g. shadow cascades during fast camera rotation). beginFrame() already fences
// -waits for the frame that last used slot `getCurrentFrameIndex()`, so once that index is
// current it's safe to grow/overwrite this slot without any extra wait.
struct GrowableBuffer {
  struct Slot {
    void*          handle   = nullptr;
    u32            capacity = 0;
    RHIMemoryBlock block{};
  };
  std::vector<Slot> slots;

  // Mirrors slots[currentFrame] after the latest uploadToGrowableBuffer() call, so call sites
  // can keep reading buf.handle/buf.capacity right after uploading, same as before.
  void* handle   = nullptr;
  u32   capacity = 0;
};

void uploadToGrowableBuffer(IRHIBackend* backend, GrowableBuffer& buf, const void* data, u32 size) {
  if (buf.slots.empty()) buf.slots.resize(backend->getMaxFramesInFlight());
  GrowableBuffer::Slot& slot = buf.slots[backend->getCurrentFrameIndex()];

  const u32 required = std::max(size, 1u);
  if (required > slot.capacity) {
    // Double instead of growing to exactly `required` - growing by exactly one light's worth
    // of data every single time a light is added would regrow on every add instead of amortizing.
    const u32 newCapacity = std::max(required, slot.capacity * 2);

    if (slot.handle) backend->destroyBuffer(slot.handle);
    if (slot.capacity > 0) backend->freePool(slot.block);
    slot.handle = backend->createBuffer(RHIBufferDesc{newCapacity, RHI_USAGE_STORAGE_BUFFER});
    const RHIMemoryRequirements req = backend->getMemoryRequirements(slot.handle, RHI_RESOURCE_BUFFER);
    slot.block = backend->allocatePool(req.size, RHI_MEMORY_CPU_TO_GPU);
    backend->bindMemory(slot.handle, RHI_RESOURCE_BUFFER, slot.block, 0);
    slot.capacity = newCapacity;
  }
  if (size > 0) {
    void* mapped = backend->map(slot.block);
    std::memcpy(mapped, data, size);
    backend->unmap(slot.block);
  }

  buf.handle   = slot.handle;
  buf.capacity = slot.capacity;
}

void destroyGrowableBuffer(IRHIBackend* backend, GrowableBuffer& buf) {
  for (GrowableBuffer::Slot& slot : buf.slots) {
    if (slot.handle) backend->destroyBuffer(slot.handle);
    if (slot.capacity > 0) backend->freePool(slot.block);
  }
  buf.slots.clear();
  buf.handle = nullptr;
  buf.capacity = 0;
}

RHIRect atlasRectToRHIRect(u32 atlasSizePx, const AtlasRect& r) {
  return RHIRect{
    static_cast<u32>(r.u * atlasSizePx), static_cast<u32>(r.v * atlasSizePx),
    static_cast<u32>(r.uSize * atlasSizePx), static_cast<u32>(r.vSize * atlasSizePx),
  };
}

} // namespace

int main(int argc, char** argv) {
  const char* modelPath = nullptr;
  bool infoOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--info") == 0) infoOnly = true;
    else if (!modelPath) modelPath = argv[i];
  }

  Scene initialModel;
  if (modelPath) {
    const ModelLoadResult r = loadOBJ(modelPath, initialModel);
    if (!r.ok) {
      fprintf(stderr, "[model] load failed: %s\n", r.error.c_str());
      return 1;
    }
    printSceneStats(modelPath, initialModel);
  }
  if (infoOnly) return 0;

  glfwInit();
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  GLFWwindow* window = glfwCreateWindow(1280, 720, "Cascade Renderer - ImGui & Vulkan", nullptr, nullptr);

  {
    Renderer renderer;
    renderer.init(RHIBackendType::Vulkan);

    auto* native = static_cast<const VkRHINativeHandles*>(renderer.getNativeHandles());

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(native->instance, window, nullptr, &surface) != VK_SUCCESS) {
      throw std::runtime_error("Failed to create window surface.");
    }

    int fbWidth, fbHeight;
    glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
    renderer.createSwapChain(static_cast<void*>(surface), fbWidth, fbHeight);

    RenderGraph& rg = renderer.graph();
    IRHIBackend* backend = renderer.backend();

    World world;
    world.camera.setPerspective(60.0f, 0.1f, 100.0f);
    world.camera.setPosition({0.0f, 0.0f, 3.0f});
    world.camera.setRotation(-90.0f, 0.0f);
    world.camera.setAspect(static_cast<float>(fbWidth) / static_cast<float>(fbHeight));

    ModelRegistry registry;
    TextureRegistry textureRegistry;
    if (modelPath) {
      resolveMaterialTextures(backend, textureRegistry, initialModel);
      const ModelHandle handle = registry.add(backend, modelPath, std::move(initialModel));
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), false });
      frameCamera(world, registry);
    } else {
      Scene cube = makeCubeScene();
      resolveMaterialTextures(backend, textureRegistry, cube);
      const ModelHandle handle = registry.add(backend, "", std::move(cube));
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), true });
    }

    // Not wired into lighting.frag yet (see push to multi-light support) - one hardcoded
    // point light so LightCull has something real to cull against.
    LightRegistry lightRegistry;
    lightRegistry.add(LightType::Point, glm::vec3(1.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                       glm::vec3(1.0f, 0.9f, 0.7f), 3.0f, 8.0f);

    // Shared shadow atlas for point/spot lights - directional has its own cascade atlas below.
    // Point lights need 6 tiles (cube faces), spot lights need 1.
    TextureAtlas shadowAtlas;
    GrowableBuffer shadowInfoBuffer; // GPUShadowInfo[], parallel-indexed with lightRegistry.lights()

    // Cascaded shadow maps for the directional light - one tile per cascade, same atlas/setViewport
    // pattern as shadowAtlas above. Grid size must match kNumCascades.
    TextureAtlas cascadeAtlas(2, 4096);
    GrowableBuffer cascadeDataBuffer; // one GPUCascadeData, rebuilt every frame
    GrowableBuffer objectDataBuffer;  // ObjectData[], rebuilt every frame - see the GBuffer pass

    const RHIVertexAttribute cubeAttributes[3] = {
      { 0, offsetof(Vertex, position), RHI_VERTEX_FLOAT3 },
      { 1, offsetof(Vertex, normal),   RHI_VERTEX_FLOAT3 },
      { 2, offsetof(Vertex, uv),       RHI_VERTEX_FLOAT2 },
    };

    if (backend->getMaxSamplerArrayCount() < TextureRegistry::kShaderArrayCapacity) {
      throw std::runtime_error("Device's sampler array limit is below TextureRegistry::kShaderArrayCapacity");
    }

    // binding 0: texture array (TextureRegistry). binding 1: per-object SSBO, gl_InstanceIndex.
    RHIDescriptorBinding gbufferBindings[2] = {
      { TextureRegistry::kTextureSetBinding, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER,
        TextureRegistry::kShaderArrayCapacity, RHI_SHADER_STAGE_FRAGMENT },
      { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, 1,
        static_cast<u32>(RHI_SHADER_STAGE_VERTEX | RHI_SHADER_STAGE_FRAGMENT) },
    };
    void* gbufferSetLayout = backend->createDescriptorSetLayout(gbufferBindings, 2);

    // GBuffer pass: writes albedo + normal (MRT) + depth
    RHIPipelineDesc gbufferPipelineDesc{};
    gbufferPipelineDesc.vertexShaderPath      = SHADER_DIR "/gbuffer.vert.spv";
    gbufferPipelineDesc.fragmentShaderPath    = SHADER_DIR "/gbuffer.frag.spv";
    gbufferPipelineDesc.colorFormats[0]       = RHI_FORMAT_RGBA8_UNORM;  // albedo
    gbufferPipelineDesc.colorFormats[1]       = RHI_FORMAT_RGBA16_FLOAT; // normal - needs negative components, UNORM would clamp them
    gbufferPipelineDesc.colorAttachmentCount  = 2;
    gbufferPipelineDesc.depthFormat           = RHI_FORMAT_D32_FLOAT;
    gbufferPipelineDesc.vertexAttributes      = cubeAttributes;
    gbufferPipelineDesc.vertexAttributeCount  = 3;
    gbufferPipelineDesc.vertexStride          = sizeof(Vertex);
    gbufferPipelineDesc.descriptorSetLayout   = gbufferSetLayout;
    void* gbufferPipeline = backend->createPipeline(gbufferPipelineDesc);

    // One set per frame-in-flight, same reasoning as lightingSets/cullSets below.
    std::vector<void*> gbufferSets = allocatePerFrameSets(backend, gbufferSetLayout, backend->getMaxFramesInFlight());
    for (void* set : gbufferSets) textureRegistry.writeDescriptors(backend, set);

    // Shadow pass: depth-only, renders every instance from the directional light's view.
    // Only position is bound - shadow.vert doesn't read normal/uv.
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
    void* shadowPipeline = backend->createPipeline(shadowPipelineDesc);

    // Light cull pass: one compute invocation per screen tile, builds per-tile light lists
    // for Lighting to consume later (not wired into lighting.frag yet - see ideas.md #20).
    constexpr u32 kTileSizePx       = 16;
    constexpr u32 kMaxLightsPerTile = 64;

    RHIDescriptorBinding cullBindings[3] = {
      { 0, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // lights
      { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // light counts
      { 2, RHI_DESCRIPTOR_STORAGE_BUFFER, 1, RHI_SHADER_STAGE_COMPUTE }, // light indices
    };
    void* cullSetLayout = backend->createDescriptorSetLayout(cullBindings, 3);

    RHIComputePipelineDesc cullPipelineDesc{};
    cullPipelineDesc.shaderPath          = SHADER_DIR "/cull_lights.comp.spv";
    cullPipelineDesc.pushConstantSize    = sizeof(LightCullPC);
    cullPipelineDesc.descriptorSetLayout = cullSetLayout;
    void* cullPipeline = backend->createComputePipeline(cullPipelineDesc);

    // Lighting pass: fullscreen triangle, samples the GBuffer + shadow map, writes HDR color
    RHIDescriptorBinding lightingBindings[10] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // albedo
      { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // normal
      { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // depth
      { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // shadow cascades (directional)
      { 4, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // shadow atlas (point/spot)
      { 5, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // lights
      { 6, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // shadow info
      { 7, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // light counts
      { 8, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // light indices
      { 9, RHI_DESCRIPTOR_STORAGE_BUFFER,         1, RHI_SHADER_STAGE_FRAGMENT }, // cascade data
    };
    void* lightingSetLayout = backend->createDescriptorSetLayout(lightingBindings, 10);

    RHIPipelineDesc lightingPipelineDesc{};
    lightingPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
    lightingPipelineDesc.fragmentShaderPath   = SHADER_DIR "/lighting.frag.spv";
    lightingPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
    lightingPipelineDesc.colorAttachmentCount = 1;
    lightingPipelineDesc.pushConstantSize     = sizeof(LightingPC);
    lightingPipelineDesc.pushConstantStages   = RHI_SHADER_STAGE_FRAGMENT;
    lightingPipelineDesc.descriptorSetLayout  = lightingSetLayout;
    lightingPipelineDesc.cullMode             = RHI_CULL_NONE;
    void* lightingPipeline = backend->createPipeline(lightingPipelineDesc);

    // One descriptor set per frame-in-flight slot - updating a single shared set would
    // race the other slot's still-pending GPU work (no vkQueueWaitIdle() anymore).
    const u32 framesInFlight = backend->getMaxFramesInFlight();
    std::vector<void*> lightingSets = allocatePerFrameSets(backend, lightingSetLayout, framesInFlight);
    std::vector<void*> cullSets     = allocatePerFrameSets(backend, cullSetLayout, framesInFlight);

    // Point sampling for the GBuffer reads - bilinear would blend unrelated normals/depths at edges.
    void* gbufferSampler = backend->createSampler(RHISamplerDesc{
      RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
    });

    // Bilinear sampling for shadow depth reads (cascades + point/spot atlas) - each PCF tap gets
    // a smoothly interpolated depth instead of a hard texel-sized step, softening the blocky/
    // staircase look a NEAREST sampler gives shadow edges at typical shadow-map resolutions.
    void* shadowSampler = backend->createSampler(RHISamplerDesc{
      RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
    });

    // Present pass: fullscreen triangle, tonemaps HDR color onto the backbuffer
    RHIDescriptorBinding presentBindings[1] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
    };
    void* presentSetLayout = backend->createDescriptorSetLayout(presentBindings, 1);

    RHIPipelineDesc presentPipelineDesc{};
    presentPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
    presentPipelineDesc.fragmentShaderPath   = SHADER_DIR "/present.frag.spv";
    presentPipelineDesc.colorFormats[0]      = RHI_FORMAT_BGRA8_SRGB; // matches chooseSwapSurfaceFormat()'s preferred format
    presentPipelineDesc.colorAttachmentCount = 1;
    presentPipelineDesc.pushConstantSize     = sizeof(PresentPC);
    presentPipelineDesc.pushConstantStages   = RHI_SHADER_STAGE_FRAGMENT;
    presentPipelineDesc.descriptorSetLayout  = presentSetLayout;
    presentPipelineDesc.cullMode             = RHI_CULL_NONE;
    void* presentPipeline = backend->createPipeline(presentPipelineDesc);

    std::vector<void*> presentSets = allocatePerFrameSets(backend, presentSetLayout, framesInFlight);

    void* hdrSampler = backend->createSampler(RHISamplerDesc{
      RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_FILTER_LINEAR, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
    });

    // Bloom: BloomExtract (hdrColor -> half-res bright-pass) -> BloomBlur (box blur) ->
    // Composite (hdrColor + blurred bloom -> hdrFinal, what Present's Lit mode reads). Only
    // reachable when something downstream reads hdrFinal, same as Lighting/hdrColor today -
    // so these are naturally skipped (not run, no GPU cost) in the raw G-buffer debug views.
    RHIDescriptorBinding bloomExtractBindings[1] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
    };
    void* bloomExtractSetLayout = backend->createDescriptorSetLayout(bloomExtractBindings, 1);
    RHIPipelineDesc bloomExtractPipelineDesc{};
    bloomExtractPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
    bloomExtractPipelineDesc.fragmentShaderPath   = SHADER_DIR "/bloom_extract.frag.spv";
    bloomExtractPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
    bloomExtractPipelineDesc.colorAttachmentCount = 1;
    bloomExtractPipelineDesc.descriptorSetLayout  = bloomExtractSetLayout;
    bloomExtractPipelineDesc.cullMode             = RHI_CULL_NONE;
    void* bloomExtractPipeline = backend->createPipeline(bloomExtractPipelineDesc);
    std::vector<void*> bloomExtractSets = allocatePerFrameSets(backend, bloomExtractSetLayout, framesInFlight);

    RHIDescriptorBinding bloomBlurBindings[1] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT },
    };
    void* bloomBlurSetLayout = backend->createDescriptorSetLayout(bloomBlurBindings, 1);
    RHIPipelineDesc bloomBlurPipelineDesc{};
    bloomBlurPipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
    bloomBlurPipelineDesc.fragmentShaderPath   = SHADER_DIR "/bloom_blur.frag.spv";
    bloomBlurPipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
    bloomBlurPipelineDesc.colorAttachmentCount = 1;
    bloomBlurPipelineDesc.descriptorSetLayout  = bloomBlurSetLayout;
    bloomBlurPipelineDesc.cullMode             = RHI_CULL_NONE;
    void* bloomBlurPipeline = backend->createPipeline(bloomBlurPipelineDesc);
    std::vector<void*> bloomBlurSets = allocatePerFrameSets(backend, bloomBlurSetLayout, framesInFlight);

    RHIDescriptorBinding compositeBindings[2] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // hdrColor
      { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // bloom
    };
    void* compositeSetLayout = backend->createDescriptorSetLayout(compositeBindings, 2);
    RHIPipelineDesc compositePipelineDesc{};
    compositePipelineDesc.vertexShaderPath     = SHADER_DIR "/fullscreen.vert.spv";
    compositePipelineDesc.fragmentShaderPath   = SHADER_DIR "/composite.frag.spv";
    compositePipelineDesc.colorFormats[0]      = RHI_FORMAT_RGBA16_FLOAT;
    compositePipelineDesc.colorAttachmentCount = 1;
    compositePipelineDesc.descriptorSetLayout  = compositeSetLayout;
    compositePipelineDesc.cullMode             = RHI_CULL_NONE;
    void* compositePipeline = backend->createPipeline(compositePipelineDesc);
    std::vector<void*> compositeSets = allocatePerFrameSets(backend, compositeSetLayout, framesInFlight);

    initDebugUI(renderer, window);
    rg.setProfilingEnabled(true);

    int debugViewMode = 0; // 0 = lit, 1 = albedo, 2 = normal, 3 = depth, 6 = shadow cascades, 7 = shadow atlas
    const char* kDebugViewModes[] = { "Lit", "Albedo", "Normal", "Depth", "BloomBright", "BloomBlur", "ShadowCascades", "ShadowAtlas" };
    GpuHistory gpuHistory;
    bool requestGraphDump = false;

    std::string currentModelPath = modelPath ? modelPath : "";
    char        modelPathInput[512] = {};
    std::snprintf(modelPathInput, sizeof(modelPathInput), "%s", currentModelPath.c_str());
    std::string loadError;
    bool loadRequested = false;
    bool cubeRequested = false;
    std::vector<ModelHandle> removeRequested;
    std::vector<LightHandle> lightRemoveRequested;

    uint64_t frameCount = 0;
    double lastTime = glfwGetTime();
    float rotationAngle = 0.0f;

    while (!glfwWindowShouldClose(window)) {
      glfwPollEvents();

      glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
      if (fbWidth > 0 && fbHeight > 0)
        world.camera.setAspect(static_cast<float>(fbWidth) / static_cast<float>(fbHeight));

      // Clamp dt so a stall (window resize, a debugger break) advances the rotation by a
      // bounded step instead of snapping to wherever wall-clock time now is.
      const double currentTime = glfwGetTime();
      const float dt = static_cast<float>(std::min(currentTime - lastTime, 0.1));
      lastTime = currentTime;
      rotationAngle += dt;

      for (ModelInstance& instance : world.instances) {
        if (!instance.animated) continue;
        instance.transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 0.5f, 0.0f)) *
                              glm::rotate(glm::mat4(1.0f), rotationAngle, glm::vec3(0.3f, 1.0f, 0.0f));
      }

      renderer.beginFrame();

      float cpuRecordMs = 0.0f;
      {
        void* cmdBuf = renderer.getCurrentCommandBuffer();

        // initialUsage=COLOR_ATTACHMENT: beginFrame() already transitioned this image there,
        // so RenderGraph's own entry barrier for "Present"'s write below becomes a no-op.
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

        // Bloom scratch targets - half-res, so (once gAlbedo/gNormal/gDepth free up after
        // Lighting) small enough to alias into that same freed memory window.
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

        lightRegistry.upload(backend);

        const u32 tilesX    = (static_cast<u32>(fbWidth)  + kTileSizePx - 1) / kTileSizePx;
        const u32 tilesY    = (static_cast<u32>(fbHeight) + kTileSizePx - 1) / kTileSizePx;
        const u32 tileCount = tilesX * tilesY;

        RGResourceHandle lightsBuf = rg.importBuffer("lights", RHI_MEMORY_CPU_TO_GPU,
          RHIBufferDesc{lightRegistry.bufferSize(), RHI_USAGE_STORAGE_BUFFER}, lightRegistry.buffer());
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
            void* cullSet = cullSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite writes[3] = {
              { 0, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightsBuf),    0, lightRegistry.bufferSize() },
              { 1, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightCounts),  0, tileCount * sizeof(u32) },
              { 2, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightIndices), 0, tileCount * kMaxLightsPerTile * sizeof(u32) },
            };
            backend->updateDescriptorSet(cullSet, writes, 3);

            backend->bindPipeline(cmd, cullPipeline);
            backend->bindDescriptorSet(cmd, cullPipeline, 0, cullSet);

            LightCullPC pc{};
            pc.invViewProj     = glm::inverse(world.camera.viewProjection());
            pc.cameraPosition  = glm::vec4(world.camera.position(), 1.0f);
            pc.tileGrid        = glm::uvec4(tilesX, tilesY, kTileSizePx, kMaxLightsPerTile);
            pc.screenAndLights = glm::uvec4(static_cast<u32>(fbWidth), static_cast<u32>(fbHeight), lightRegistry.count(), 0u);
            backend->pushConstants(cmd, cullPipeline, RHI_SHADER_STAGE_COMPUTE, 0, sizeof(pc), &pc);

            const u32 groupsX = (tilesX + 7) / 8;
            const u32 groupsY = (tilesY + 7) / 8;
            backend->dispatch(cmd, groupsX, groupsY, 1);
          }
        );

        // Point/spot shadow atlas: one pass, one draw loop per (light, cube face) tile via setViewport().
        shadowAtlas.reset();

        struct ShadowCastTask {
          glm::mat4 viewProj;
          RHIRect   rect;
        };
        std::vector<ShadowCastTask> shadowTasks;
        shadowTasks.reserve(shadowAtlas.capacity());

        const u32 atlasSizePx = shadowAtlas.textureSize();

        // Parallel-indexed with lightRegistry.lights() - lighting.frag looks up shadowInfos[lightIdx]
        // for whichever lights LightCull put in a given tile's list.
        std::vector<GPUShadowInfo> shadowInfos(lightRegistry.lights().size());
        for (GPUShadowInfo& info : shadowInfos) {
          for (int face = 0; face < 6; ++face) {
            info.viewProj[face]  = glm::mat4(1.0f);
            info.atlasRect[face] = glm::vec4(0.0f);
          }
        }

        size_t lightIdx = 0;
        for (const Light& light : lightRegistry.lights()) {
          GPUShadowInfo& info = shadowInfos[lightIdx++];
          if (light.type == LightType::Point) {
            const std::array<glm::mat4, 6> faces = computePointLightViewProj(light);
            for (u32 face = 0; face < 6; ++face) {
              const std::optional<AtlasRect> rect = shadowAtlas.allocate();
              if (!rect) break; // atlas full this frame - drop remaining shadow casters
              info.viewProj[face]  = faces[face];
              info.atlasRect[face] = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
              shadowTasks.push_back({ faces[face], atlasRectToRHIRect(atlasSizePx, *rect) });
            }
          } else if (light.type == LightType::Spot) {
            const std::optional<AtlasRect> rect = shadowAtlas.allocate();
            if (rect) {
              info.viewProj[0]  = computeSpotLightViewProj(light);
              info.atlasRect[0] = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
              shadowTasks.push_back({ info.viewProj[0], atlasRectToRHIRect(atlasSizePx, *rect) });
            }
          }
        }

        uploadToGrowableBuffer(backend, shadowInfoBuffer, shadowInfos.data(),
                                static_cast<u32>(shadowInfos.size() * sizeof(GPUShadowInfo)));
        RGResourceHandle shadowInfoBuf = rg.importBuffer("shadowInfo", RHI_MEMORY_CPU_TO_GPU,
          RHIBufferDesc{shadowInfoBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, shadowInfoBuffer.handle);

        RGResourceHandle shadowAtlasTex = rg.createImage("shadowAtlasTex", RHI_MEMORY_GPU_ONLY,
          RHITextureDesc{atlasSizePx, atlasSizePx, 1, 1, 1,
                         RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

        rg.addPass("ShadowAtlas", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
          [&](RenderGraph::PassBuilder& b) {
            shadowAtlasTex = b.write(shadowAtlasTex, RHI_USAGE_DEPTH_ATTACHMENT);
          },
          [&](RGResources&, void* cmd) {
            backend->bindPipeline(cmd, shadowPipeline);

            for (const ShadowCastTask& task : shadowTasks) {
              backend->setViewport(cmd, task.rect);
              const Frustum frustum = extractFrustum(task.viewProj);

              for (const ModelInstance& instance : world.instances) {
                const ModelAsset* asset = registry.find(instance.handle);
                if (!asset) continue;

                const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
                const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
                if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

                backend->bindVertexBuffer(cmd, asset->vertexBuffer, 0);
                backend->bindIndexBuffer(cmd, asset->indexBuffer, 0);

                for (const Mesh& mesh : asset->submeshes) {
                  ShadowPC pc{ task.viewProj * (instance.transform * mesh.transform) };
                  backend->pushConstants(cmd, shadowPipeline, RHI_SHADER_STAGE_VERTEX, 0, sizeof(pc), &pc);
                  backend->drawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
                }
              }
            }
          }
        );

        // Cascaded shadow maps: split the camera's own near/far range into kNumCascades, each
        // getting a tight world-space bound (vs. the whole scene) and its own atlas tile.
        cascadeAtlas.reset();
        const std::array<float, kNumCascades + 1> cascadeSplits =
          computeCascadeSplits(world.camera.nearPlane(), world.camera.farPlane());

        GPUCascadeData cascadeData{};
        std::vector<ShadowCastTask> cascadeTasks;
        cascadeTasks.reserve(kNumCascades);

        const u32 cascadeAtlasSizePx = cascadeAtlas.textureSize();
        for (u32 cascade = 0; cascade < kNumCascades; ++cascade) {
          const SceneBounds cascadeBounds = computeCascadeBounds(world.camera, cascadeSplits[cascade], cascadeSplits[cascade + 1],
                                                                  world.sun, cascadeAtlas.tileSize());
          const glm::mat4   cascadeViewProj = computeDirectionalLightViewProj(world.sun, cascadeBounds);
          const std::optional<AtlasRect> rect = cascadeAtlas.allocate();
          if (!rect) break; // grid has exactly kNumCascades slots - shouldn't happen

          cascadeData.viewProj[cascade]    = cascadeViewProj;
          cascadeData.atlasRect[cascade]   = glm::vec4(rect->u, rect->v, rect->uSize, rect->vSize);
          cascadeData.splitDepths[cascade] = cascadeSplits[cascade + 1];

          cascadeTasks.push_back({ cascadeViewProj, atlasRectToRHIRect(cascadeAtlasSizePx, *rect) });
        }

        uploadToGrowableBuffer(backend, cascadeDataBuffer, &cascadeData, sizeof(GPUCascadeData));
        RGResourceHandle cascadeDataBuf = rg.importBuffer("cascadeData", RHI_MEMORY_CPU_TO_GPU,
          RHIBufferDesc{cascadeDataBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, cascadeDataBuffer.handle);

        RGResourceHandle shadowCascadeTex = rg.createImage("shadowCascadeTex", RHI_MEMORY_GPU_ONLY,
          RHITextureDesc{cascadeAtlasSizePx, cascadeAtlasSizePx, 1, 1, 1,
                         RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

        rg.addPass("ShadowCascades", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            shadowCascadeTex = b.write(shadowCascadeTex, RHI_USAGE_DEPTH_ATTACHMENT);
          },
          [&](RGResources&, void* cmd) {
            backend->bindPipeline(cmd, shadowPipeline);

            for (const ShadowCastTask& task : cascadeTasks) {
              backend->setViewport(cmd, task.rect);
              const Frustum frustum = extractFrustum(task.viewProj);

              for (const ModelInstance& instance : world.instances) {
                const ModelAsset* asset = registry.find(instance.handle);
                if (!asset) continue;

                const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
                const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
                if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

                backend->bindVertexBuffer(cmd, asset->vertexBuffer, 0);
                backend->bindIndexBuffer(cmd, asset->indexBuffer, 0);

                for (const Mesh& mesh : asset->submeshes) {
                  ShadowPC pc{ task.viewProj * (instance.transform * mesh.transform) };
                  backend->pushConstants(cmd, shadowPipeline, RHI_SHADER_STAGE_VERTEX, 0, sizeof(pc), &pc);
                  backend->drawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
                }
              }
            }
          }
        );

        // One ObjectData entry per surviving submesh, indexed via gl_InstanceIndex (set
        // below as drawIndexed()'s firstInstance).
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
            const ModelAsset* asset = registry.find(instance.handle);
            if (!asset) continue;

            const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
            const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
            if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

            for (const Mesh& mesh : asset->submeshes) {
              const glm::mat4 model = instance.transform * mesh.transform;
              ObjectData obj{};
              obj.mvp   = viewProjection * model;
              obj.model = model;
              if (mesh.materialIndex != Mesh::kNoMaterial) {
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
              gbufferDraws.push_back({asset->vertexBuffer, asset->indexBuffer, mesh.firstIndex, mesh.indexCount});
            }
          }
        }

        uploadToGrowableBuffer(backend, objectDataBuffer, objectData.data(),
                                static_cast<u32>(objectData.size() * sizeof(ObjectData)));
        RGResourceHandle objectDataBuf = rg.importBuffer("objectData", RHI_MEMORY_CPU_TO_GPU,
          RHIBufferDesc{objectDataBuffer.capacity, RHI_USAGE_STORAGE_BUFFER}, objectDataBuffer.handle);

        rg.addPass("GBuffer", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            gAlbedo = b.write(gAlbedo, RHI_USAGE_COLOR_ATTACHMENT);
            gNormal = b.write(gNormal, RHI_USAGE_COLOR_ATTACHMENT);
            gDepth  = b.write(gDepth,  RHI_USAGE_DEPTH_ATTACHMENT);
            objectDataBuf = b.read(objectDataBuf, RHI_USAGE_STORAGE_BUFFER);
          },
          [&](RGResources& res, void* cmd) {
            void* gbufferSet = gbufferSets[backend->getCurrentFrameIndex()];

            RHIDescriptorWrite objectWrite{
              .binding = 1,
              .type = RHI_DESCRIPTOR_STORAGE_BUFFER,
              .bufferHandle = res.get(objectDataBuf),
              .bufferOffset = 0,
              .bufferRange = objectDataBuffer.capacity,
            };
            backend->updateDescriptorSet(gbufferSet, &objectWrite, 1);

            backend->bindPipeline(cmd, gbufferPipeline);
            backend->bindDescriptorSet(cmd, gbufferPipeline, 0, gbufferSet);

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
            gAlbedo         = b.read(gAlbedo,         RHI_USAGE_SAMPLED_TEXTURE);
            gNormal         = b.read(gNormal,         RHI_USAGE_SAMPLED_TEXTURE);
            gDepth          = b.read(gDepth,          RHI_USAGE_SAMPLED_TEXTURE);
            shadowCascadeTex = b.read(shadowCascadeTex, RHI_USAGE_SAMPLED_TEXTURE);
            shadowAtlasTex  = b.read(shadowAtlasTex,  RHI_USAGE_SAMPLED_TEXTURE);
            lightsBuf       = b.read(lightsBuf,       RHI_USAGE_STORAGE_BUFFER);
            shadowInfoBuf   = b.read(shadowInfoBuf,   RHI_USAGE_STORAGE_BUFFER);
            cascadeDataBuf  = b.read(cascadeDataBuf,  RHI_USAGE_STORAGE_BUFFER);
            lightCounts     = b.read(lightCounts,     RHI_USAGE_STORAGE_BUFFER);
            lightIndices    = b.read(lightIndices,    RHI_USAGE_STORAGE_BUFFER);
            hdrColor        = b.write(hdrColor, RHI_USAGE_COLOR_ATTACHMENT);
          },
          [&](RGResources& res, void* cmd) {
            void* lightingSet = lightingSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite writes[10] = {
              { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gAlbedo),          gbufferSampler, nullptr, 0, 0 },
              { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gNormal),          gbufferSampler, nullptr, 0, 0 },
              { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gDepth),           gbufferSampler, nullptr, 0, 0 },
              { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(shadowCascadeTex), shadowSampler, nullptr, 0, 0 },
              { 4, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(shadowAtlasTex),   shadowSampler, nullptr, 0, 0 },
              { 5, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightsBuf),      0, lightRegistry.bufferSize() },
              { 6, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(shadowInfoBuf),  0, shadowInfoBuffer.capacity },
              { 7, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightCounts),    0, tileCount * sizeof(u32) },
              { 8, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(lightIndices),   0, tileCount * kMaxLightsPerTile * sizeof(u32) },
              { 9, RHI_DESCRIPTOR_STORAGE_BUFFER, nullptr, nullptr, res.get(cascadeDataBuf), 0, cascadeDataBuffer.capacity },
            };
            backend->updateDescriptorSet(lightingSet, writes, 10);

            backend->bindPipeline(cmd, lightingPipeline);
            backend->bindDescriptorSet(cmd, lightingPipeline, 0, lightingSet);

            LightingPC pc = makeLightingConstants(world);
            pc.tileGrid = glm::uvec4(tilesX, kTileSizePx, kMaxLightsPerTile, 0u);
            backend->pushConstants(cmd, lightingPipeline, RHI_SHADER_STAGE_FRAGMENT, 0, sizeof(pc), &pc);
            backend->draw(cmd, 3, 1, 0, 0);
          }
        );

        rg.addPass("BloomExtract", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            hdrColor    = b.read(hdrColor, RHI_USAGE_SAMPLED_TEXTURE);
            bloomBright = b.write(bloomBright, RHI_USAGE_COLOR_ATTACHMENT);
          },
          [&](RGResources& res, void* cmd) {
            void* set = bloomExtractSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(hdrColor), hdrSampler, nullptr, 0, 0 };
            backend->updateDescriptorSet(set, &write, 1);

            backend->bindPipeline(cmd, bloomExtractPipeline);
            backend->bindDescriptorSet(cmd, bloomExtractPipeline, 0, set);
            backend->draw(cmd, 3, 1, 0, 0);
          }
        );

        rg.addPass("BloomBlur", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            bloomBright = b.read(bloomBright, RHI_USAGE_SAMPLED_TEXTURE);
            bloomBlur   = b.write(bloomBlur, RHI_USAGE_COLOR_ATTACHMENT);
          },
          [&](RGResources& res, void* cmd) {
            void* set = bloomBlurSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(bloomBright), hdrSampler, nullptr, 0, 0 };
            backend->updateDescriptorSet(set, &write, 1);

            backend->bindPipeline(cmd, bloomBlurPipeline);
            backend->bindDescriptorSet(cmd, bloomBlurPipeline, 0, set);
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
            void* set = compositeSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite writes[2] = {
              { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(hdrColor), hdrSampler, nullptr, 0, 0 },
              { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(bloomBlur), hdrSampler, nullptr, 0, 0 },
            };
            backend->updateDescriptorSet(set, writes, 2);

            backend->bindPipeline(cmd, compositePipeline);
            backend->bindDescriptorSet(cmd, compositePipeline, 0, set);
            backend->draw(cmd, 3, 1, 0, 0);
          }
        );

        rg.addPass("Present", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
          [&](RenderGraph::PassBuilder& b) {
            switch (debugViewMode) {
              case 1:  gAlbedo     = b.read(gAlbedo,     RHI_USAGE_SAMPLED_TEXTURE); break;
              case 2:  gNormal     = b.read(gNormal,     RHI_USAGE_SAMPLED_TEXTURE); break;
              case 3:  gDepth      = b.read(gDepth,      RHI_USAGE_SAMPLED_TEXTURE); break;
              case 4:  bloomBright = b.read(bloomBright, RHI_USAGE_SAMPLED_TEXTURE); break;
              case 5:  bloomBlur   = b.read(bloomBlur,   RHI_USAGE_SAMPLED_TEXTURE); break;
              case 6:  shadowCascadeTex = b.read(shadowCascadeTex, RHI_USAGE_SAMPLED_TEXTURE); break;
              case 7:  shadowAtlasTex   = b.read(shadowAtlasTex,   RHI_USAGE_SAMPLED_TEXTURE); break;
              default: hdrFinal      = b.read(hdrFinal,      RHI_USAGE_SAMPLED_TEXTURE); break;
            }
            backbuffer = b.write(backbuffer, RHI_USAGE_COLOR_ATTACHMENT);
          },
          [&](RGResources& res, void* cmd) {
            void* source;
            void* sampler;
            switch (debugViewMode) {
              case 1:  source = res.get(gAlbedo);     sampler = gbufferSampler; break;
              case 2:  source = res.get(gNormal);     sampler = gbufferSampler; break;
              case 3:  source = res.get(gDepth);      sampler = gbufferSampler; break;
              case 4:  source = res.get(bloomBright); sampler = hdrSampler;     break;
              case 5:  source = res.get(bloomBlur);   sampler = hdrSampler;     break;
              case 6:  source = res.get(shadowCascadeTex); sampler = shadowSampler; break;
              case 7:  source = res.get(shadowAtlasTex);   sampler = shadowSampler; break;
              default: source = res.get(hdrFinal);       sampler = hdrSampler;     break;
            }

            void* presentSet = presentSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite write{ 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, source, sampler, nullptr, 0, 0 };
            backend->updateDescriptorSet(presentSet, &write, 1);

            backend->bindPipeline(cmd, presentPipeline);
            backend->bindDescriptorSet(cmd, presentPipeline, 0, presentSet);

            PresentPC pc = makePresentConstants(1.0f, debugViewMode);
            backend->pushConstants(cmd, presentPipeline, RHI_SHADER_STAGE_FRAGMENT, 0, sizeof(pc), &pc);
            backend->draw(cmd, 3, 1, 0, 0);
          }
        );

        const auto recordStart = std::chrono::high_resolution_clock::now();
        rg.compile();
        rg.plan();
        rg.allocate();
        rg.execute(cmdBuf);
        cpuRecordMs = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - recordStart).count();
        if (frameCount == 0 || requestGraphDump) {
          rg.dumpJSON("graph.json");
          requestGraphDump = false;
        }
      }

      beginDebugUIFrame();
      ImGui::Begin("Cascade Renderer Debug");
      ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
      ImGui::Text("Frame: %llu", frameCount++);
      ImGui::Combo("View", &debugViewMode, kDebugViewModes, IM_ARRAYSIZE(kDebugViewModes));

      ImGui::Separator();
      ImGui::Text("GPU");
      ImGui::Dummy(ImVec2(0.0f, 4.0f));
      pushGpuHistorySample(gpuHistory, rg.passTimings(), cpuRecordMs);
      renderGpuHistoryGraph(gpuHistory);

      ImGui::Separator();
      ImGui::Text("Memory");
      if (ImGui::Button("Dump graph.json")) requestGraphDump = true;
      renderMemoryGraph(rg);
      ImGui::End();

      ImGui::Begin("Scene Control Panel");
      ImGui::InputText("OBJ path", modelPathInput, sizeof(modelPathInput));
      if (ImGui::Button("Load model")) loadRequested = true;
      ImGui::SameLine();
      if (ImGui::Button("Default cube")) cubeRequested = true;
      if (!loadError.empty())
        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "%s", loadError.c_str());
      ImGui::Separator();
      drawScenePanel(world, registry, removeRequested);
      ImGui::Separator();
      drawLightPanel(lightRegistry, lightRemoveRequested);
      ImGui::End();

      renderDebugUI(renderer);

      rg.reset();

      renderer.endFrame();

      // Deferred past endFrame() so the GPU is no longer reading the buffers these touch.
      if (loadRequested || cubeRequested || !removeRequested.empty() || !lightRemoveRequested.empty()) {
        backend->waitIdle();

        for (ModelHandle handle : removeRequested) {
          registry.remove(backend, handle);
          world.instances.erase(
            std::remove_if(world.instances.begin(), world.instances.end(),
                            [&](const ModelInstance& inst) { return inst.handle == handle; }),
            world.instances.end());
        }
        removeRequested.clear();

        for (LightHandle handle : lightRemoveRequested) lightRegistry.remove(handle);
        lightRemoveRequested.clear();

        if (cubeRequested) {
          const float aspect = world.camera.aspect();
          const float fov    = world.camera.fovY();
          const float nearP  = world.camera.nearPlane();
          const float farP   = world.camera.farPlane();

          registry.destroyAll(backend);
          world.instances.clear();

          world.camera.setAspect(aspect);
          world.camera.setPerspective(fov, nearP, farP);
          world.camera.setPosition({0.0f, 0.0f, 3.0f});
          world.camera.setRotation(-90.0f, 0.0f);

          Scene cube = makeCubeScene();
          resolveMaterialTextures(backend, textureRegistry, cube);
          const ModelHandle handle = registry.add(backend, "", std::move(cube));
          world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), true });

          currentModelPath.clear();
          loadError.clear();
        } else if (loadRequested) {
          Scene loaded;
          const ModelLoadResult r = loadOBJ(modelPathInput, loaded);
          if (!r.ok) {
            loadError = r.error;
          } else {
            printSceneStats(modelPathInput, loaded);
            resolveMaterialTextures(backend, textureRegistry, loaded);
            for (void* set : gbufferSets) textureRegistry.writeDescriptors(backend, set);
            const ModelHandle handle = registry.add(backend, modelPathInput, std::move(loaded));
            world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), false });

            currentModelPath = modelPathInput;
            loadError.clear();
            frameCamera(world, registry);
          }
        }
        loadRequested = false;
        cubeRequested = false;
      }
    }

    // Resources below are destroyed directly, not through the render graph's own
    // frame-in-flight-aware release path - wait for any still-pending command buffer
    // to finish before tearing them down.
    backend->waitIdle();

    backend->destroySampler(hdrSampler);
    freePerFrameSets(backend, presentSets);
    backend->destroyPipeline(presentPipeline);
    backend->destroyDescriptorSetLayout(presentSetLayout);

    freePerFrameSets(backend, compositeSets);
    backend->destroyPipeline(compositePipeline);
    backend->destroyDescriptorSetLayout(compositeSetLayout);

    freePerFrameSets(backend, bloomBlurSets);
    backend->destroyPipeline(bloomBlurPipeline);
    backend->destroyDescriptorSetLayout(bloomBlurSetLayout);

    freePerFrameSets(backend, bloomExtractSets);
    backend->destroyPipeline(bloomExtractPipeline);
    backend->destroyDescriptorSetLayout(bloomExtractSetLayout);

    backend->destroySampler(gbufferSampler);
    backend->destroySampler(shadowSampler);
    freePerFrameSets(backend, lightingSets);
    backend->destroyPipeline(lightingPipeline);
    backend->destroyDescriptorSetLayout(lightingSetLayout);

    freePerFrameSets(backend, gbufferSets);
    textureRegistry.destroyAll(backend);
    backend->destroyPipeline(gbufferPipeline);
    backend->destroyDescriptorSetLayout(gbufferSetLayout);
    backend->destroyPipeline(shadowPipeline);

    freePerFrameSets(backend, cullSets);
    backend->destroyPipeline(cullPipeline);
    backend->destroyDescriptorSetLayout(cullSetLayout);

    registry.destroyAll(backend);
    lightRegistry.destroyAll(backend);
    destroyGrowableBuffer(backend, shadowInfoBuffer);
    destroyGrowableBuffer(backend, cascadeDataBuffer);
    destroyGrowableBuffer(backend, objectDataBuffer);

    shutdownDebugUI();
  }

  glfwDestroyWindow(window);
  glfwTerminate();

  return 0;
}
