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
#include "renderer/model_loader.h"
#include "renderer/model_registry.h"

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

constexpr u32 kShadowMapSize = 2048;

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
    if (modelPath) {
      const ModelHandle handle = registry.add(backend, modelPath, std::move(initialModel));
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), false });
      frameCamera(world, registry);
    } else {
      const ModelHandle handle = registry.add(backend, "", makeCubeScene());
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), true });
    }

    const RHIVertexAttribute cubeAttributes[3] = {
      { 0, offsetof(Vertex, position), RHI_VERTEX_FLOAT3 },
      { 1, offsetof(Vertex, normal),   RHI_VERTEX_FLOAT3 },
      { 2, offsetof(Vertex, uv),       RHI_VERTEX_FLOAT2 },
    };

    // GBuffer pass: writes albedo + normal (MRT) + depth
    RHIPipelineDesc gbufferPipelineDesc{};
    gbufferPipelineDesc.vertexShaderPath      = SHADER_DIR "/gbuffer.vert.spv";
    gbufferPipelineDesc.fragmentShaderPath    = SHADER_DIR "/gbuffer.frag.spv";
    gbufferPipelineDesc.colorFormats[0]       = RHI_FORMAT_RGBA8_UNORM;  // albedo
    gbufferPipelineDesc.colorFormats[1]       = RHI_FORMAT_RGBA16_FLOAT; // normal - needs negative components, UNORM would clamp them
    gbufferPipelineDesc.colorAttachmentCount  = 2;
    gbufferPipelineDesc.depthFormat           = RHI_FORMAT_D32_FLOAT;
    gbufferPipelineDesc.pushConstantSize      = sizeof(GbufferPC);
    gbufferPipelineDesc.vertexAttributes      = cubeAttributes;
    gbufferPipelineDesc.vertexAttributeCount  = 3;
    gbufferPipelineDesc.vertexStride          = sizeof(Vertex);
    void* gbufferPipeline = backend->createPipeline(gbufferPipelineDesc);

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

    // Lighting pass: fullscreen triangle, samples the GBuffer + shadow map, writes HDR color
    RHIDescriptorBinding lightingBindings[4] = {
      { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // albedo
      { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // normal
      { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // depth
      { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, 1, RHI_SHADER_STAGE_FRAGMENT }, // shadow map
    };
    void* lightingSetLayout = backend->createDescriptorSetLayout(lightingBindings, 4);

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

    // Point sampling for the GBuffer reads - bilinear would blend unrelated normals/depths at edges.
    void* gbufferSampler = backend->createSampler(RHISamplerDesc{
      RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_FILTER_NEAREST, RHI_ADDRESS_CLAMP_TO_EDGE, 1.0f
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

    int debugViewMode = 0; // 0 = lit, 1 = albedo, 2 = normal, 3 = depth, 6 = shadow map
    const char* kDebugViewModes[] = { "Lit", "Albedo", "Normal", "Depth", "BloomBright", "BloomBlur", "ShadowMap" };
    GpuHistory gpuHistory;
    bool requestGraphDump = false;

    std::string currentModelPath = modelPath ? modelPath : "";
    char        modelPathInput[512] = {};
    std::snprintf(modelPathInput, sizeof(modelPathInput), "%s", currentModelPath.c_str());
    std::string loadError;
    bool loadRequested = false;
    bool cubeRequested = false;
    std::vector<ModelHandle> removeRequested;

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

        RGResourceHandle shadowMap = rg.createImage("shadowMap", RHI_MEMORY_GPU_ONLY,
          RHITextureDesc{kShadowMapSize, kShadowMapSize, 1, 1, 1,
                         RHI_FORMAT_D32_FLOAT, RHI_USAGE_DEPTH_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});

        const glm::mat4 lightViewProj = computeDirectionalLightViewProj(world.sun, computeWorldBounds(world, registry));

        rg.addPass("ShadowMap", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            shadowMap = b.write(shadowMap, RHI_USAGE_DEPTH_ATTACHMENT);
          },
          [&](RGResources&, void* cmd) {
            backend->bindPipeline(cmd, shadowPipeline);

            for (const ModelInstance& instance : world.instances) {
              const ModelAsset* asset = registry.find(instance.handle);
              if (!asset) continue;

              backend->bindVertexBuffer(cmd, asset->vertexBuffer, 0);
              backend->bindIndexBuffer(cmd, asset->indexBuffer, 0);

              for (const Mesh& mesh : asset->submeshes) {
                ShadowPC pc{ lightViewProj * (instance.transform * mesh.transform) };
                backend->pushConstants(cmd, shadowPipeline, RHI_SHADER_STAGE_VERTEX, 0, sizeof(pc), &pc);
                backend->drawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
              }
            }
          }
        );

        rg.addPass("GBuffer", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            gAlbedo = b.write(gAlbedo, RHI_USAGE_COLOR_ATTACHMENT);
            gNormal = b.write(gNormal, RHI_USAGE_COLOR_ATTACHMENT);
            gDepth  = b.write(gDepth,  RHI_USAGE_DEPTH_ATTACHMENT);
          },
          [&](RGResources&, void* cmd) {
            backend->bindPipeline(cmd, gbufferPipeline);

            const glm::mat4 viewProjection = world.camera.viewProjection();
            const Frustum   frustum        = extractFrustum(viewProjection);

            for (const ModelInstance& instance : world.instances) {
              const ModelAsset* asset = registry.find(instance.handle);
              if (!asset) continue;

              const glm::vec3 worldCenter = glm::vec3(instance.transform * glm::vec4(asset->bounds.center, 1.0f));
              const float     worldRadius = asset->bounds.radius * maxBasisVectorLength(instance.transform);
              if (!frustumContainsSphere(frustum, worldCenter, worldRadius)) continue;

              backend->bindVertexBuffer(cmd, asset->vertexBuffer, 0);
              backend->bindIndexBuffer(cmd, asset->indexBuffer, 0);

              for (const Mesh& mesh : asset->submeshes) {
                const glm::mat4 model = instance.transform * mesh.transform;
                GbufferPC pc{ viewProjection * model, model };
                backend->pushConstants(cmd, gbufferPipeline, RHI_SHADER_STAGE_VERTEX, 0, sizeof(pc), &pc);
                backend->drawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, 0, 0);
              }
            }
          }
        );

        rg.addPass("Lighting", RG_PASS_RASTER,
          [&](RenderGraph::PassBuilder& b) {
            gAlbedo   = b.read(gAlbedo,  RHI_USAGE_SAMPLED_TEXTURE);
            gNormal   = b.read(gNormal,  RHI_USAGE_SAMPLED_TEXTURE);
            gDepth    = b.read(gDepth,   RHI_USAGE_SAMPLED_TEXTURE);
            shadowMap = b.read(shadowMap, RHI_USAGE_SAMPLED_TEXTURE);
            hdrColor  = b.write(hdrColor, RHI_USAGE_COLOR_ATTACHMENT);
          },
          [&](RGResources& res, void* cmd) {
            void* lightingSet = lightingSets[backend->getCurrentFrameIndex()];
            RHIDescriptorWrite writes[4] = {
              { 0, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gAlbedo),   gbufferSampler, nullptr, 0, 0 },
              { 1, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gNormal),   gbufferSampler, nullptr, 0, 0 },
              { 2, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(gDepth),    gbufferSampler, nullptr, 0, 0 },
              { 3, RHI_DESCRIPTOR_COMBINED_IMAGE_SAMPLER, res.get(shadowMap), gbufferSampler, nullptr, 0, 0 },
            };
            backend->updateDescriptorSet(lightingSet, writes, 4);

            backend->bindPipeline(cmd, lightingPipeline);
            backend->bindDescriptorSet(cmd, lightingPipeline, 0, lightingSet);

            LightingPC pc = makeLightingConstants(world);
            pc.lightViewProj = lightViewProj;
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
              case 6:  shadowMap   = b.read(shadowMap,   RHI_USAGE_SAMPLED_TEXTURE); break;
              default: hdrFinal    = b.read(hdrFinal,    RHI_USAGE_SAMPLED_TEXTURE); break;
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
              case 6:  source = res.get(shadowMap);   sampler = gbufferSampler; break;
              default: source = res.get(hdrFinal);    sampler = hdrSampler;     break;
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
      ImGui::End();

      renderDebugUI(renderer);

      rg.reset();

      renderer.endFrame();

      // Deferred past endFrame() so the GPU is no longer reading the buffers these touch.
      if (loadRequested || cubeRequested || !removeRequested.empty()) {
        backend->waitIdle();

        for (ModelHandle handle : removeRequested) {
          registry.remove(backend, handle);
          world.instances.erase(
            std::remove_if(world.instances.begin(), world.instances.end(),
                            [&](const ModelInstance& inst) { return inst.handle == handle; }),
            world.instances.end());
        }
        removeRequested.clear();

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

          const ModelHandle handle = registry.add(backend, "", makeCubeScene());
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

    rg.dumpJSON("graph.json");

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
    freePerFrameSets(backend, lightingSets);
    backend->destroyPipeline(lightingPipeline);
    backend->destroyDescriptorSetLayout(lightingSetLayout);

    backend->destroyPipeline(gbufferPipeline);
    backend->destroyPipeline(shadowPipeline);

    registry.destroyAll(backend);

    shutdownDebugUI();
    }

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
