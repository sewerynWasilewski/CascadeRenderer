#include "renderer/renderer.h"
#include "rhi/vulkan/VkRHIBackend.h"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "renderer/model_loader.h"

#include "app/debug_ui.h"
#include "app/gpu_profiler_ui.h"
#include "app/memory_graph_ui.h"
#include <imgui.h>

namespace {

class TestRenderGraphStrategy final : public IRenderGraphStrategy {
public:
  void build(RenderGraph& rg, const World& world,
             RendererResources& res) override {

    rg.addPass("TestClear", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
      [&](RenderGraph::PassBuilder& b) {
        res.backbuffer = b.write(
          res.backbuffer, RHI_USAGE_COLOR_ATTACHMENT);
      },
      [](RGResources&, void*) {}
    );
  }
};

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

SceneBounds computeWorldBounds(const World& world, const Renderer& renderer) {
  glm::vec3 lo(std::numeric_limits<float>::max());
  glm::vec3 hi(std::numeric_limits<float>::lowest());
  bool any = false;

  for (const ModelInstance& instance : world.instances) {
    const ModelAsset* asset = renderer.model(instance.handle);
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

void frameCamera(World& world, const Renderer& renderer) {
  const SceneBounds bounds = computeWorldBounds(world, renderer);
  const float tanHalfFov = std::tan(glm::radians(world.camera.fovY() * 0.5f));
  const float distance   = bounds.radius / std::max(tanHalfFov, 1e-3f) * 1.5f;

  // OBJ units vary (Sponza is ~3700 wide), so a fixed far plane can clip the whole model.
  world.camera.setPerspective(world.camera.fovY(), bounds.radius * 1e-3f, distance + bounds.radius * 2.0f);
  world.camera.setPosition(bounds.center + glm::vec3(0.0f, 0.0f, distance));
  world.camera.setRotation(-90.0f, 0.0f);
}

void drawScenePanel(World& world, const Renderer& renderer, std::vector<ModelHandle>& removeRequested) {
  ImGui::Text("Models: %u", static_cast<unsigned>(world.instances.size()));
  if (ImGui::Button("Frame scene")) frameCamera(world, renderer);

  ImGui::Separator();
  for (size_t i = 0; i < world.instances.size(); ++i) {
    const ModelInstance& instance = world.instances[i];
    const ModelAsset* asset = renderer.model(instance.handle);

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

void drawLightPanel(Renderer& renderer, std::vector<LightHandle>& removeRequested) {
  ImGui::Text("Lights: %u", renderer.lightCount());

  if (ImGui::Button("Add Point")) {
    renderer.addLight(LightType::Point, glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                      glm::vec3(1.0f, 1.0f, 1.0f), 1.0f, 8.0f);
  }
  ImGui::SameLine();
  if (ImGui::Button("Add Spot")) {
    renderer.addLight(LightType::Spot, glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                      glm::vec3(1.0f, 1.0f, 1.0f), 1.0f, 8.0f, 20.0f, 30.0f);
  }

  ImGui::Separator();
  const std::vector<Light>& lights = renderer.lights();
  for (size_t i = 0; i < lights.size(); ++i) {
    const LightHandle handle = lights[i].handle;
    Light* light = renderer.light(handle);
    if (!light) continue;

    ImGui::PushID(static_cast<int>(handle.id));

    const char* typeName = light->type == LightType::Point ? "Point" : light->type == LightType::Spot ? "Spot" : "Directional";
    ImGui::Text("%s #%u", typeName, handle.id);
    ImGui::SameLine();
    if (ImGui::Button("Remove")) removeRequested.push_back(handle);

    ImGui::DragFloat3("Position", &light->position.x, 0.05f);
    ImGui::ColorEdit3("Color", &light->color.x);
    ImGui::DragFloat("Intensity", &light->intensity, 0.01f, 0.0f, 100.0f);
    ImGui::DragFloat("Range", &light->range, 0.05f, 0.01f, 1000.0f);

    if (light->type == LightType::Spot) {
      // Yaw/pitch, same convention as PerspectiveCamera::forward() - aim it like a flashlight
      // instead of typing a raw direction vector.
      const glm::vec3 dirNorm = glm::normalize(light->direction);
      float yaw   = glm::degrees(std::atan2(dirNorm.z, dirNorm.x));
      float pitch = glm::degrees(std::asin(glm::clamp(dirNorm.y, -1.0f, 1.0f)));

      bool aimChanged = ImGui::DragFloat("Yaw", &yaw, 0.5f);
      aimChanged |= ImGui::DragFloat("Pitch", &pitch, 0.5f, -89.0f, 89.0f);
      if (aimChanged) {
        const float yawRad   = glm::radians(yaw);
        const float pitchRad = glm::radians(pitch);
        const float cosPitch = std::cos(pitchRad);
        light->direction = glm::normalize(glm::vec3(std::cos(yawRad) * cosPitch,
                                                      std::sin(pitchRad),
                                                      std::sin(yawRad) * cosPitch));
      }

      ImGui::DragFloat("Inner cone (deg)", &light->innerConeAngleDeg, 0.5f, 0.0f, 89.0f);
      ImGui::DragFloat("Outer cone (deg)", &light->outerConeAngleDeg, 0.5f, 0.0f, 89.0f);
    }

    ImGui::Separator();
    ImGui::PopID();
  }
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
  bool haveInitialModel = false;
  if (modelPath) {
    const ModelLoadResult r = loadOBJ(modelPath, initialModel);
    if (!r.ok) {
      fprintf(stderr, "[model] load failed: %s\n", r.error.c_str());
      return 1;
    }
    printSceneStats(modelPath, initialModel);
    haveInitialModel = true;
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
    bool resizePending = true;
    int swapWidth = 0, swapHeight = 0;
    auto ensureSwapchain = [&]() {
      if (fbWidth <= 0 || fbHeight <= 0) return false;
      if (!resizePending && fbWidth == swapWidth && fbHeight == swapHeight) return true;
      resizePending = true;
      try {
        renderer.createSwapChain(static_cast<void*>(surface), fbWidth, fbHeight);
      } catch (const SwapchainOutOfDate&) {
        return false;
      }
      swapWidth = fbWidth;
      swapHeight = fbHeight;
      resizePending = false;
      return true;
    };
    while (!ensureSwapchain()) {
      if (glfwWindowShouldClose(window)) return 0;
      glfwWaitEventsTimeout(0.05);
      glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
    }

    World world;
    world.camera.setPerspective(60.0f, 0.1f, 100.0f);
    world.camera.setPosition({0.0f, 0.0f, 3.0f});
    world.camera.setRotation(-90.0f, 0.0f);
    world.camera.setAspect(static_cast<float>(fbWidth) / static_cast<float>(fbHeight));

    std::string currentModelPath = modelPath ? modelPath : "";
    bool framePending = false;
    if (haveInitialModel) {
      const ModelHandle handle = renderer.addModel(std::move(initialModel), currentModelPath);
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), false });
      framePending = true;
    } else {
      const ModelHandle handle = renderer.addDefaultCube();
      world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), true });
    }

    // Hardcoded point light so the light-culling/shadow path has something to work with.
    renderer.addLight(LightType::Point, glm::vec3(1.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                      glm::vec3(1.0f, 0.9f, 0.7f), 3.0f, 8.0f);

    initDebugUI(renderer, window);

    int debugViewMode = 0; // UI-local state, passed into renderFrame() each frame
    const char* kDebugViewModes[] = { "Lit", "Albedo", "Normal", "Depth", "BloomBright", "BloomBlur", "ShadowCascades", "ShadowAtlas" };
    GpuHistory gpuHistory;
    bool requestGraphDump = false;

    char modelPathInput[512] = {};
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
      if (!ensureSwapchain()) {
        glfwWaitEventsTimeout(0.05);
        continue;
      }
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

      static int previousKey = 0;
      int key = 0;

      if (glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS)
        key = 1;

      if (glfwGetKey(window, GLFW_KEY_F2) == GLFW_PRESS)
        key = 2;

      if (glfwGetKey(window, GLFW_KEY_F3) == GLFW_PRESS)
        key = 3;

      if (key != 0 && key != previousKey) {
        switch (key) {
          case 1: {
            renderer.setRenderGraphStrategyByName("default_rg");

            printf("[Strategy] Default\\n");
            break;
          }

          case 2: {
            auto strategy =
              std::make_unique<DefaultRenderGraphStrategy>();

            strategy->afterLighting = [](
                RenderGraph& rg,
                const World&,
                RendererResources&,
                DefaultRenderGraphStrategy::Images& images) {

              rg.addPass("TestInjection",
                RG_PASS_COMPUTE | RG_PASS_NEVER_CULL,
                [&](RenderGraph::PassBuilder& b) {
                  b.read(images.hdrColor, RHI_USAGE_SAMPLED_TEXTURE);
                },
                [](RGResources&, void*) {
                }
              );
            };

            renderer.setRenderGraphStrategy(std::move(strategy));

            printf("[Strategy] Default + TestInjection\\n");
            break;
          }

          case 3: {
            renderer.setRenderGraphStrategy(
              std::make_unique<TestRenderGraphStrategy>());

            printf("[Strategy] Custom TestClear\\n");
            break;
          }
        }

        requestGraphDump = true;
      }

      previousKey = key;

      try {
        renderer.beginFrame();
      } catch (const SwapchainOutOfDate&) {
        resizePending = true;
        continue;
      }
      renderer.renderFrame(world, debugViewMode);

      // Models queued from the UI are uploaded at the start of renderFrame(); frame the scene
      // once their assets are actually resident.
      if (framePending) {
        bool ready = !world.instances.empty();
        for (const ModelInstance& instance : world.instances) {
          if (!renderer.model(instance.handle)) { ready = false; break; }
        }
        if (ready) {
          frameCamera(world, renderer);
          framePending = false;
        }
      }

      if (frameCount == 0 || requestGraphDump) {
        renderer.dumpGraphJSON("graph.json");
        requestGraphDump = false;
      }

      beginDebugUIFrame();
      ImGui::Begin("Cascade Renderer Debug");
      ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
      ImGui::Text("Frame: %llu", frameCount++);
      ImGui::Combo("View", &debugViewMode, kDebugViewModes, IM_ARRAYSIZE(kDebugViewModes));

      ImGui::Separator();
      ImGui::Text("GPU");
      ImGui::Dummy(ImVec2(0.0f, 4.0f));
      pushGpuHistorySample(gpuHistory, renderer.passTimings(), renderer.lastCpuRecordMs());
      renderGpuHistoryGraph(gpuHistory);

      ImGui::Separator();
      ImGui::Text("Memory");
      if (ImGui::Button("Dump graph.json")) requestGraphDump = true;
      renderMemoryGraph(renderer.graph());
      ImGui::End();

      ImGui::Begin("Scene Control Panel");
      ImGui::InputText("OBJ path", modelPathInput, sizeof(modelPathInput));
      if (ImGui::Button("Load model")) loadRequested = true;
      ImGui::SameLine();
      if (ImGui::Button("Default cube")) cubeRequested = true;
      if (!loadError.empty())
        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "%s", loadError.c_str());
      ImGui::Separator();
      drawScenePanel(world, renderer, removeRequested);
      ImGui::Separator();
      drawLightPanel(renderer, lightRemoveRequested);
      ImGui::End();

      renderDebugUI(renderer);

      // Apply UI requests after the frame is recorded. Renderer queues model GPU work and
      // applies it at the start of the next renderFrame().
      for (ModelHandle handle : removeRequested) {
        renderer.removeModel(handle);
        world.instances.erase(
          std::remove_if(world.instances.begin(), world.instances.end(),
                         [&](const ModelInstance& inst) { return inst.handle == handle; }),
          world.instances.end());
      }
      removeRequested.clear();

      for (LightHandle handle : lightRemoveRequested) renderer.removeLight(handle);
      lightRemoveRequested.clear();

      if (cubeRequested) {
        for (const ModelInstance& instance : world.instances) renderer.removeModel(instance.handle);
        world.instances.clear();

        const float aspect = world.camera.aspect();
        const float fov    = world.camera.fovY();
        const float nearP  = world.camera.nearPlane();
        const float farP   = world.camera.farPlane();
        world.camera.setAspect(aspect);
        world.camera.setPerspective(fov, nearP, farP);
        world.camera.setPosition({0.0f, 0.0f, 3.0f});
        world.camera.setRotation(-90.0f, 0.0f);

        const ModelHandle handle = renderer.addDefaultCube();
        world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), true });
        currentModelPath.clear();
        loadError.clear();
        framePending = false;
      } else if (loadRequested) {
        std::string error;
        const ModelHandle handle = renderer.loadModel(modelPathInput, &error);
        if (!handle.valid()) {
          loadError = error;
        } else {
          world.instances.push_back(ModelInstance{ handle, glm::mat4(1.0f), false });
          currentModelPath = modelPathInput;
          loadError.clear();
          framePending = true;
        }
      }
      loadRequested = false;
      cubeRequested = false;

      renderer.endFrame();
    }

    shutdownDebugUI();
  }

  glfwDestroyWindow(window);
  glfwTerminate();

  return 0;
}
