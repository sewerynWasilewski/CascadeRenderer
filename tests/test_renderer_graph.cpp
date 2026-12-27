#include "doctest/doctest.h"
#include "rg/RenderGraph.h"
#include "renderer/renderer.h"
#include "mock_backend.h"
#include <filesystem>
#include <fstream>
#include <string>


TEST_CASE("Renderer::buildGraph schedules GBuffer -> Lighting -> Present") {
  MockBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  Scene scene;
  Renderer renderer;
  renderer.setBackbuffer(reinterpret_cast<void*>(0xBEEF), 1280, 720);

  renderer.buildGraph(rg, scene);
  rg.compile();

  REQUIRE(rg.sortedPasses().size() == 3);
  CHECK(rg.sortedPasses()[0] == 0); // GBuffer
  CHECK(rg.sortedPasses()[1] == 1); // Lighting
  CHECK(rg.sortedPasses()[2] == 2); // Present
}

TEST_CASE("Renderer::buildGraph emits GBuffer -> Lighting usage transition") {
  MockBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  Scene scene;
  Renderer renderer;
  renderer.setBackbuffer(reinterpret_cast<void*>(0xBEEF), 1280, 720);

  renderer.buildGraph(rg, scene);
  rg.compile();

  u32 colorToSampled = 0;
  u32 depthToSampled = 0;
  for (const auto& b : rg.barriers()) {
    if (b.src_pass == 0 && b.dst_pass == 1) {
      if (b.before_usage == RHI_USAGE_COLOR_ATTACHMENT && b.after_usage == RHI_USAGE_SAMPLED_TEXTURE)
        colorToSampled++;
      if (b.before_usage == RHI_USAGE_DEPTH_ATTACHMENT && b.after_usage == RHI_USAGE_SAMPLED_TEXTURE)
        depthToSampled++;
    }
  }

  CHECK(colorToSampled == 2); // albedo + normal
  CHECK(depthToSampled == 1); // depth
}

TEST_CASE("Renderer::buildGraph keeps the external backbuffer rendered into") {
  MockBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  Scene scene;
  Renderer renderer;
  renderer.setBackbuffer(reinterpret_cast<void*>(0xBEEF), 1280, 720);

  renderer.buildGraph(rg, scene);
  rg.compile();

  bool presentWritesExternal = false;
  for (const auto& e : rg.edges()) {
    if (e.from_pass == 2 && e.to_pass == RG_INVALID_ID)
      presentWritesExternal = true;
  }
  CHECK(presentWritesExternal);
}

TEST_CASE("PassBuilder::setRenderArea records the render area on the pass") {
  MockBackend backend;
  RenderGraph rg;
  rg.setBackend(&backend);

  RGResourceHandle img = rg.createImage("img", RHI_MEMORY_GPU_ONLY,
    RHITextureDesc{64, 64, 1, 1, 1, RHI_FORMAT_RGBA8_UNORM, RHI_USAGE_COLOR_ATTACHMENT});

  rg.addPass("Tile", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
    [&](RenderGraph::PassBuilder& b) {
      img = b.write(img, RHI_USAGE_COLOR_ATTACHMENT);
      b.setRenderArea(RHIRect{8, 16, 24, 32});
    },
    [](RGResources&, void*) {});

  rg.compile();

  REQUIRE(rg.passes().size() == 1);
  const RGPassData& pass = rg.passes()[0];
  REQUIRE(pass.has_render_area);
  CHECK(pass.render_area.x      == 8);
  CHECK(pass.render_area.y      == 16);
  CHECK(pass.render_area.width  == 24);
  CHECK(pass.render_area.height == 32);
}

TEST_CASE("Renderer::init owns and releases its pipeline/sampler/layout resources") {
  struct CountingBackend final : MockBackend {
    int pipelinesCreated = 0, pipelinesDestroyed = 0;
    int samplersCreated = 0, samplersDestroyed = 0;
    int layoutsCreated = 0, layoutsDestroyed = 0;
    int setsCreated = 0, setsDestroyed = 0;

    void* createPipeline(const RHIPipelineDesc&) override {
      ++pipelinesCreated;
      return reinterpret_cast<void*>(0x1000);
    }
    void* createComputePipeline(const RHIComputePipelineDesc&) override {
      ++pipelinesCreated;
      return reinterpret_cast<void*>(0x2000);
    }
    void destroyPipeline(void*) override { ++pipelinesDestroyed; }

    void* createSampler(const RHISamplerDesc&) override {
      ++samplersCreated;
      return reinterpret_cast<void*>(0x3000);
    }
    void destroySampler(void*) override { ++samplersDestroyed; }

    void* createDescriptorSetLayout(const RHIDescriptorBinding*, u32) override {
      ++layoutsCreated;
      return reinterpret_cast<void*>(0x4000);
    }
    void destroyDescriptorSetLayout(void*) override { ++layoutsDestroyed; }

    void* allocateDescriptorSet(void*) override {
      ++setsCreated;
      return reinterpret_cast<void*>(0x5000);
    }
    void freeDescriptorSet(void*) override { ++setsDestroyed; }
  };

  CountingBackend backend;
  {
    Renderer renderer;
    renderer.init(&backend, RendererDesc{});
    CHECK(renderer.backend() == &backend);
  }

  CHECK(backend.pipelinesCreated == 8); // 7 raster + 1 compute
  CHECK(backend.pipelinesDestroyed == 8);
  CHECK(backend.samplersCreated == 4); // 3 direct + 1 dummy sampler from TextureRegistry
  CHECK(backend.samplersDestroyed == 4);
  CHECK(backend.layoutsCreated == 7);
  CHECK(backend.layoutsDestroyed == 7);
  CHECK(backend.setsCreated == 7); // 7 per-frame-set pools, 1 frame in flight in MockBackend
  CHECK(backend.setsDestroyed == 7);
}

TEST_CASE("Renderer owns lights through its public API") {
  MockBackend backend;
  Renderer renderer;
  renderer.init(&backend, RendererDesc{});

  const LightHandle handle = renderer.addLight(LightType::Point, glm::vec3(1.0f, 2.0f, 3.0f),
                                               glm::vec3(0.0f, -1.0f, 0.0f),
                                               glm::vec3(1.0f, 0.5f, 0.25f), 4.0f, 9.0f);
  REQUIRE(handle.valid());
  CHECK(renderer.lightCount() == 1);
  REQUIRE(renderer.light(handle) != nullptr);
  CHECK(renderer.light(handle)->intensity == doctest::Approx(4.0f));
  CHECK(renderer.light(handle)->range == doctest::Approx(9.0f));

  renderer.light(handle)->intensity = 2.0f;
  CHECK(renderer.light(handle)->intensity == doctest::Approx(2.0f));

  renderer.removeLight(handle);
  CHECK(renderer.lightCount() == 0);
  CHECK(renderer.light(handle) == nullptr);
}

namespace {

struct RenderTestBackend final : MockBackend {
  unsigned char scratch[4096]{};

  void* map(RHIMemoryBlock) override { return scratch; }
  void  unmap(RHIMemoryBlock) override {}
  void* getCurrentSwapchainImage() const override { return reinterpret_cast<void*>(0x7777); }
};

} // namespace

TEST_CASE("Renderer::renderFrame builds the deferred pass chain and applies queued models") {
  RenderTestBackend backend;
  Renderer renderer;
  renderer.init(&backend, RendererDesc{});
  renderer.createSwapChain(nullptr, 64, 64);

  World world;
  const ModelHandle cube = renderer.addDefaultCube();
  REQUIRE(cube.valid());
  CHECK(renderer.model(cube) == nullptr); // uploaded at the start of renderFrame
  world.instances.push_back(ModelInstance{ cube, glm::mat4(1.0f), false });

  renderer.beginFrame();
  renderer.renderFrame(world);

  REQUIRE(renderer.model(cube) != nullptr);
  const RenderGraph& rg = renderer.graph();
  REQUIRE(rg.passes().size() == 9);
  CHECK(rg.sortedPasses().size() == 9);
  CHECK(renderer.lastCpuRecordMs() >= 0.0f);

  renderer.endFrame();

  // Switching to Normal makes hdrFinal unread, so Composite is culled.
  renderer.setDebugViewMode(2);
  CHECK(renderer.debugViewMode() == 2);
  renderer.beginFrame();
  renderer.renderFrame(world);

  bool compositeLive = false;
  for (u32 passId : renderer.graph().sortedPasses()) {
    if (std::string(renderer.graph().passes()[passId].name) == "Composite") compositeLive = true;
  }
  CHECK_FALSE(compositeLive);

  renderer.endFrame();
}

TEST_CASE("Renderer::loadModel queues uploads, reports errors, and can cancel pending models") {
  RenderTestBackend backend;
  Renderer renderer;
  renderer.init(&backend, RendererDesc{});
  renderer.createSwapChain(nullptr, 64, 64);

  const std::filesystem::path modelPath =
    std::filesystem::temp_directory_path() / "cascade_renderer_test_model.obj";
  {
    std::ofstream out(modelPath, std::ios::binary | std::ios::trunc);
    out << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
  }

  std::string error = "sentinel";
  const ModelHandle pending = renderer.loadModel(modelPath.string(), &error);
  REQUIRE(pending.valid());
  CHECK(error.empty());
  CHECK(renderer.model(pending) == nullptr); // uploaded at the start of renderFrame

  renderer.removeModel(pending); // cancel before upload
  World world;
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.model(pending) == nullptr);
  renderer.endFrame();

  const ModelHandle loaded = renderer.loadModel(modelPath.string(), &error);
  REQUIRE(loaded.valid());
  world.instances.push_back(ModelInstance{ loaded, glm::mat4(1.0f), false });
  renderer.beginFrame();
  renderer.renderFrame(world);

  const ModelAsset* asset = renderer.model(loaded);
  REQUIRE(asset != nullptr);
  CHECK(asset->sourcePath == modelPath.string());
  CHECK(asset->vertexCount == 3);
  CHECK(asset->indexCount == 3);
  renderer.endFrame();

  world.instances.clear();
  renderer.removeModel(loaded);
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.model(loaded) == nullptr);
  renderer.endFrame();

  error.clear();
  CHECK_FALSE(renderer.loadModel("cascade_missing_model_file.obj", &error).valid());
  CHECK_FALSE(error.empty());

  std::filesystem::remove(modelPath);
}

TEST_CASE("Renderer::dumpGraphJSON writes the compiled pass list") {
  RenderTestBackend backend;
  Renderer renderer;
  renderer.init(&backend, RendererDesc{});
  renderer.createSwapChain(nullptr, 64, 64);

  World world;
  world.instances.push_back(ModelInstance{ renderer.addDefaultCube(), glm::mat4(1.0f), false });

  renderer.beginFrame();
  renderer.renderFrame(world);

  const std::filesystem::path jsonPath =
    std::filesystem::temp_directory_path() / "cascade_renderer_test_graph.json";
  renderer.dumpGraphJSON(jsonPath.string().c_str());

  std::string content;
  {
    std::ifstream in(jsonPath, std::ios::binary);
    REQUIRE(in);
    content.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  CHECK(content.find("\"passes\"") != std::string::npos);
  CHECK(content.find("\"GBuffer\"") != std::string::npos);
  CHECK(content.find("\"LightCull\"") != std::string::npos);

  renderer.endFrame();
  std::filesystem::remove(jsonPath);
}
