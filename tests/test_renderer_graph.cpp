#include "doctest/doctest.h"
#include "rg/RenderGraph.h"
#include "renderer/renderer.h"
#include "mock_backend.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>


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

TEST_CASE("Default strategy releases its GPU resources on replacement and shutdown") {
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
    struct Empty final : IRenderGraphStrategy {
      void build(RenderGraph&, const World&, RendererResources&) override {}
    };
    renderer.setRenderGraphStrategy(std::make_unique<Empty>());
    CHECK(backend.pipelinesCreated == 8);
    CHECK(backend.pipelinesDestroyed == 8);
    CHECK(backend.layoutsDestroyed == 7);
    CHECK(backend.setsDestroyed == 7);
    CHECK(backend.samplersDestroyed == 3); // Registry dummy survives the switch.
    renderer.setRenderGraphStrategyByName("default_rg");
  }

  CHECK(backend.pipelinesCreated == 16); // two default strategies
  CHECK(backend.pipelinesDestroyed == 16);
  CHECK(backend.samplersCreated == 7); // 6 direct + 1 dummy sampler from TextureRegistry
  CHECK(backend.samplersDestroyed == 7);
  CHECK(backend.layoutsCreated == 14);
  CHECK(backend.layoutsDestroyed == 14);
  CHECK(backend.setsCreated == 14); // 14 per-frame-set pools, 1 frame in flight in MockBackend
  CHECK(backend.setsDestroyed == 14);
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

struct RenderTestBackend : MockBackend {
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
  renderer.beginFrame();
  renderer.renderFrame(world, 2);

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

TEST_CASE("Renderer runtime setters update settings and survive a frame") {
  RenderTestBackend backend;
  Renderer renderer;
  renderer.init(&backend, RendererDesc{});
  renderer.createSwapChain(nullptr, 64, 64);

  renderer.setExposure(2.0f);
  CHECK(renderer.exposure() == doctest::Approx(2.0f));
  renderer.setCascadeSplitLambda(0.75f);
  CHECK(renderer.cascadeSplitLambda() == doctest::Approx(0.75f));
  renderer.setShadowAtlas(4, 256);
  CHECK(renderer.shadowAtlasGridSize() == 4);
  CHECK(renderer.shadowAtlasTileSize() == 256);
  renderer.setCascadeAtlasTileSize(1024);
  CHECK(renderer.cascadeAtlasTileSize() == 1024);

  CHECK_THROWS_AS(renderer.setShadowAtlas(0, 256), std::invalid_argument);
  CHECK_THROWS_AS(renderer.setShadowAtlas(4, 0), std::invalid_argument);
  CHECK_THROWS_AS(renderer.setCascadeAtlasTileSize(0), std::invalid_argument);

  World world;
  world.instances.push_back(ModelInstance{ renderer.addDefaultCube(), glm::mat4(1.0f), false });
  renderer.beginFrame();
  renderer.renderFrame(world);
  renderer.endFrame();
}

TEST_CASE("A custom strategy replaces the deferred graph and can switch back between frames") {
  struct Custom final : IRenderGraphStrategy {
    int builds = 0, executions = 0;
    void build(RenderGraph& rg, const World& world, RendererResources& frame) override {
      ++builds;
      CHECK(frame.width == 80);
      CHECK(frame.height == 48);
      REQUIRE(world.instances.size() == 1);
      CHECK(frame.models.find(world.instances.front().handle) != nullptr);
      CHECK(frame.lights.count() == 1);
      CHECK(frame.backbuffer.valid());
      rg.addPass("Custom", RG_PASS_RASTER | RG_PASS_NEVER_CULL,
        [&](RenderGraph::PassBuilder& b) {
          frame.backbuffer = b.write(frame.backbuffer, RHI_USAGE_COLOR_ATTACHMENT);
        },
        [this](RGResources&, void*) { ++executions; });
    }
  };

  struct CountingBackend final : RenderTestBackend {
    int pipelines = 0;
    void* createPipeline(const RHIPipelineDesc& desc) override {
      ++pipelines;
      return MockBackend::createPipeline(desc);
    }
  };
  CountingBackend backend;
  Renderer renderer;
  auto custom = std::make_unique<Custom>();
  auto* observed = custom.get();
  renderer.setRenderGraphStrategy(std::move(custom));
  renderer.init(&backend);
  CHECK(backend.pipelines == 0);
  renderer.createSwapChain(nullptr, 80, 48);
  World world;
  world.instances.push_back({renderer.addDefaultCube(), glm::mat4(1.0f), false});
  renderer.addLight(LightType::Point, {}, {}, glm::vec3(1.0f));

  CHECK_THROWS_AS(renderer.setRenderGraphStrategyByName("unknown"), std::invalid_argument);
  for (int i = 1; i <= 2; ++i) {
    renderer.beginFrame();
    renderer.renderFrame(world);
    CHECK_THROWS_AS(renderer.setRenderGraphStrategy(nullptr), std::logic_error);
    REQUIRE(renderer.graph().passes().size() == 1);
    CHECK(std::string(renderer.graph().passes()[0].name) == "Custom");
    CHECK(observed->builds == i);
    CHECK(observed->executions == i);
    renderer.endFrame();
  }

  renderer.setRenderGraphStrategyByName("default_rg");
  CHECK(backend.pipelines == 7);
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.graph().sortedPasses().size() == 9);
  renderer.endFrame();

  renderer.setRenderGraphStrategy(std::make_unique<Custom>());
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.graph().sortedPasses().size() == 1);
  renderer.endFrame();
  renderer.setRenderGraphStrategy(nullptr);
  CHECK(backend.pipelines == 14);
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.graph().sortedPasses().size() == 9);
  renderer.endFrame();
}

TEST_CASE("Default hooks can route HDR through a pass that follows ordinary graph culling") {
  RenderTestBackend backend;
  Renderer renderer;
  renderer.init(&backend);
  renderer.createSwapChain(nullptr, 64, 64);
  int executions = 0;
  auto strategy = std::make_unique<DefaultRenderGraphStrategy>();
  strategy->beforePresent = [&](RenderGraph& rg, const World&, RendererResources& frame,
                                DefaultRenderGraphStrategy::Images& images) {
    const auto input = images.hdrFinal;
    auto output = rg.createImage("filtered", RHI_MEMORY_GPU_ONLY,
      RHITextureDesc{frame.width, frame.height, 1, 1, 1, RHI_FORMAT_RGBA16_FLOAT,
                     RHI_USAGE_COLOR_ATTACHMENT | RHI_USAGE_SAMPLED_TEXTURE});
    rg.addPass("Filter", RG_PASS_RASTER,
      [&](RenderGraph::PassBuilder& b) {
        b.read(input, RHI_USAGE_SAMPLED_TEXTURE);
        images.hdrFinal = b.write(output, RHI_USAGE_COLOR_ATTACHMENT);
      },
      [input, &executions](RGResources& res, void*) {
        CHECK(res.get(input) != nullptr);
        ++executions;
      });
  };
  renderer.setRenderGraphStrategy(std::move(strategy));
  World world;
  renderer.beginFrame();
  renderer.renderFrame(world);
  CHECK(renderer.graph().sortedPasses().size() == 10);
  CHECK(executions == 1);
  renderer.endFrame();

  renderer.beginFrame();
  renderer.renderFrame(world, 2);
  CHECK(executions == 1);
  renderer.endFrame();
}

TEST_CASE("A failed replacement releases partial resources and leaves the active strategy usable") {
  struct Failing final : IRenderGraphStrategy {
    explicit Failing(bool& cleaned) : released(cleaned) {}
    bool& released;
    void initialize(const RendererContext&) override { throw std::runtime_error("init failed"); }
    void build(RenderGraph&, const World&, RendererResources&) override { FAIL("unexpected build"); }
    void shutdown() noexcept override { released = true; }
  };

  RenderTestBackend backend;
  bool released = false;
  Renderer renderer;
  renderer.init(&backend);
  renderer.createSwapChain(nullptr, 64, 64);
  CHECK_THROWS_AS(renderer.setRenderGraphStrategy(std::make_unique<Failing>(released)), std::runtime_error);
  CHECK(released);
  renderer.beginFrame();
  renderer.renderFrame(World{});
  CHECK(renderer.graph().sortedPasses().size() == 9);
  renderer.endFrame();
}

TEST_CASE("Default injection points see the original pass sequence for every debug view") {
  RenderTestBackend backend;
  Renderer renderer;
  std::vector<std::string> stages;
  auto strategy = std::make_unique<DefaultRenderGraphStrategy>();
  auto observe = [&](RenderGraph& graph, const World&, RendererResources&,
                     DefaultRenderGraphStrategy::Images&) {
    REQUIRE_FALSE(graph.passes().empty());
    stages.emplace_back(graph.passes().back().name);
  };
  strategy->afterGBuffer = observe;
  strategy->afterLighting = observe;
  strategy->beforePresent = observe;
  renderer.setRenderGraphStrategy(std::move(strategy));
  renderer.init(&backend);
  renderer.createSwapChain(nullptr, 64, 64);
  World world;
  world.instances.push_back({renderer.addDefaultCube(), glm::mat4(1.0f), false});
  renderer.addLight(LightType::Point, {}, {0, -1, 0}, glm::vec3(1));
  const std::vector<std::string> expected{"GBuffer", "Lighting", "Composite"};
  for (int view = 0; view < 8; ++view) {
    stages.clear();
    renderer.beginFrame();
    renderer.renderFrame(world, view);
    CHECK(stages == expected);
    REQUIRE(renderer.graph().passes().size() == 9);
    CHECK(std::string(renderer.graph().passes().back().name) == "Present");
    renderer.endFrame();
  }
}

TEST_CASE("Default strategy cleans up a partially allocated descriptor set array") {
  struct FailingBackend final : MockBackend {
    int attempts = 0, freed = 0;
    u32 getMaxFramesInFlight() const override { return 2; }
    void* allocateDescriptorSet(void* layout) override {
      if (++attempts == 2) throw std::runtime_error("Descriptor pool exhausted");
      return MockBackend::allocateDescriptorSet(layout);
    }
    void freeDescriptorSet(void*) override { ++freed; }
  } backend;
  Renderer renderer;
  CHECK_THROWS_AS(renderer.init(&backend), std::runtime_error);
  CHECK(backend.attempts == 2);
  CHECK(backend.freed == 1);
}
