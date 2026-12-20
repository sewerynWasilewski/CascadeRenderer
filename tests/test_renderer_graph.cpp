#include "doctest/doctest.h"
#include "rg/RenderGraph.h"
#include "renderer/renderer.h"
#include "mock_backend.h"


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
