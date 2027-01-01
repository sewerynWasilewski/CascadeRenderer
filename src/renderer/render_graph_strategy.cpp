#include "render_graph_strategy.h"
#include "renderer.h"
#include <stdexcept>
#include <utility>

void DefaultRenderGraphStrategy::build(RenderGraph& rg, const World& world, RendererResources& frame) {
  frame.mRenderer.buildDefaultGraph(rg, world, frame, *this);
}

void DefaultRenderGraphStrategy::inject(const Hook& hook, RenderGraph& rg, const World& world,
                                        RendererResources& frame, Images& images) const {
  if (hook) hook(rg, world, frame, images);
}

RenderGraphStrategyManager::RenderGraphStrategyManager()
  : mStrategy(std::make_unique<DefaultRenderGraphStrategy>()) {}

RendererContext RenderGraphStrategyManager::context(Renderer& r) {
  return {r, *r.mBackend, r.mDesc, r.mModels, r.mLights, r.mTextures};
}

void RenderGraphStrategyManager::initialize(Renderer& renderer) {
  try {
    mStrategy->initialize(context(renderer));
    mInitialized = true;
  } catch (...) {
    mStrategy->shutdown();
    throw;
  }
}

void RenderGraphStrategyManager::shutdown() noexcept {
  if (mInitialized) mStrategy->shutdown();
  mInitialized = false;
}

void RenderGraphStrategyManager::set(Renderer& renderer, std::unique_ptr<IRenderGraphStrategy> strategy) {
  if (!renderer.mGraph.empty())
    throw std::logic_error("Cannot replace the strategy while the graph is in use");
  if (!strategy) strategy = std::make_unique<DefaultRenderGraphStrategy>();
  if (mInitialized) {
    try {
      strategy->initialize(context(renderer));
    } catch (...) {
      strategy->shutdown();
      throw;
    }
    renderer.mGraph.destroy();
    renderer.mGraph.setBackend(renderer.mBackend);
    mStrategy->shutdown();
    renderer.mLastCpuRecordMs = 0;
  }
  mStrategy = std::move(strategy);
}

void RenderGraphStrategyManager::build(Renderer& renderer, const World& world, RGResourceHandle backbuffer,
                                       u32 width, u32 height, i32 debugViewMode) {
  RendererResources frame{context(renderer), width, height, backbuffer, debugViewMode};
  mStrategy->build(renderer.mGraph, world, frame);
}

void Renderer::setRenderGraphStrategy(std::unique_ptr<IRenderGraphStrategy> strategy) {
  mStrategies.set(*this, std::move(strategy));
}

void Renderer::setRenderGraphStrategyByName(std::string_view name) {
  if (name != DefaultRenderGraphStrategy::name)
    throw std::invalid_argument("Unknown render graph strategy: " + std::string(name));
  setRenderGraphStrategy(nullptr);
}
