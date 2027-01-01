#pragma once
#include <functional>
#include <memory>
#include <string_view>

#include "rg/RenderGraph.h"
#include "scene.h"
#include "texture_registry.h"
#include "model_registry.h"
#include "light_registry.h"

struct RendererDesc;
class Renderer;

struct RendererContext {
  IRHIBackend& backend;
  const RendererDesc& desc;
  const ModelRegistry& models;
  const LightRegistry& lights;

  void writeMaterialTextures(void* set) const { mTextures.writeDescriptors(&backend, set); }

private:
  friend class RenderGraphStrategyManager;
  friend class DefaultRenderGraphStrategy;
  RendererContext(Renderer& owner, IRHIBackend& device, const RendererDesc& settings,
                  const ModelRegistry& assets, const LightRegistry& lighting, TextureRegistry& textures)
    : backend(device), desc(settings), models(assets), lights(lighting), mRenderer(owner), mTextures(textures) {}

  Renderer& mRenderer;
  TextureRegistry& mTextures;
};

struct RendererResources : RendererContext {
  u32 width, height;
  RGResourceHandle backbuffer;
  i32 debugViewMode;
};

class IRenderGraphStrategy {
public:
  virtual ~IRenderGraphStrategy() = default;
  virtual void initialize(const RendererContext&) {}
  virtual void build(RenderGraph& rg, const World& world, RendererResources& res) = 0;
  virtual void shutdown() noexcept {}
};

class DefaultRenderGraphStrategy final : public IRenderGraphStrategy {
public:
  static constexpr std::string_view name = "default_rg";

  // Replace an image handle to route subsequent passes through an injected pass.
  struct Images {
    RGResourceHandle &gAlbedo, &gNormal, &gDepth, &shadowAtlasTex, &shadowCascadeTex;
    RGResourceHandle &hdrColor, &bloomBright, &bloomBlur, &hdrFinal;
  };
  using Hook = std::function<void(RenderGraph&, const World&, RendererResources&, Images&)>;
  Hook afterGBuffer;
  Hook afterLighting;
  Hook beforePresent;

  void build(RenderGraph& rg, const World& world, RendererResources& res) override;

private:
  friend class Renderer;
  void inject(const Hook&, RenderGraph&, const World&, RendererResources&, Images&) const;
};

class RenderGraphStrategyManager {
public:
  RenderGraphStrategyManager();
  void initialize(Renderer& renderer);
  void shutdown() noexcept;
  void set(Renderer& renderer, std::unique_ptr<IRenderGraphStrategy> strategy);
  void build(Renderer& renderer, const World& world, RGResourceHandle backbuffer,
             u32 width, u32 height, i32 debugViewMode);

private:
  static RendererContext context(Renderer& renderer);
  std::unique_ptr<IRenderGraphStrategy> mStrategy;
  bool mInitialized = false;
};
