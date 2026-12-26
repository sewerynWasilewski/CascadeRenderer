#pragma once
#include <cstddef>
#include <type_traits>

#include <glm/glm.hpp>

#include "core/types.h"

// One entry per draw, indexed by gl_InstanceIndex (drawIndexed()'s firstInstance).
struct ObjectData {
  glm::mat4 mvp;
  glm::mat4 model;
  u32       textureIndex;       // Material::kNoTexture = no material texture, use diffuseColor as-is
  u32       normalTextureIndex; // Material::kNoTexture = no normal map, shade with the vertex normal
  float     _pad0[2];           // GLSL aligns vec3 to 16 bytes in std430, same as a UBO
  glm::vec3 diffuseColor;
  float     _pad1;              // pads sizeof() to the 16-byte array stride GLSL will assume
};

struct ShadowPC {
  glm::mat4 mvp; // lightViewProj * model
};

struct LightingPC {
  glm::mat4  invViewProj;
  glm::vec4  lightDirToLight;
  glm::vec4  lightColorIntensity;
  glm::vec4  cameraPosition;
  glm::vec4  cameraForward;
  glm::vec4  ambient;
  glm::uvec4 tileGrid; // x = tilesX, y = tileSizePx, z = maxLightsPerTile, w unused
};

struct GPULightData {
  glm::vec4 positionAndRange;   // xyz = position, w = range
  glm::vec4 directionAndType;   // xyz = direction, w = (float)type
  glm::vec4 colorAndIntensity;  // rgb = color, w = intensity
  glm::vec4 coneAngles;         // x = cos(inner), y = cos(outer)
};

// Shadow view-proj + atlas placement for one light, parallel-indexed with the Lights SSBO.
// Only [0] is used for a spot light; all 6 (one per cube face) for a point light.
struct GPUShadowInfo {
  glm::mat4 viewProj[6];
  glm::vec4 atlasRect[6]; // (u, v, uSize, vSize), normalized [0,1]
};

// Cascaded shadow maps for the directional light - see computeCascadeSplits()/computeCascadeBounds().
// Array size (4) must match frame_constants.h's kNumCascades.
struct GPUCascadeData {
  glm::mat4 viewProj[4];
  glm::vec4 atlasRect[4];  // (u, v, uSize, vSize), normalized [0,1]
  glm::vec4 splitDepths;   // view-space Z where each cascade ends (.w = camera far plane)
};

struct LightCullPC {
  glm::mat4  invViewProj;
  glm::vec4  cameraPosition;   // xyz = world-space eye
  glm::uvec4 tileGrid;         // x = tilesX, y = tilesY, z = tileSizePx, w = maxLightsPerTile
  glm::uvec4 screenAndLights;  // x = screenWidth, y = screenHeight, z = lightCount, w unused
};

struct PresentPC {
  float exposure;
  i32   debugMode; // 0 = lit, 1 = albedo, 2 = normal, 3 = depth, 4/5 = bloom bright/blur
};

static_assert(sizeof(glm::mat4) == 64, "glm::mat4 must be 16 tightly packed floats");
static_assert(sizeof(glm::vec4) == 16, "glm::vec4 must be 4 tightly packed floats");
static_assert(sizeof(glm::uvec4) == 16, "glm::uvec4 must be 4 tightly packed u32s");

static_assert(std::is_standard_layout_v<ObjectData>);
static_assert(sizeof(ObjectData) == 160);
static_assert(offsetof(ObjectData, mvp) == 0);
static_assert(offsetof(ObjectData, model) == 64);
static_assert(offsetof(ObjectData, textureIndex) == 128);
static_assert(offsetof(ObjectData, normalTextureIndex) == 132);
static_assert(offsetof(ObjectData, diffuseColor) == 144);

static_assert(std::is_standard_layout_v<ShadowPC>);
static_assert(sizeof(ShadowPC) == 64);
static_assert(offsetof(ShadowPC, mvp) == 0);

static_assert(std::is_standard_layout_v<LightingPC>);
static_assert(sizeof(LightingPC) == 160);
static_assert(offsetof(LightingPC, invViewProj) == 0);
static_assert(offsetof(LightingPC, lightDirToLight) == 64);
static_assert(offsetof(LightingPC, lightColorIntensity) == 80);
static_assert(offsetof(LightingPC, cameraPosition) == 96);
static_assert(offsetof(LightingPC, cameraForward) == 112);
static_assert(offsetof(LightingPC, ambient) == 128);
static_assert(offsetof(LightingPC, tileGrid) == 144);
static_assert(sizeof(GPULightData) == 64);
static_assert(sizeof(GPUShadowInfo) == 480);
static_assert(sizeof(GPUCascadeData) == 336);

static_assert(std::is_standard_layout_v<LightCullPC>);
static_assert(sizeof(LightCullPC) == 112);
static_assert(offsetof(LightCullPC, invViewProj)     == 0);
static_assert(offsetof(LightCullPC, cameraPosition)  == 64);
static_assert(offsetof(LightCullPC, tileGrid)        == 80);
static_assert(offsetof(LightCullPC, screenAndLights) == 96);

static_assert(std::is_standard_layout_v<PresentPC>);
static_assert(sizeof(PresentPC) == 8);
static_assert(offsetof(PresentPC, exposure) == 0);
static_assert(offsetof(PresentPC, debugMode) == 4);
