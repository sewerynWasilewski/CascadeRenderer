#pragma once
#include <cstddef>
#include <type_traits>

#include <glm/glm.hpp>

#include "core/types.h"

struct GbufferPC {
  glm::mat4 mvp;
  glm::mat4 model;
};

struct ShadowPC {
  glm::mat4 mvp; // lightViewProj * model
};

struct LightingPC {
  glm::mat4 invViewProj;
  glm::mat4 lightViewProj;
  glm::vec4 lightDirToLight;
  glm::vec4 lightColorIntensity;
  glm::vec4 cameraPosition;
  glm::vec4 ambient;
};

struct GPULightData {
  glm::vec4 positionAndRange;   // xyz = position, w = range
  glm::vec4 directionAndType;   // xyz = direction, w = (float)type
  glm::vec4 colorAndIntensity;  // rgb = color, w = intensity
  glm::vec4 coneAngles;         // x = cos(inner), y = cos(outer)
};

struct PresentPC {
  float exposure;
  i32   debugMode; // 0 = lit, 1 = albedo, 2 = normal, 3 = depth, 4/5 = bloom bright/blur
};

static_assert(sizeof(glm::mat4) == 64, "glm::mat4 must be 16 tightly packed floats");
static_assert(sizeof(glm::vec4) == 16, "glm::vec4 must be 4 tightly packed floats");

static_assert(std::is_standard_layout_v<GbufferPC>);
static_assert(sizeof(GbufferPC) == 128);
static_assert(offsetof(GbufferPC, mvp) == 0);
static_assert(offsetof(GbufferPC, model) == 64);

static_assert(std::is_standard_layout_v<ShadowPC>);
static_assert(sizeof(ShadowPC) == 64);
static_assert(offsetof(ShadowPC, mvp) == 0);

static_assert(std::is_standard_layout_v<LightingPC>);
static_assert(sizeof(LightingPC) == 192);
static_assert(offsetof(LightingPC, invViewProj) == 0);
static_assert(offsetof(LightingPC, lightViewProj) == 64);
static_assert(offsetof(LightingPC, lightDirToLight) == 128);
static_assert(offsetof(LightingPC, lightColorIntensity) == 144);
static_assert(offsetof(LightingPC, cameraPosition) == 160);
static_assert(offsetof(LightingPC, ambient) == 176);
static_assert(sizeof(GPULightData) == 64);

static_assert(std::is_standard_layout_v<PresentPC>);
static_assert(sizeof(PresentPC) == 8);
static_assert(offsetof(PresentPC, exposure) == 0);
static_assert(offsetof(PresentPC, debugMode) == 4);
