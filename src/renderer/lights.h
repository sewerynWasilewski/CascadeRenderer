#pragma once

#include "core/types.h"
#include <glm/gtc/matrix_transform.hpp>

enum class LightType : u32 { Directional = 0, Point = 1, Spot = 2 };

struct LightHandle {
  u32 id = 0;
  bool valid() const { return id != 0; }
  bool operator==(const LightHandle& o) const { return id == o.id; }
};

struct Light {
  LightHandle handle;
  LightType   type = LightType::Point;
  glm::vec3   position{0.0f};
  glm::vec3   direction{0.0f, -1.0f, 0.0f};
  glm::vec3   color{1.0f, 1.0f, 1.0f};
  float       intensity = 1.0f;
  float       range = 10.0f;              // point/spot
  float       innerConeAngleDeg = 20.0f;  // spot only
  float       outerConeAngleDeg = 30.0f;  // spot only
};