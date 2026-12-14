#pragma once
#include <vector>
#include <array>

#include <glm/glm.hpp>

#include "push_constants.h"
#include "lights.h"
#include "scene.h"

SceneBounds computeSceneBounds(const Scene& scene);
LightingPC  makeLightingConstants(const World& world);
PresentPC   makePresentConstants(float exposure = 1.0f, i32 debugMode = 0);

// Orthographic view-projection fit to bounds, looking along the light's travel direction.
glm::mat4 computeDirectionalLightViewProj(const DirectionalLight& light, const SceneBounds& bounds);
glm::mat4 computeSpotLightViewProj(const Light& light);
std::array<glm::mat4, 6> computePointLightViewProj(const Light& light);

// Plane equations in world space: dot(xyz, p) + w >= 0 means p is on the inside half-space.
struct Frustum {
  glm::vec4 planes[6]; // left, right, bottom, top, near, far
};

Frustum extractFrustum(const glm::mat4& viewProjection);
bool    frustumContainsSphere(const Frustum& frustum, const glm::vec3& center, float radius);
