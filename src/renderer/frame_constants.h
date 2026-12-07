#pragma once
#include <vector>

#include <glm/glm.hpp>

#include "push_constants.h"
#include "scene.h"

SceneBounds computeSceneBounds(const Scene& scene);
LightingPC  makeLightingConstants(const World& world);
PresentPC   makePresentConstants(float exposure = 1.0f, i32 debugMode = 0);

// Plane equations in world space: dot(xyz, p) + w >= 0 means p is on the inside half-space.
struct Frustum {
  glm::vec4 planes[6]; // left, right, bottom, top, near, far
};

Frustum extractFrustum(const glm::mat4& viewProjection);
bool    frustumContainsSphere(const Frustum& frustum, const glm::vec3& center, float radius);
