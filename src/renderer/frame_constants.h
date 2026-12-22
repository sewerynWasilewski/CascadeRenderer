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

// Cascaded shadow maps for the directional light: splitting the camera's own near/far range
// into kNumCascades gives each cascade a tight bounding volume (vs. the whole scene), so near
// cascades get far more shadow-map texels per world unit than a single whole-scene map could.
constexpr u32 kNumCascades = 4;

// splits[0] = nearPlane, splits[kNumCascades] = farPlane; cascade i covers [splits[i], splits[i+1]).
// lambda blends logarithmic (lambda=1, better close up) and uniform (lambda=0, better far away) splits.
std::array<float, kNumCascades + 1> computeCascadeSplits(float nearPlane, float farPlane, float lambda = 0.5f);

// Tight world-space bounding sphere of the camera frustum slice between splitNear/splitFar,
// with its center snapped to the shadow map's texel grid in light space (shadowMapSizePx is the
// cascade's own texture resolution) so the projection doesn't sub-texel-jitter as the camera
// moves/rotates - without this, the shadow edges visibly "swim" every frame.
SceneBounds computeCascadeBounds(const PerspectiveCamera& camera, float splitNear, float splitFar,
                                  const DirectionalLight& light, u32 shadowMapSizePx);

// Plane equations in world space: dot(xyz, p) + w >= 0 means p is on the inside half-space.
struct Frustum {
  glm::vec4 planes[6]; // left, right, bottom, top, near, far
};

Frustum extractFrustum(const glm::mat4& viewProjection);
bool    frustumContainsSphere(const Frustum& frustum, const glm::vec3& center, float radius);
