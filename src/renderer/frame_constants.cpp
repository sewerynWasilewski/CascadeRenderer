#include "frame_constants.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace {
glm::mat4 computePerspectiveShadowViewProj(const glm::vec3& eye, const glm::vec3& forward,
                                            float fovYRadians, float nearPlane, float farPlane) {
  const glm::vec3 up   = std::abs(forward.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
  const glm::mat4 view = glm::lookAt(eye, eye + forward, up);

  glm::mat4 proj = glm::perspective(fovYRadians, 1.0f, nearPlane, farPlane);
  proj[1][1] *= -1.0f;
  return proj * view;
}
} // namespace

SceneBounds computeSceneBounds(const Scene& scene) {
  if (scene.vertices.empty()) return SceneBounds{};

  glm::vec3 lo = scene.vertices.front().position;
  glm::vec3 hi = lo;
  for (const Vertex& vertex : scene.vertices) {
    lo = glm::min(lo, vertex.position);
    hi = glm::max(hi, vertex.position);
  }

  SceneBounds bounds;
  bounds.center = (lo + hi) * 0.5f;
  bounds.radius = glm::length(hi - lo) * 0.5f;
  if (bounds.radius < 1e-4f) bounds.radius = 1e-4f;
  return bounds;
}

LightingPC makeLightingConstants(const World& world) {
  LightingPC pc{};
  pc.invViewProj         = glm::inverse(world.camera.viewProjection());
  pc.lightDirToLight     = glm::vec4(world.sun.directionToLight(), 0.0f);
  pc.lightColorIntensity = glm::vec4(world.sun.color, world.sun.intensity);
  pc.cameraPosition      = glm::vec4(world.camera.position(), 1.0f);
  pc.cameraForward       = glm::vec4(world.camera.forward(), 0.0f);
  pc.ambient             = glm::vec4(world.ambient, 0.0f);
  return pc;
}

PresentPC makePresentConstants(float exposure, i32 debugMode) {
  return PresentPC{ exposure, debugMode };
}

Frustum extractFrustum(const glm::mat4& viewProjection) {
  const glm::vec4 row0 = glm::row(viewProjection, 0);
  const glm::vec4 row1 = glm::row(viewProjection, 1);
  const glm::vec4 row2 = glm::row(viewProjection, 2);
  const glm::vec4 row3 = glm::row(viewProjection, 3);

  Frustum frustum;
  frustum.planes[0] = row3 + row0; // left
  frustum.planes[1] = row3 - row0; // right
  frustum.planes[2] = row3 + row1; // bottom
  frustum.planes[3] = row3 - row1; // top
  frustum.planes[4] = row2;        // near - GLM_FORCE_DEPTH_ZERO_TO_ONE means clip-space z is already in [0,1]
  frustum.planes[5] = row3 - row2; // far

  for (glm::vec4& plane : frustum.planes) {
    plane /= glm::length(glm::vec3(plane));
  }
  return frustum;
}

bool frustumContainsSphere(const Frustum& frustum, const glm::vec3& center, float radius) {
  for (const glm::vec4& plane : frustum.planes) {
    if (glm::dot(glm::vec3(plane), center) + plane.w < -radius) return false;
  }
  return true;
}

glm::mat4 computeDirectionalLightViewProj(const DirectionalLight& light, const SceneBounds& bounds) {
  const glm::vec3 lightDir = glm::normalize(light.direction);
  const glm::vec3 up       = std::abs(lightDir.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
  const glm::vec3 eye      = bounds.center - lightDir * bounds.radius * 2.0f;
  const glm::mat4 view     = glm::lookAt(eye, bounds.center, up);

  const float r = std::max(bounds.radius, 1e-3f);
  glm::mat4 proj = glm::ortho(-r, r, -r, r, 0.01f, r * 4.0f);
  proj[1][1] *= -1.0f;

  return proj * view;
}

glm::mat4 computeSpotLightViewProj(const Light& light) {
  const glm::vec3 lightDir = glm::normalize(light.direction);
  const float     fovY     = glm::radians(light.outerConeAngleDeg * 2.0f);
  const float     farPlane = std::max(light.range, 1e-3f);
  return computePerspectiveShadowViewProj(light.position, lightDir, fovY, farPlane * 0.01f, farPlane);
}

std::array<glm::mat4, 6> computePointLightViewProj(const Light& light) {
  static constexpr glm::vec3 kFaceDirections[6] = {
    { 1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f},
    { 0.0f,  1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f},
    { 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f, -1.0f},
  };

  const float fovY     = glm::radians(90.0f);
  const float farPlane = std::max(light.range, 1e-3f);

  std::array<glm::mat4, 6> result;
  for (int face = 0; face < 6; ++face)
    result[face] = computePerspectiveShadowViewProj(light.position, kFaceDirections[face], fovY, farPlane * 0.01f, farPlane);
  return result;
}

std::array<float, kNumCascades + 1> computeCascadeSplits(float nearPlane, float farPlane, float lambda) {
  std::array<float, kNumCascades + 1> splits;
  splits[0] = nearPlane;
  for (u32 i = 1; i <= kNumCascades; ++i) {
    const float p             = static_cast<float>(i) / static_cast<float>(kNumCascades);
    const float logSplit      = nearPlane * std::pow(farPlane / nearPlane, p);
    const float uniformSplit  = nearPlane + (farPlane - nearPlane) * p;
    splits[i] = lambda * logSplit + (1.0f - lambda) * uniformSplit;
  }
  return splits;
}

SceneBounds computeCascadeBounds(const PerspectiveCamera& camera, float splitNear, float splitFar,
                                  const DirectionalLight& light, u32 shadowMapSizePx) {
  glm::mat4 proj = glm::perspective(glm::radians(camera.fovY()), camera.aspect(), splitNear, splitFar);
  proj[1][1] *= -1.0f;
  const glm::mat4 invViewProj = glm::inverse(proj * camera.view());

  glm::vec3 corners[8];
  int idx = 0;
  for (int x = -1; x <= 1; x += 2) {
    for (int y = -1; y <= 1; y += 2) {
      for (int z = 0; z <= 1; ++z) { // GLM_FORCE_DEPTH_ZERO_TO_ONE: near=0, far=1
        const glm::vec4 corner = invViewProj * glm::vec4(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), 1.0f);
        corners[idx++] = glm::vec3(corner) / corner.w;
      }
    }
  }

  glm::vec3 center(0.0f);
  for (const glm::vec3& c : corners) center += c;
  center /= 8.0f;

  float radius = 0.0f;
  for (const glm::vec3& c : corners) radius = std::max(radius, glm::length(c - center));
  radius = std::max(radius, 1e-3f);

  // Snap the center to the shadow map's own texel grid in light space - otherwise the center
  // drifts by sub-texel amounts every frame as the camera moves/rotates, which shows up as the
  // whole cascade's shadow visibly swimming/jittering even though the radius itself is stable.
  const glm::vec3 lightDir  = glm::normalize(light.direction);
  const glm::vec3 lightUp   = std::abs(lightDir.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
  const glm::mat4 lightView = glm::lookAt(glm::vec3(0.0f), lightDir, lightUp);

  glm::vec3 lightSpaceCenter = glm::vec3(lightView * glm::vec4(center, 1.0f));
  const float texelSize      = (2.0f * radius) / static_cast<float>(shadowMapSizePx);
  lightSpaceCenter.x = std::floor(lightSpaceCenter.x / texelSize) * texelSize;
  lightSpaceCenter.y = std::floor(lightSpaceCenter.y / texelSize) * texelSize;
  center = glm::vec3(glm::inverse(lightView) * glm::vec4(lightSpaceCenter, 1.0f));

  return SceneBounds{ center, radius };
}