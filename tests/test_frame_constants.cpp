#include "doctest/doctest.h"
#include "renderer/frame_constants.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

namespace {

bool near(float a, float b, float eps = 1e-5f) {
  return std::fabs(a - b) <= eps;
}

void checkMat4(const glm::mat4& a, const glm::mat4& b, float eps = 1e-5f) {
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r)
      CHECK(near(a[c][r], b[c][r], eps));
}

} // namespace

TEST_CASE("makeLightingConstants packs camera, light and ambient") {
  World world;
  world.camera.setPosition(glm::vec3(3.0f, 4.0f, 5.0f));
  world.sun.direction = glm::vec3(0.0f, -1.0f, 0.0f);
  world.sun.color     = glm::vec3(0.2f, 0.3f, 0.4f);
  world.sun.intensity = 2.5f;
  world.ambient       = glm::vec3(0.05f, 0.06f, 0.07f);

  const LightingPC pc = makeLightingConstants(world);

  CHECK(near(pc.lightDirToLight.x, 0.0f));
  CHECK(near(pc.lightDirToLight.y, 1.0f)); // directionToLight = -normalize(direction)
  CHECK(near(pc.lightDirToLight.z, 0.0f));
  CHECK(near(pc.lightColorIntensity.x, 0.2f));
  CHECK(near(pc.lightColorIntensity.w, 2.5f));
  CHECK(near(pc.cameraPosition.x, 3.0f));
  CHECK(near(pc.cameraPosition.w, 1.0f));
  CHECK(near(pc.ambient.z, 0.07f));
  CHECK(near(pc.ambient.w, 0.0f));

  checkMat4(pc.invViewProj * world.camera.viewProjection(), glm::mat4(1.0f), 1e-4f);
}

TEST_CASE("computeSceneBounds returns unit bounds for an empty scene") {
  Scene scene;
  const SceneBounds bounds = computeSceneBounds(scene);
  CHECK(bounds.center.x == 0.0f);
  CHECK(bounds.center.y == 0.0f);
  CHECK(bounds.center.z == 0.0f);
  CHECK(near(bounds.radius, 1.0f));
}

TEST_CASE("computeSceneBounds centers the AABB and returns half its diagonal") {
  Scene scene;
  scene.vertices.push_back(Vertex{ glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f) });
  scene.vertices.push_back(Vertex{ glm::vec3(2.0f, 4.0f, 6.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f) });

  const SceneBounds bounds = computeSceneBounds(scene);
  CHECK(near(bounds.center.x, 1.0f));
  CHECK(near(bounds.center.y, 2.0f));
  CHECK(near(bounds.center.z, 3.0f));
  CHECK(near(bounds.radius, glm::length(glm::vec3(2.0f, 4.0f, 6.0f)) * 0.5f));
}

TEST_CASE("computeDirectionalLightViewProj centers the bounds in NDC") {
  DirectionalLight light;
  light.direction = glm::vec3(0.0f, -1.0f, 0.0f);

  SceneBounds bounds;
  bounds.center = glm::vec3(1.0f, 2.0f, 3.0f);
  bounds.radius = 5.0f;

  const glm::mat4 viewProj = computeDirectionalLightViewProj(light, bounds);
  const glm::vec4 clip = viewProj * glm::vec4(bounds.center, 1.0f);
  const glm::vec3 ndc = glm::vec3(clip) / clip.w;

  CHECK(near(ndc.x, 0.0f, 1e-4f));
  CHECK(near(ndc.y, 0.0f, 1e-4f));
  CHECK(ndc.z > 0.0f);
  CHECK(ndc.z < 1.0f);
}

TEST_CASE("makePresentConstants forwards exposure and debug mode") {
  CHECK(near(makePresentConstants(0.75f).exposure, 0.75f));
  CHECK(near(makePresentConstants().exposure, 1.0f));
  CHECK(makePresentConstants(1.0f, 3).debugMode == 3);
  CHECK(makePresentConstants().debugMode == 0);
}
