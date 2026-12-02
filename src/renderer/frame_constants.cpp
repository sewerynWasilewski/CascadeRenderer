#include "frame_constants.h"

std::vector<MeshDraw> buildMeshDraws(const Scene& scene) {
  const glm::mat4 viewProjection = scene.camera.viewProjection();

  std::vector<MeshDraw> draws;
  draws.reserve(scene.meshes.size());
  for (const Mesh& mesh : scene.meshes) {
    draws.push_back({ viewProjection * mesh.transform, mesh.transform,
                      mesh.firstIndex, mesh.indexCount });
  }
  return draws;
}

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

LightingPC makeLightingConstants(const Scene& scene) {
  LightingPC pc{};
  pc.invViewProj         = glm::inverse(scene.camera.viewProjection());
  pc.lightDirToLight     = glm::vec4(scene.sun.directionToLight(), 0.0f);
  pc.lightColorIntensity = glm::vec4(scene.sun.color, scene.sun.intensity);
  pc.cameraPosition      = glm::vec4(scene.camera.position(), 1.0f);
  pc.ambient             = glm::vec4(scene.ambient, 0.0f);
  return pc;
}

PresentPC makePresentConstants(float exposure, i32 debugMode) {
  return PresentPC{ exposure, debugMode };
}
