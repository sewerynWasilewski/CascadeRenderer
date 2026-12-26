#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "camera.h"
#include "rhi/types.h"

struct DirectionalLight {
  glm::vec3 direction{0.0f, -1.0f, 0.0f}; // direction the light travels
  glm::vec3 color{1.0f, 1.0f, 1.0f};
  float     intensity = 1.0f;

  glm::vec3 directionToLight() const { return -glm::normalize(direction); }
};

struct Vertex {
  glm::vec3 position;
  glm::vec3 normal;
  glm::vec2 uv;
};

static_assert(sizeof(Vertex) == 32, "Vertex layout must stay 32 bytes");

struct Mesh {
  std::string name;
  std::string sourcePath; // file the loader will read
  glm::mat4   transform{1.0f};

  u32 firstIndex = 0;
  u32 indexCount = 0;

  std::string diffuseTexturePath; // from map_Kd, relative to sourcePath's directory; empty = no material
  glm::vec3   diffuseColor{1.0f}; // from Kd; always set, independent of diffuseTexturePath

  // kNoTexture, not 0 - a valid texture can legitimately be index 0.
  static constexpr u32 kNoTexture = 0xFFFFFFFFu;
  u32 textureIndex = kNoTexture;

  bool valid() const { return indexCount > 0; }
};

// Flat CPU geometry for one loaded unit - what the OBJ loader fills in. Deliberately has no
// camera/light/world-placement: those live on World, since a World holds many of these.
struct Scene {
  std::vector<Vertex>        vertices;
  std::vector<u32>           indices;
  std::vector<Mesh>          meshes;
};

struct SceneBounds {
  glm::vec3 center{0.0f};
  float     radius = 1.0f;
};

struct ModelHandle {
  u32 id = 0; // 0 is reserved as invalid; real handles start at 1

  bool valid() const { return id != 0; }
  bool operator==(const ModelHandle& o) const { return id == o.id; }
};

// GPU-resident asset, owned by ModelRegistry: uploaded once when loaded, never re-uploaded
// per frame. Submeshes (what used to be top-level Scene::meshes) index into this asset's own
// vertexBuffer/indexBuffer, not a shared one. Carries no placement - that's ModelInstance's job,
// so the same asset could be drawn from multiple places without re-uploading geometry.
struct ModelAsset {
  ModelHandle handle;
  std::string sourcePath; // empty for the built-in default cube
  SceneBounds bounds;     // local space, computed once at load time

  u32 vertexCount = 0;
  u32 indexCount  = 0;

  void* vertexBuffer = nullptr;
  void* indexBuffer  = nullptr;
  RHIMemoryBlock vertexMemBlock = {}; 
  RHIMemoryBlock indexMemBlock = {}; 
  std::vector<Mesh> submeshes;
};

// One placed instance of a ModelAsset: just a handle + a transform, no GPU resources of its
// own - cheap to add/remove/rebuild, unlike the asset it points to.
struct ModelInstance {
  ModelHandle handle;
  glm::mat4   transform{1.0f};
  bool        animated = false; // true only for the spinning default cube
};

// The app-level world: one camera/light/ambient shared by every placed instance.
struct World {
  PerspectiveCamera           camera;
  DirectionalLight            sun;
  glm::vec3                   ambient{0.03f, 0.03f, 0.04f};
  std::vector<ModelInstance>  instances;
};
