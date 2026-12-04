#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec2 inUv;

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;

void main() {
  // UVs are a debug albedo. Models that ship without usable UVs (all zero, like
  // many OBJ exports) would otherwise render black - fall back to neutral grey.
  vec3 albedo = length(inUv) > 1e-4 ? vec3(inUv, 0.0) : vec3(0.8);
  outAlbedo = vec4(albedo, 1.0);

  vec3 normal = length(inNormal) > 1e-4 ? normalize(inNormal) : vec3(0.0, 0.0, 1.0);
  outNormal = vec4(normal, 1.0);
}
