#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec2 inUv;
layout(location = 2) flat in uint inTextureIndex;
layout(location = 3) in vec3 inDiffuseColor;

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;

layout(set = 0, binding = 0) uniform sampler2D textures[128];

void main() {
  vec3 albedo = (inTextureIndex != 0xFFFFFFFFu)
    ? texture(textures[inTextureIndex], inUv).rgb * inDiffuseColor
    : inDiffuseColor;
  outAlbedo = vec4(albedo, 1.0);

  vec3 normal = length(inNormal) > 1e-4 ? normalize(inNormal) : vec3(0.0, 0.0, 1.0);
  outNormal = vec4(normal, 1.0);
}
