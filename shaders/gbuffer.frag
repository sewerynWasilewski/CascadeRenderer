#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec2 inUv;
layout(location = 2) flat in uint inTextureIndex;
layout(location = 3) in vec3 inDiffuseColor;
layout(location = 4) flat in uint inNormalTextureIndex;
layout(location = 5) in vec3 inWorldPos;

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;

layout(set = 0, binding = 0) uniform sampler2D textures[128];

// Tangent frame from screen-space derivatives (Schuler) - no precomputed vertex tangent needed.
// worldPos/uv derivatives across the triangle give two edge vectors in both spaces; solving for
// the UV-space basis in world space is exactly the tangent/bitangent.
mat3 computeTBN(vec3 worldPos, vec3 N, vec2 uv) {
  vec3 dp1 = dFdx(worldPos);
  vec3 dp2 = dFdy(worldPos);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);

  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;

  float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  return mat3(T * invmax, B * invmax, N);
}

void main() {
  vec3 albedo = (inTextureIndex != 0xFFFFFFFFu)
    ? texture(textures[inTextureIndex], inUv).rgb * inDiffuseColor
    : inDiffuseColor;
  outAlbedo = vec4(albedo, 1.0);

  vec3 normal = length(inNormal) > 1e-4 ? normalize(inNormal) : vec3(0.0, 0.0, 1.0);
  if (inNormalTextureIndex != 0xFFFFFFFFu) {
    vec3 mapNormalTS = texture(textures[inNormalTextureIndex], inUv).rgb * 2.0 - 1.0;
    normal = normalize(computeTBN(inWorldPos, normal, inUv) * mapNormalTS);
  }
  outNormal = vec4(normal, 1.0);
}
