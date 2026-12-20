#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outHdr;

layout(set = 0, binding = 0) uniform sampler2D gbufferAlbedo;
layout(set = 0, binding = 1) uniform sampler2D gbufferNormal;
layout(set = 0, binding = 2) uniform sampler2D gbufferDepth;
layout(set = 0, binding = 3) uniform sampler2D shadowMap;
layout(set = 0, binding = 4) uniform sampler2D shadowAtlas;

struct LightData {
  vec4 positionAndRange;   // xyz = position, w = range
  vec4 directionAndType;   // xyz = direction, w = (float)type
  vec4 colorAndIntensity;  // rgb = color, w = intensity
  vec4 coneAngles;         // x = cos(inner), y = cos(outer)
};

struct ShadowInfo {
  mat4 viewProj[6];  // only [0] for spot; all 6 (cube faces) for point
  vec4 atlasRect[6]; // (u, v, uSize, vSize), normalized [0,1]
};

layout(std430, set = 0, binding = 5) readonly buffer Lights       { LightData  lights[]; };
layout(std430, set = 0, binding = 6) readonly buffer ShadowInfos  { ShadowInfo shadowInfos[]; };
layout(std430, set = 0, binding = 7) readonly buffer LightCounts  { uint counts[]; };
layout(std430, set = 0, binding = 8) readonly buffer LightIndices { uint indices[]; };

layout(push_constant) uniform PushConstants {
  mat4  invViewProj;
  mat4  lightViewProj;
  vec4  lightDirToLight;
  vec4  lightColorIntensity;
  vec4  cameraPosition;
  vec4  ambient;
  uvec4 tileGrid; // x = tilesX, y = tileSizePx, z = maxLightsPerTile, w unused
} pc;

const float kShininess  = 64.0;
const float kShadowBias = 0.0015;

const uint LIGHT_TYPE_DIRECTIONAL = 0u;
const uint LIGHT_TYPE_POINT       = 1u;
const uint LIGHT_TYPE_SPOT        = 2u;

// 3x3 PCF against the directional light's depth map. Points outside the light's
// frustum (or beyond its far plane) are treated as fully lit.
float sampleShadow(vec3 worldPos) {
  vec4 lightClip = pc.lightViewProj * vec4(worldPos, 1.0);
  vec3 lightNdc  = lightClip.xyz / lightClip.w;
  vec2 shadowUv  = lightNdc.xy * 0.5 + 0.5;

  if (shadowUv.x < 0.0 || shadowUv.x > 1.0 || shadowUv.y < 0.0 || shadowUv.y > 1.0 || lightNdc.z > 1.0)
    return 1.0;

  vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
  float shadow = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float closestDepth = texture(shadowMap, shadowUv + vec2(x, y) * texel).r;
      shadow += (lightNdc.z - kShadowBias > closestDepth) ? 0.0 : 1.0;
    }
  }
  return shadow / 9.0;
}

// Single tap against one light's tile in the shared atlas - no PCF here yet, kept simple for v1.
float sampleAtlasShadow(vec3 worldPos, mat4 viewProj, vec4 atlasRect) {
  vec4 lightClip = viewProj * vec4(worldPos, 1.0);
  vec3 lightNdc  = lightClip.xyz / lightClip.w;
  vec2 localUv   = lightNdc.xy * 0.5 + 0.5;

  if (localUv.x < 0.0 || localUv.x > 1.0 || localUv.y < 0.0 || localUv.y > 1.0 || lightNdc.z > 1.0)
    return 1.0;

  vec2 atlasUv = atlasRect.xy + localUv * atlasRect.zw;
  float closestDepth = texture(shadowAtlas, atlasUv).r;
  return (lightNdc.z - kShadowBias > closestDepth) ? 0.0 : 1.0;
}

// Which of the 6 cube faces (same order as computePointLightViewProj: +X,-X,+Y,-Y,+Z,-Z)
// a direction from the light falls into.
uint selectCubeFace(vec3 dir) {
  vec3 a = abs(dir);
  if (a.x >= a.y && a.x >= a.z) return dir.x > 0.0 ? 0u : 1u;
  if (a.y >= a.x && a.y >= a.z) return dir.y > 0.0 ? 2u : 3u;
  return dir.z > 0.0 ? 4u : 5u;
}

void main() {
  float depth = texture(gbufferDepth, inUv).r;

  if (depth >= 1.0) {
    outHdr = vec4(pc.ambient.rgb, 1.0);
    return;
  }

  vec3 albedo = texture(gbufferAlbedo, inUv).rgb;
  vec3 N = normalize(texture(gbufferNormal, inUv).rgb);

  vec4 clip = vec4(inUv.x * 2.0 - 1.0, inUv.y * 2.0 - 1.0, depth, 1.0);
  vec4 world = pc.invViewProj * clip;
  vec3 worldPos = world.xyz / world.w;

  vec3 V = normalize(pc.cameraPosition.xyz - worldPos);

  // Directional light (sun) - unchanged from before, always applied.
  vec3 L = normalize(pc.lightDirToLight.xyz);
  vec3 H = normalize(L + V);
  float nDotL = max(dot(N, L), 0.0);
  float sunShadow = sampleShadow(worldPos);
  float sunSpecular = (nDotL > 0.0) ? pow(max(dot(N, H), 0.0), kShininess) : 0.0;
  vec3 sunRadiance = pc.lightColorIntensity.rgb * pc.lightColorIntensity.a * sunShadow;
  vec3 color = albedo * (pc.ambient.rgb + sunRadiance * nDotL) + sunRadiance * sunSpecular;

  // Point/spot lights - only the ones LightCull put in this fragment's screen tile.
  uint tileX      = uint(gl_FragCoord.x) / pc.tileGrid.y;
  uint tileY      = uint(gl_FragCoord.y) / pc.tileGrid.y;
  uint tileIndex  = tileY * pc.tileGrid.x + tileX;
  uint tileBase   = tileIndex * pc.tileGrid.z;
  uint tileCount  = min(counts[tileIndex], pc.tileGrid.z); // defensive: never trust past maxLightsPerTile

  for (uint i = 0u; i < tileCount; ++i) {
    uint lightIdx = indices[tileBase + i];
    LightData light = lights[lightIdx];
    uint type = uint(light.directionAndType.w);

    vec3  toLight = light.positionAndRange.xyz - worldPos;
    float dist    = length(toLight);
    vec3  Ld      = toLight / max(dist, 1e-4);

    float atten = clamp(1.0 - dist / max(light.positionAndRange.w, 1e-4), 0.0, 1.0);
    atten *= atten;

    float spotFactor = 1.0;
    if (type == LIGHT_TYPE_SPOT) {
      vec3  spotDir  = normalize(light.directionAndType.xyz);
      float cosAngle = dot(-Ld, spotDir);
      spotFactor = clamp((cosAngle - light.coneAngles.y) / max(light.coneAngles.x - light.coneAngles.y, 1e-4), 0.0, 1.0);
    }

    uint face = (type == LIGHT_TYPE_POINT) ? selectCubeFace(-toLight) : 0u;
    float dynShadow = sampleAtlasShadow(worldPos, shadowInfos[lightIdx].viewProj[face], shadowInfos[lightIdx].atlasRect[face]);

    vec3  Hd      = normalize(Ld + V);
    float nDotLd  = max(dot(N, Ld), 0.0);
    float specDyn = (nDotLd > 0.0) ? pow(max(dot(N, Hd), 0.0), kShininess) : 0.0;

    vec3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.a * atten * spotFactor * dynShadow;
    color += albedo * radiance * nDotLd + radiance * specDyn;
  }

  outHdr = vec4(color, 1.0);
}
