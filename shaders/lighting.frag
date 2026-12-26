#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outHdr;

layout(set = 0, binding = 0) uniform sampler2D gbufferAlbedo;
layout(set = 0, binding = 1) uniform sampler2D gbufferNormal;
layout(set = 0, binding = 2) uniform sampler2D gbufferDepth;
layout(set = 0, binding = 3) uniform sampler2D shadowCascades;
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

layout(std430, set = 0, binding = 9) readonly buffer CascadeData {
  mat4 cascadeViewProj[4];
  vec4 cascadeAtlasRect[4]; // (u, v, uSize, vSize), normalized [0,1]
  vec4 splitDepths;         // view-space Z where each cascade ends (.w = camera far plane)
} cascades;

layout(push_constant) uniform PushConstants {
  mat4  invViewProj;
  vec4  lightDirToLight;
  vec4  lightColorIntensity;
  vec4  cameraPosition;
  vec4  cameraForward;
  vec4  ambient;
  uvec4 tileGrid; // x = tilesX, y = tileSizePx, z = maxLightsPerTile, w unused
} pc;

const float kShininess  = 64.0;
const float kShadowBias = 0.0005;

// World-space offset along the surface normal before sampling, scaled by slope (grazing angles
// need more). A fixed NDC bias alone doesn't transfer across shadow maps with different world-
// space depth ranges (e.g. a tight near cascade vs. a whole-scene map), causing self-shadowing
// acne on the smaller-range maps; this offset is range-independent so it fixes all of them.
const float kNormalOffsetScale = 0.05;

const uint LIGHT_TYPE_DIRECTIONAL = 0u;
const uint LIGHT_TYPE_POINT       = 1u;
const uint LIGHT_TYPE_SPOT        = 2u;

// 3x3 PCF against one atlas tile - shared by the directional cascades and the point/spot atlas,
// each caller passing its own texture/view-proj/tile rect.
float sampleAtlasShadowPCF(sampler2D atlasTex, vec3 worldPos, mat4 viewProj, vec4 atlasRect) {
  vec4 lightClip = viewProj * vec4(worldPos, 1.0);
  vec3 lightNdc  = lightClip.xyz / lightClip.w;
  vec2 localUv   = lightNdc.xy * 0.5 + 0.5;

  if (localUv.x < 0.0 || localUv.x > 1.0 || localUv.y < 0.0 || localUv.y > 1.0 || lightNdc.z > 1.0)
    return 1.0;

  vec2 atlasUv = atlasRect.xy + localUv * atlasRect.zw;
  vec2 texel   = 1.0 / vec2(textureSize(atlasTex, 0));
  // Inset half a texel from the tile's true edge - this sampler filters LINEAR, which blends
  // with whatever texel is physically adjacent regardless of the queried coordinate. Clamping
  // only to the exact edge still lets that hardware blend reach one texel into the next tile;
  // half a texel of margin is the most a bilinear tap can reach from its query point.
  vec2 tileMin = atlasRect.xy + texel;
  vec2 tileMax = atlasRect.xy + atlasRect.zw - texel;

  float shadow = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 sampleUv = clamp(atlasUv + vec2(x, y) * texel, tileMin, tileMax);
      float closestDepth = texture(atlasTex, sampleUv).r;
      shadow += (lightNdc.z - kShadowBias > closestDepth) ? 0.0 : 1.0;
    }
  }
  return shadow / 9.0;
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
    outHdr = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  vec3 albedo = texture(gbufferAlbedo, inUv).rgb;
  vec3 N = normalize(texture(gbufferNormal, inUv).rgb);

  vec4 clip = vec4(inUv.x * 2.0 - 1.0, inUv.y * 2.0 - 1.0, depth, 1.0);
  vec4 world = pc.invViewProj * clip;
  vec3 worldPos = world.xyz / world.w;

  vec3 V = normalize(pc.cameraPosition.xyz - worldPos);

  // Directional light (sun) - pick the cascade whose split range contains this fragment's
  // view-space depth, then PCF-sample that cascade's tile. Tighter cascades near the camera
  // get far more shadow-map texels per world unit than one whole-scene map ever could.
  //
  // viewZ is relative to the camera's current forward vector, so turning the camera (not just
  // moving it) shifts which cascade a given world point falls into - a hard cutoff here would
  // make the shadow visibly pop as that boundary sweeps across the screen during a turn. Blend
  // across a band before each boundary into the next cascade to hide that transition.
  float viewZ = dot(worldPos - pc.cameraPosition.xyz, pc.cameraForward.xyz);
  uint cascadeIdx = 3u;
  float blendT = 0.0;
  if (viewZ < cascades.splitDepths.x) {
    cascadeIdx = 0u;
    blendT = smoothstep(cascades.splitDepths.x * 0.9, cascades.splitDepths.x, viewZ);
  } else if (viewZ < cascades.splitDepths.y) {
    cascadeIdx = 1u;
    blendT = smoothstep(cascades.splitDepths.y * 0.9, cascades.splitDepths.y, viewZ);
  } else if (viewZ < cascades.splitDepths.z) {
    cascadeIdx = 2u;
    blendT = smoothstep(cascades.splitDepths.z * 0.9, cascades.splitDepths.z, viewZ);
  }

  vec3 L = normalize(pc.lightDirToLight.xyz);
  vec3 H = normalize(L + V);
  float nDotL = max(dot(N, L), 0.0);
  vec3 sunShadowPos = worldPos + N * kNormalOffsetScale * (1.0 - nDotL);
  float sunShadow = sampleAtlasShadowPCF(shadowCascades, sunShadowPos,
                                         cascades.cascadeViewProj[cascadeIdx], cascades.cascadeAtlasRect[cascadeIdx]);
  if (blendT > 0.0 && cascadeIdx < 3u) {
    float nextShadow = sampleAtlasShadowPCF(shadowCascades, sunShadowPos,
                                            cascades.cascadeViewProj[cascadeIdx + 1u], cascades.cascadeAtlasRect[cascadeIdx + 1u]);
    sunShadow = mix(sunShadow, nextShadow, blendT);
  }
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

    float nDotLd  = max(dot(N, Ld), 0.0);
    uint face = (type == LIGHT_TYPE_POINT) ? selectCubeFace(-toLight) : 0u;
    vec3 dynShadowPos = worldPos + N * kNormalOffsetScale * (1.0 - nDotLd);
    float dynShadow = sampleAtlasShadowPCF(shadowAtlas, dynShadowPos, shadowInfos[lightIdx].viewProj[face], shadowInfos[lightIdx].atlasRect[face]);

    vec3  Hd      = normalize(Ld + V);
    float specDyn = (nDotLd > 0.0) ? pow(max(dot(N, Hd), 0.0), kShininess) : 0.0;

    vec3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.a * atten * spotFactor * dynShadow;
    color += albedo * radiance * nDotLd + radiance * specDyn;
  }

  outHdr = vec4(color, 1.0);
}
