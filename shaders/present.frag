#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D sourceColor;

layout(push_constant) uniform PushConstants {
  float exposure;
  int debugMode; // 0 = lit, 1 = albedo, 2 = normal, 3/6/7 = depth/shadow map/shadow atlas,
                 // 4/5 = bloom bright/blur (tonemapped below, same as lit)
} pc;

void main() {
  if (pc.debugMode == 1) {
    outColor = vec4(texture(sourceColor, inUv).rgb, 1.0);
    return;
  }
  if (pc.debugMode == 2) {
    // Pixels not covered by geometry contain a zero normal; normalize(0) is NaN.
    vec3  n = texture(sourceColor, inUv).rgb;
    float len = length(n);
    outColor = vec4(len > 1e-4 ? n / len * 0.5 + 0.5 : vec3(0.0), 1.0);
    return;
  }
  if (pc.debugMode == 3 || pc.debugMode == 6) {
    outColor = vec4(vec3(texture(sourceColor, inUv).r), 1.0);
    return;
  }
  if (pc.debugMode == 7) {
    // Perspective depth packs almost the whole [near,far] range into values just under 1.0 -
    // pow() pulls that back into a visible range for debugging (shadow sampling elsewhere
    // compares raw depth directly, so this is display-only).
    outColor = vec4(vec3(pow(texture(sourceColor, inUv).r, 64.0)), 1.0);
    return;
  }

  vec3 hdr = texture(sourceColor, inUv).rgb;
  vec3 mapped = hdr * pc.exposure;
  mapped = mapped / (mapped + vec3(1.0));

  outColor = vec4(mapped, 1.0);
}
