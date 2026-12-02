#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outBright;

layout(set = 0, binding = 0) uniform sampler2D hdrColor;

const float kThreshold = 1.0;

void main() {
  // hdrColor is full-res, this target is half-res - sampling at the same UV with a
  // linear-filter sampler doubles as a cheap box downsample.
  vec3 color = texture(hdrColor, inUv).rgb;
  float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
  float weight = max(luma - kThreshold, 0.0) / max(luma, 1e-4);
  outBright = vec4(color * weight, 1.0);
}
