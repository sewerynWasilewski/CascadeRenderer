#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D hdrColor;
layout(set = 0, binding = 1) uniform sampler2D bloom;

const float kBloomIntensity = 0.6;

void main() {
  vec3 color = texture(hdrColor, inUv).rgb + texture(bloom, inUv).rgb * kBloomIntensity;
  outColor = vec4(color, 1.0);
}
