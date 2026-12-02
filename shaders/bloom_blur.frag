#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D source;

void main() {
  vec2 texel = 1.0 / vec2(textureSize(source, 0));
  vec3 sum = vec3(0.0);
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      sum += texture(source, inUv + vec2(x, y) * texel).rgb;
    }
  }
  outColor = vec4(sum / 25.0, 1.0);
}
