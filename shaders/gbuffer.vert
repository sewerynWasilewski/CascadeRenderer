#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec2 outUv;
layout(location = 2) flat out uint outTextureIndex;
layout(location = 3) out vec3 outDiffuseColor;

struct ObjectData {
  mat4 mvp;
  mat4 model;
  uint textureIndex;
  vec3 diffuseColor;
};

layout(set = 0, binding = 1) readonly buffer ObjectDataBuffer {
  ObjectData objects[];
};

void main() {
  ObjectData obj = objects[gl_InstanceIndex];

  gl_Position = obj.mvp * vec4(inPosition, 1.0);

  outNormal = mat3(obj.model) * inNormal;
  outUv = inUv;
  outTextureIndex = obj.textureIndex;
  outDiffuseColor = obj.diffuseColor;
}
