#version 450

layout(location = 0) out vec2 outUv;

void main() {
  vec2 corner = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));

  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);

  // Vulkan's NDC and texture-sampling Y both already point down, and the 3D camera's
  // projection corrects for GLM's OpenGL-convention output on its own (see proj[1][1]
  // *= -1 in camera.cpp) - so this UV needs no extra flip to land right-side-up.
  outUv = corner;
}
