"""GLSL Blinn-Phong mesh shader (view-space, macOS core profile)."""

MESH_VERT = """#version 150

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;

in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;

out vec3 vNormal;
out vec3 vPos;
out vec4 vColor;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    vPos = (p3d_ModelViewMatrix * p3d_Vertex).xyz;
    vNormal = normalize(p3d_NormalMatrix * p3d_Normal);
    vColor = p3d_Color;
}
"""

MESH_FRAG = """#version 150

in vec3 vNormal;
in vec3 vPos;
in vec4 vColor;

out vec4 p3d_FragColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(-vPos);
    vec3 L0 = normalize(vec3(0.8, 0.5, 0.9));
    vec3 C0 = vec3(1.0, 0.98, 0.95);
    vec3 L1 = normalize(vec3(-0.6, -0.2, 0.5));
    vec3 C1 = vec3(0.30, 0.32, 0.36);
    vec3 L2 = normalize(vec3(0.0, -0.8, 0.4));
    vec3 C2 = vec3(0.35, 0.38, 0.42);
    vec3 color = vColor.rgb * 0.12;
    float d0 = max(dot(N, L0), 0.0);
    color += vColor.rgb * C0 * d0;
    vec3 H0 = normalize(L0 + V);
    float s0 = pow(max(dot(N, H0), 0.0), 128.0) * step(0.001, d0);
    color += vec3(0.85, 0.88, 0.95) * s0;
    float d1 = max(dot(N, L1), 0.0);
    color += vColor.rgb * C1 * d1;
    float d2 = max(dot(N, L2), 0.0);
    color += vColor.rgb * C2 * d2;
    p3d_FragColor = vec4(color, vColor.a);
}
"""
