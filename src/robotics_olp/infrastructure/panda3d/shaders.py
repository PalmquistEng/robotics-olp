"""
GLSL shaders for CAD rendering and GPU ID-buffer picking (core profile, GLSL 410).

Rendering shaders: Three-point Blinn-Phong with energy-conserving specular,
Fresnel rim for silhouette definition.

Pick shaders (two pairs):
  "on"      — PICK_VERT/PICK_FRAG for mesh geometry (uses face_id attribute).
  "overlay" — PICK_OVERLAY_VERT/PICK_OVERLAY_FRAG for edge/vertex pick geometry
              that lacks face_id.
"""

MESH_VERT = """#version 410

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

MESH_FRAG = """#version 410

in vec3 vNormal;
in vec3 vPos;
in vec4 vColor;

out vec4 p3d_FragColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(-vPos);

    // Three-point lighting
    vec3 L0 = normalize(vec3(0.8, 0.5, 0.9));    vec3 C0 = vec3(1.0, 0.98, 0.95);
    vec3 L1 = normalize(vec3(-0.6, -0.2, 0.5));   vec3 C1 = vec3(0.30, 0.32, 0.36);
    vec3 L2 = normalize(vec3(0.0, -0.8, 0.4));    vec3 C2 = vec3(0.35, 0.38, 0.42);

    // Ambient + diffuse (unchanged)
    vec3 color = vColor.rgb * 0.12;
    float d0 = max(dot(N, L0), 0.0);
    color += vColor.rgb * C0 * d0;
    float d1 = max(dot(N, L1), 0.0);
    color += vColor.rgb * C1 * d1;
    float d2 = max(dot(N, L2), 0.0);
    color += vColor.rgb * C2 * d2;

    // Specular — key light only (avoids triangulation artifacts on curved surfaces)
    vec3 H0 = normalize(L0 + V);
    float s0 = pow(max(dot(N, H0), 0.0), 128.0) * step(0.001, d0);
    color += vec3(0.85, 0.88, 0.95) * s0;

    // Fresnel rim — soft exponent to avoid exposing triangle edges
    float NdotV  = max(dot(N, V), 0.0);
    float fresnel = 0.04 + 0.96 * pow(1.0 - NdotV, 3.0);
    color += vec3(0.08, 0.10, 0.13) * fresnel;

    p3d_FragColor = vec4(color, vColor.a);
}
"""

# ---------------------------------------------------------------------------
# Pick shaders — flat-color output, no lighting, no AA
# ---------------------------------------------------------------------------

PICK_VERT = """#version 410

uniform mat4 p3d_ModelViewProjectionMatrix;

in vec4 p3d_Vertex;
in float face_id;

out float vFaceId;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    vFaceId = face_id;
}
"""

PICK_FRAG = """#version 410

uniform int u_pick_mode;       // 0 = instance, 1 = face, 2+ = edge/vertex
uniform vec4 u_instance_color; // pre-encoded instance pick color
uniform int u_face_id_offset;  // global offset added to per-vertex face_id

in float vFaceId;

out vec4 p3d_FragColor;

void main() {
    if (u_pick_mode >= 2) {
        // Edge/vertex modes: mesh renders black as depth backdrop;
        // actual pick colors come from overlay geometry.
        p3d_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    if (u_pick_mode == 0) {
        p3d_FragColor = u_instance_color;
    } else {
        int fid = int(vFaceId + 0.5) + u_face_id_offset;
        float r = float(fid & 0xFF) / 255.0;
        float g = float((fid >> 8) & 0xFF) / 255.0;
        float b = float((fid >> 16) & 0xFF) / 255.0;
        p3d_FragColor = vec4(r, g, b, 1.0);
    }
}
"""

# ---------------------------------------------------------------------------
# Overlay pick shaders — for edge/vertex geometry that lacks face_id
# ---------------------------------------------------------------------------

PICK_OVERLAY_VERT = """#version 410

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform float u_point_size;

in vec4 p3d_Vertex;
in vec4 p3d_Color;

out vec4 vColor;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    gl_PointSize = u_point_size;
    vColor = p3d_Color;
}
"""

PICK_OVERLAY_FRAG = """#version 410

uniform int u_pick_mode;
uniform int u_is_pick_overlay;  // 2 = edge, 3 = vertex

in vec4 vColor;

out vec4 p3d_FragColor;

void main() {
    if (u_is_pick_overlay != u_pick_mode) {
        discard;
    }
    p3d_FragColor = vColor;
}
"""
