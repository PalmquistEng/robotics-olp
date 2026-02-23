"""
GLSL shaders for CAD rendering, background, and GPU ID-buffer picking (core profile, GLSL 410).

Rendering shaders: Three-point Blinn-Phong with energy-conserving specular,
Fresnel rim for silhouette definition.

Pick shaders (two pairs):
  "on"      — PICK_VERT/PICK_FRAG for mesh geometry (uses face_id attribute).
  "overlay" — PICK_OVERLAY_VERT/PICK_OVERLAY_FRAG for edge/vertex pick geometry
              that lacks face_id.
"""

# ---------------------------------------------------------------------------
# Background gradient — screen-space full-screen quad
# ---------------------------------------------------------------------------

BG_VERT = """#version 410

in vec4 p3d_Vertex;

out float vY;

void main() {
    gl_Position = p3d_Vertex;
    vY = p3d_Vertex.y * 0.5 + 0.5;  // map [-1,1] -> [0,1]
}
"""

BG_FRAG = """#version 410

uniform vec4 u_sky_color;
uniform vec4 u_ground_color;

in float vY;

out vec4 p3d_FragColor;

void main() {
    p3d_FragColor = mix(u_ground_color, u_sky_color, vY);
}
"""

# ---------------------------------------------------------------------------
# Mesh shaders — three-point Blinn-Phong with Fresnel rim
# ---------------------------------------------------------------------------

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

uniform float u_ghost_alpha;
uniform vec3 u_ghost_color;

in vec3 vNormal;
in vec3 vPos;
in vec4 vColor;

out vec4 p3d_FragColor;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, 0.0), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, 0.0), vec3(1.0 / 2.2));
}

void main() {
    if (u_ghost_alpha < 0.99) {
        p3d_FragColor = vec4(u_ghost_color, u_ghost_alpha);
        return;
    }
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(-vPos);

    vec3 albedo = srgb_to_linear(vColor.rgb);

    // Three-point lighting (computed in linear space)
    vec3 L0 = normalize(vec3(0.8, 0.5, 0.9));    vec3 C0 = vec3(1.0, 0.98, 0.95);
    vec3 L1 = normalize(vec3(-0.6, -0.2, 0.5));   vec3 C1 = vec3(0.30, 0.32, 0.36);
    vec3 L2 = normalize(vec3(0.0, -0.8, 0.4));    vec3 C2 = vec3(0.35, 0.38, 0.42);

    vec3 color = albedo * 0.12;
    float d0 = max(dot(N, L0), 0.0);
    color += albedo * C0 * d0;
    float d1 = max(dot(N, L1), 0.0);
    color += albedo * C1 * d1;
    float d2 = max(dot(N, L2), 0.0);
    color += albedo * C2 * d2;

    // Specular — key light only (avoids triangulation artifacts on curved surfaces)
    vec3 H0 = normalize(L0 + V);
    float s0 = pow(max(dot(N, H0), 0.0), 128.0) * step(0.001, d0);
    color += vec3(0.85, 0.88, 0.95) * s0;

    // Fresnel rim — soft exponent to avoid exposing triangle edges
    float NdotV  = max(dot(N, V), 0.0);
    float fresnel = 0.04 + 0.96 * pow(1.0 - NdotV, 3.0);
    color += vec3(0.08, 0.10, 0.13) * fresnel;

    p3d_FragColor = vec4(linear_to_srgb(color), vColor.a);
}
"""

# ---------------------------------------------------------------------------
# Edge shaders — GPU screen-space line expansion
# ---------------------------------------------------------------------------

EDGE_VERT = """#version 410

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform float u_thickness_px;
uniform vec2 u_viewport_size;

in vec4 p3d_Vertex;
in vec3 prev_pos;
in vec3 next_pos;
in float side;

void main() {
    vec4 clip_cur  = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    vec4 clip_prev = p3d_ModelViewProjectionMatrix * vec4(prev_pos, 1.0);
    vec4 clip_next = p3d_ModelViewProjectionMatrix * vec4(next_pos, 1.0);

    // Project to screen space for direction computation
    vec2 sc = clip_cur.xy  / clip_cur.w  * u_viewport_size;
    vec2 sp = clip_prev.xy / clip_prev.w * u_viewport_size;
    vec2 sn = clip_next.xy / clip_next.w * u_viewport_size;

    vec2 dp = sc - sp;
    vec2 dn = sn - sc;
    float lp = length(dp);
    float ln = length(dn);

    // Tangent: averaged direction at internal vertices, single direction at endpoints
    vec2 tangent;
    if (lp > 0.001 && ln > 0.001) {
        tangent = normalize(dp / lp + dn / ln);
    } else if (ln > 0.001) {
        tangent = dn / ln;
    } else if (lp > 0.001) {
        tangent = dp / lp;
    } else {
        tangent = vec2(1.0, 0.0);
    }

    vec2 normal = vec2(-tangent.y, tangent.x);

    // Miter correction: scale up at bends to keep constant width, clamped for sharp angles
    float miter_scale = 1.0;
    if (lp > 0.001 && ln > 0.001) {
        vec2 seg_n = vec2(-(dn / ln).y, (dn / ln).x);
        float d = dot(normal, seg_n);
        miter_scale = clamp(1.0 / max(abs(d), 0.25), 1.0, 4.0);
    }

    vec2 offset = normal * (side * u_thickness_px * miter_scale) / u_viewport_size;

    gl_Position = clip_cur + vec4(offset * clip_cur.w, 0.0, 0.0);
}
"""

EDGE_FRAG = """#version 410

uniform vec4 u_color;

out vec4 p3d_FragColor;

void main() {
    p3d_FragColor = u_color;
}
"""

# ---------------------------------------------------------------------------
# Vertex marker — screen-space crosshair (constant pixel radius)
# ---------------------------------------------------------------------------

VERTEX_MARKER_VERT = """#version 410

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform float u_marker_radius_px;
uniform vec2 u_viewport_size;

in vec4 p3d_Vertex;
in vec2 corner;

out vec2 vCenter_screen;

void main() {
    vec4 clip = p3d_ModelViewProjectionMatrix * vec4(p3d_Vertex.xyz, 1.0);
    // Center in window coordinates (for fragment cross test)
    vCenter_screen = (clip.xy / clip.w * 0.5 + 0.5) * u_viewport_size;
    // Quad extent in clip space (constant pixel size)
    vec2 offset_ndc = corner * u_marker_radius_px * 2.0 / u_viewport_size;
    gl_Position = clip + vec4(offset_ndc * clip.w, 0.0, 0.0);
}
"""

VERTEX_MARKER_FRAG = """#version 410

uniform vec4 u_color;
uniform float u_marker_radius_px;
uniform float u_arm_width_px;

in vec2 vCenter_screen;

out vec4 p3d_FragColor;

void main() {
    vec2 d = abs(gl_FragCoord.xy - vCenter_screen);
    float half_width = u_arm_width_px * 0.5;
    // Cross: horizontal bar (|y| <= half_width, |x| <= radius) or vertical bar (|x| <= half_width, |y| <= radius)
    bool in_h = d.y <= half_width && d.x <= u_marker_radius_px;
    bool in_v = d.x <= half_width && d.y <= u_marker_radius_px;
    if (in_h || in_v)
        p3d_FragColor = u_color;
    else
        discard;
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
