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
# Mesh shaders — Cook-Torrance PBR with analytical environment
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
uniform vec3  u_ghost_color;

uniform float u_metallic;
uniform float u_roughness;
uniform vec3  u_base_color_override;
uniform float u_use_base_color_override;
uniform float u_env_intensity;
uniform float u_user_alpha;  /* 1.0 = opaque, 0.25--0.35 = Make Transparent */

in vec3 vNormal;
in vec3 vPos;
in vec4 vColor;

out vec4 p3d_FragColor;

const float PI = 3.14159265359;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, 0.0), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, 0.0), vec3(1.0 / 2.2));
}

// GGX / Trowbridge-Reitz normal distribution
float D_GGX(float NdotH, float a2) {
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-7);
}

// Schlick-GGX geometry term (single direction)
float G_SchlickGGX(float NdotX, float k) {
    return NdotX / (NdotX * (1.0 - k) + k + 1e-7);
}

// Smith geometry function (combined for light and view)
float G_Smith(float NdotV, float NdotL, float roughness) {
    float r1 = roughness + 1.0;
    float k = (r1 * r1) / 8.0;
    return G_SchlickGGX(NdotV, k) * G_SchlickGGX(NdotL, k);
}

// Schlick Fresnel approximation
vec3 F_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Roughness-adjusted Fresnel for ambient
vec3 F_SchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) *
           pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Cook-Torrance specular BRDF for a single directional light
vec3 CookTorrance(vec3 N, vec3 V, vec3 L, vec3 radiance,
                  vec3 albedo, vec3 F0, float roughness, float metallic) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float a = roughness * roughness;
    float a2 = a * a;

    float D = D_GGX(NdotH, a2);
    float G = G_Smith(NdotV, NdotL, roughness);
    vec3  F = F_Schlick(HdotV, F0);

    vec3 specular = (D * G * F) / (4.0 * NdotV * NdotL + 1e-4);

    vec3 kD = (1.0 - F) * (1.0 - metallic);

    return (kD * albedo / PI + specular) * radiance * NdotL;
}

// Analytical studio environment (no cubemap required).
// Approximates an industrial photography studio with:
//   - bright ceiling (+Y)
//   - dark floor (-Y)
//   - gradient sides with softbox highlight (+X)
// dir is a view-space direction; since lighting is also view-space this is consistent.
vec3 studioEnv(vec3 dir, float blur) {
    float up = dir.y;
    // Vertical gradient: warm floor → bright cool ceiling
    vec3 floor_c  = vec3(0.08, 0.07, 0.06);
    vec3 ceil_c   = vec3(0.55, 0.58, 0.65);
    float t = up * 0.5 + 0.5;         // 0 = down, 1 = up
    t = mix(t, 0.5, blur);            // blur toward mid-grey for rough surfaces
    vec3 col = mix(floor_c, ceil_c, t);

    // Primary softbox: large bright area light (+X, upper)
    float sb1 = smoothstep(0.0, 0.6, dir.x) * smoothstep(-0.1, 0.5, up);
    float sharp1 = mix(sb1 * sb1, sb1, blur);  // sharper for smooth surfaces
    col += vec3(0.9, 0.9, 0.95) * sharp1 * (1.0 - blur * 0.6);

    // Secondary fill softbox (-X side)
    float sb2 = smoothstep(-0.1, 0.5, -dir.x) * smoothstep(-0.3, 0.3, up);
    col += vec3(0.25, 0.26, 0.30) * sb2 * (1.0 - blur * 0.7);

    // Overhead hotspot (top-center, simulates area light directly above)
    float overhead = max(up, 0.0);
    overhead = overhead * overhead * overhead;
    col += vec3(0.3, 0.3, 0.35) * overhead * (1.0 - blur * 0.5);

    return col;
}

void main() {
    // Ghost pass — unchanged
    if (u_ghost_alpha < 0.99) {
        p3d_FragColor = vec4(u_ghost_color, u_ghost_alpha);
        return;
    }

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(-vPos);

    // Base colour: material override or vertex colour
    vec3 vertColor = srgb_to_linear(vColor.rgb);
    vec3 albedo = mix(vertColor, srgb_to_linear(u_base_color_override), u_use_base_color_override);

    float metallic  = u_metallic;
    float roughness = clamp(u_roughness, 0.04, 1.0);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // --- Direct lighting: 3-point key/fill/rim (view-space directions) ---
    vec3 L0 = normalize(vec3( 0.8,  0.5, 0.9));  vec3 C0 = vec3(1.00, 0.98, 0.95) * 1.6;
    vec3 L1 = normalize(vec3(-0.6, -0.2, 0.5));  vec3 C1 = vec3(0.30, 0.32, 0.36) * 1.2;
    vec3 L2 = normalize(vec3( 0.0, -0.8, 0.4));  vec3 C2 = vec3(0.35, 0.38, 0.42) * 1.0;

    vec3 direct = vec3(0.0);
    direct += CookTorrance(N, V, L0, C0, albedo, F0, roughness, metallic);
    direct += CookTorrance(N, V, L1, C1, albedo, F0, roughness, metallic);
    direct += CookTorrance(N, V, L2, C2, albedo, F0, roughness, metallic);

    // --- Analytical environment (IBL approximation) ---
    vec3 R = reflect(-V, N);
    float blur = roughness * roughness;   // perceptual roughness → blur factor

    vec3 envSpec = studioEnv(R, blur);
    vec3 envDiff = studioEnv(N, 1.0);     // fully blurred for diffuse

    float NdotV = max(dot(N, V), 0.001);
    vec3 F_env = F_SchlickRoughness(NdotV, F0, roughness);
    vec3 kD_env = (1.0 - F_env) * (1.0 - metallic);

    vec3 ambient = (kD_env * albedo * envDiff + F_env * envSpec) * u_env_intensity;

    vec3 color = direct + ambient;

    // User transparency (Make Transparent): uniform alpha, flatten lighting for even look
    float outAlpha = (u_user_alpha >= 0.999) ? vColor.a : u_user_alpha;
    if (u_user_alpha < 0.999) {
        // Blend toward albedo to avoid patchy light/dark spots; keep part color
        color = mix(albedo * 0.9, color, 0.35);
    }
    p3d_FragColor = vec4(linear_to_srgb(color), outAlpha);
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
