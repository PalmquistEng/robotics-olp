#pragma once

#include <cmath>
#include <bx/bx.h>
#include <bx/math.h>
#include <bgfx/bgfx.h>

enum class ProjectionMode { Perspective, Orthographic };

enum class ViewPreset {
    Free, Front, Back, Left, Right, Top, Bottom, Isometric
};

class Camera {
public:
    float target[3] = {0.0f, 0.0f, 0.0f};
    float distance   = 3.0f;
    float yaw        = 0.0f;
    float pitch      = 0.5f;

    ProjectionMode projection = ProjectionMode::Perspective;
    float orthoScale = 1.0f;
    float fovYDeg    = 60.0f;

    // ── Per-frame update (animation) ────────────────────────────────────

    void update(float dt) {
        if (!m_anim.active) return;

        m_anim.t += dt / m_anim.duration;
        float t = bx::clamp(m_anim.t, 0.0f, 1.0f);
        float s = t * t * (3.0f - 2.0f * t);  // smoothstep

        for (int i = 0; i < 3; ++i)
            target[i] = bx::lerp(m_anim.startTarget[i], m_anim.endTarget[i], s);

        distance   = bx::lerp(m_anim.startDistance,   m_anim.endDistance,   s);
        yaw        = lerpAngle(m_anim.startYaw,        m_anim.endYaw,        s);
        pitch      = bx::lerp(m_anim.startPitch,       m_anim.endPitch,      s);
        orthoScale = bx::lerp(m_anim.startOrthoScale,  m_anim.endOrthoScale, s);

        if (t >= 1.0f)
            m_anim.active = false;
    }

    bool isAnimating() const { return m_anim.active; }

    // ── Zoom-to / fit-all ───────────────────────────────────────────────

    void zoomTo(const float* center, float radius) {
        beginAnim();
        for (int i = 0; i < 3; ++i)
            m_anim.endTarget[i] = center[i];

        if (projection == ProjectionMode::Perspective) {
            float fitDist = radius / sinf(bx::toRad(fovYDeg) * 0.5f);
            m_anim.endDistance = fitDist * 1.2f;
            m_anim.endOrthoScale = m_anim.endDistance * tanf(bx::toRad(fovYDeg) * 0.5f);
        } else {
            m_anim.endOrthoScale = radius * 1.2f;
            m_anim.endDistance = m_anim.endOrthoScale / tanf(bx::toRad(fovYDeg) * 0.5f);
        }
        m_anim.endYaw   = yaw;
        m_anim.endPitch = pitch;
        startAnim();
    }

    // ── View presets ────────────────────────────────────────────────────

    void setViewPreset(ViewPreset p) {
        float endYaw = 0.0f, endPitch = 0.0f;

        switch (p) {
            case ViewPreset::Front:     endYaw = -bx::kPiHalf; endPitch = 0.0f; break;
            case ViewPreset::Back:      endYaw =  bx::kPiHalf; endPitch = 0.0f; break;
            case ViewPreset::Right:     endYaw =  0.0f;        endPitch = 0.0f; break;
            case ViewPreset::Left:      endYaw =  bx::kPi;     endPitch = 0.0f; break;
            case ViewPreset::Top:       endYaw = -bx::kPiHalf; endPitch =  bx::kPiHalf - 0.001f; break;
            case ViewPreset::Bottom:    endYaw = -bx::kPiHalf; endPitch = -bx::kPiHalf + 0.001f; break;
            case ViewPreset::Isometric: endYaw = bx::toRad(45.0f); endPitch = bx::toRad(30.0f); break;
            case ViewPreset::Free:      return;
        }

        beginAnim();
        m_anim.endYaw   = endYaw;
        m_anim.endPitch = endPitch;
        // keep target and distance unchanged
        startAnim();
    }

    // ── Projection switching ────────────────────────────────────────────

    void setProjection(ProjectionMode mode) {
        if (mode == projection) return;
        if (mode == ProjectionMode::Orthographic) {
            orthoScale = distance * tanf(bx::toRad(fovYDeg) * 0.5f);
        } else {
            distance = orthoScale / tanf(bx::toRad(fovYDeg) * 0.5f);
        }
        projection = mode;
    }

    void toggleProjection() {
        setProjection(projection == ProjectionMode::Perspective
                      ? ProjectionMode::Orthographic
                      : ProjectionMode::Perspective);
    }

    // ── Input handling ──────────────────────────────────────────────────

    void orbit(float dx, float dy) {
        constexpr float speed = 0.01f;
        yaw   += dx * speed;
        pitch += dy * speed;
        constexpr float limit = bx::kPiHalf - 0.01f;
        pitch = bx::clamp(pitch, -limit, limit);
    }

    void pan(float dx, float dy) {
        float right[3], up[3];
        getRightUp(right, up);

        float speed;
        if (projection == ProjectionMode::Orthographic)
            speed = orthoScale * 0.002f;
        else
            speed = distance * 0.001f;

        for (int i = 0; i < 3; ++i) {
            target[i] -= right[i] * dx * speed;
            target[i] += up[i]    * dy * speed;
        }
    }

    void zoom(float delta, float ndcX, float ndcY, float aspect) {
        if (projection == ProjectionMode::Orthographic) {
            constexpr float speed = 0.1f;
            float oldScale = orthoScale;
            orthoScale *= (1.0f - delta * speed);
            if (orthoScale < 0.001f) orthoScale = 0.001f;

            // zoom towards cursor
            float right[3], up[3];
            getRightUp(right, up);
            float halfH = oldScale;
            float halfW = halfH * aspect;
            float cursor[3];
            for (int i = 0; i < 3; ++i)
                cursor[i] = target[i] + right[i] * ndcX * halfW
                                       + up[i]    * ndcY * halfH;
            float factor = 1.0f - orthoScale / oldScale;
            for (int i = 0; i < 3; ++i)
                target[i] += factor * (cursor[i] - target[i]);
        } else {
            float right[3], up[3];
            getRightUp(right, up);

            float halfH = distance * tanf(bx::toRad(fovYDeg) * 0.5f);
            float halfW = halfH * aspect;
            float cursor[3];
            for (int i = 0; i < 3; ++i)
                cursor[i] = target[i] + right[i] * ndcX * halfW
                                       + up[i]    * ndcY * halfH;

            float oldDist = distance;
            constexpr float speed = 0.1f;
            distance *= (1.0f - delta * speed);
            if (distance < 0.01f) distance = 0.01f;

            float factor = 1.0f - distance / oldDist;
            for (int i = 0; i < 3; ++i)
                target[i] += factor * (cursor[i] - target[i]);
        }
    }

    // ── Matrix builders ─────────────────────────────────────────────────

    void getViewMatrix(float* view) const {
        bx::Vec3 eye = computeEye();
        bx::Vec3 at(target[0], target[1], target[2]);
        bx::Vec3 upVec = computeUp();
        bx::mtxLookAt(view, eye, at, upVec);
    }

    void getProjMatrix(float* proj, float aspect) const {
        if (projection == ProjectionMode::Orthographic) {
            float s = orthoScale;
            float nearPlane = -distance * 20.0f;
            float farPlane  =  distance * 20.0f;
            bx::mtxOrtho(proj,
                -s * aspect, s * aspect,
                -s, s,
                nearPlane, farPlane,
                0.0f, bgfx::getCaps()->homogeneousDepth);
        } else {
            float nearPlane = std::max(distance * 0.001f, 0.001f);
            float farPlane  = std::max(distance * 20.0f, 100.0f);
            bx::mtxProj(proj, fovYDeg, aspect, nearPlane, farPlane,
                         bgfx::getCaps()->homogeneousDepth);
        }
    }

private:
    struct Anim {
        bool  active = false;
        float t = 0.0f;
        float duration = 0.4f;
        float startTarget[3] = {};
        float endTarget[3]   = {};
        float startDistance   = 0.0f;
        float endDistance     = 0.0f;
        float startYaw       = 0.0f;
        float endYaw         = 0.0f;
        float startPitch     = 0.0f;
        float endPitch       = 0.0f;
        float startOrthoScale = 1.0f;
        float endOrthoScale   = 1.0f;
    } m_anim;

    void beginAnim() {
        m_anim.startTarget[0] = target[0];
        m_anim.startTarget[1] = target[1];
        m_anim.startTarget[2] = target[2];
        m_anim.startDistance   = distance;
        m_anim.startYaw        = yaw;
        m_anim.startPitch      = pitch;
        m_anim.startOrthoScale = orthoScale;

        m_anim.endTarget[0] = target[0];
        m_anim.endTarget[1] = target[1];
        m_anim.endTarget[2] = target[2];
        m_anim.endDistance   = distance;
        m_anim.endYaw        = yaw;
        m_anim.endPitch      = pitch;
        m_anim.endOrthoScale = orthoScale;
    }

    void startAnim() {
        m_anim.t = 0.0f;
        m_anim.active = true;
    }

    static float lerpAngle(float a, float b, float t) {
        float diff = b - a;
        while (diff >  bx::kPi) diff -= 2.0f * bx::kPi;
        while (diff < -bx::kPi) diff += 2.0f * bx::kPi;
        return a + diff * t;
    }

    bx::Vec3 computeEye() const {
        return {
            target[0] + distance * cosf(pitch) * cosf(yaw),
            target[1] + distance * cosf(pitch) * sinf(yaw),
            target[2] + distance * sinf(pitch),
        };
    }

    bx::Vec3 computeUp() const {
        // For extreme top/bottom views, the standard Z-up degenerates.
        // Use a tilted up vector derived from the pitch.
        return {
            -sinf(pitch) * cosf(yaw),
            -sinf(pitch) * sinf(yaw),
             cosf(pitch),
        };
    }

    void getRightUp(float* right, float* up) const {
        float view[16];
        getViewMatrix(view);
        right[0] = view[0]; right[1] = view[4]; right[2] = view[8];
        up[0]    = view[1]; up[1]    = view[5]; up[2]    = view[9];
    }
};
