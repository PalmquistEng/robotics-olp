#pragma once

#include <cmath>
#include <bx/bx.h>
#include <bx/math.h>

class Camera {
public:
    float target[3] = {0.0f, 0.0f, 0.0f};
    float distance   = 3.0f;
    float yaw        = 0.0f;
    float pitch      = 0.0f;

    void orbit(float dx, float dy) {
        constexpr float speed = 0.01f;
        yaw   += dx * speed;
        pitch += dy * speed;

        constexpr float limit = bx::kPiHalf - 0.01f;
        pitch = bx::clamp(pitch, -limit, limit);
    }

    void zoom(float delta, float ndcX, float ndcY, float fovYDeg, float aspect) {
        float right[3], up[3];
        getRightUp(right, up);

        const float halfH = distance * tanf(bx::toRad(fovYDeg) * 0.5f);
        const float halfW = halfH * aspect;

        // World-space point under cursor at the target's depth
        float cursor[3];
        for (int i = 0; i < 3; ++i)
            cursor[i] = target[i] + right[i] * ndcX * halfW
                                   + up[i]    * ndcY * halfH;

        const float oldDist = distance;
        constexpr float speed = 0.1f;
        distance *= (1.0f - delta * speed);
        if (distance < 0.1f) distance = 0.1f;

        // Slide pivot so the cursor point stays fixed on screen
        const float factor = 1.0f - distance / oldDist;
        for (int i = 0; i < 3; ++i)
            target[i] += factor * (cursor[i] - target[i]);
    }

    void pan(float dx, float dy) {
        float right[3], up[3];
        getRightUp(right, up);

        const float speed = distance * 0.001f;
        for (int i = 0; i < 3; ++i) {
            target[i] -= right[i] * dx * speed;
            target[i] += up[i]    * dy * speed;
        }
    }

    void getViewMatrix(float* view) const {
        bx::Vec3 eye = computeEye();
        bx::Vec3 at(target[0], target[1], target[2]);
        bx::mtxLookAt(view, eye, at);
    }

private:
    bx::Vec3 computeEye() const {
        return {
            target[0] + distance * cosf(pitch) * sinf(yaw),
            target[1] + distance * sinf(pitch),
            target[2] + distance * cosf(pitch) * cosf(yaw),
        };
    }

    void getRightUp(float* right, float* up) const {
        float view[16];
        getViewMatrix(view);

        right[0] = view[0]; right[1] = view[4]; right[2] = view[8];
        up[0]    = view[1]; up[1]    = view[5]; up[2]    = view[9];
    }
};
