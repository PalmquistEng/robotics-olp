#pragma once

#include <QMouseEvent>
#include <QWindow>
#include <bgfx/bgfx.h>
#include "core/camera.h"
#include "grid.h"
#include "renderer.h"

class Viewport : public QWindow {
public:
    Viewport();
    ~Viewport();

protected:
    void exposeEvent(QExposeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    bool m_initialized = false;
    Renderer m_renderer;
    Camera m_camera;
    Grid m_grid;

    bgfx::ProgramHandle      m_program  = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_cubeVbh  = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_cubeIbh  = BGFX_INVALID_HANDLE;

    float m_time = 0.0f;
    QPoint m_lastMouse;
};
