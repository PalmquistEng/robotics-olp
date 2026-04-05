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
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    bool m_initialized = false;
    Renderer m_renderer;
    Camera m_camera;
    Grid m_grid;

    bgfx::ProgramHandle      m_program     = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_pickProgram = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_cubeVbh     = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_cubeIbh     = BGFX_INVALID_HANDLE;

    bgfx::FrameBufferHandle m_pickFbo  = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle     m_blitTex  = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle     m_uIdColor = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle     m_uTint    = BGFX_INVALID_HANDLE;

    uint8_t  m_pickData[4] = {};
    uint32_t m_pickReadFrame = 0;
    bool     m_pickPending = false;
    QPoint   m_pickCoords;
    QPoint   m_pressPos;
    int      m_selectedId = -1;

    float m_time = 0.0f;
    QPoint m_lastMouse;
};
