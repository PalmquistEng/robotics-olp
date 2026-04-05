#pragma once

#include <QMouseEvent>
#include <QWindow>
#include <bgfx/bgfx.h>
#include "camera.h"

class QtBgfxWindow : public QWindow {
public:
    QtBgfxWindow();
    ~QtBgfxWindow();

protected:
    void exposeEvent(QExposeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    bool m_initialized = false;
    bgfx::VertexBufferHandle m_vbh = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_ibh = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_program = BGFX_INVALID_HANDLE;

    Camera m_camera;
    QPoint m_lastMouse;
};
