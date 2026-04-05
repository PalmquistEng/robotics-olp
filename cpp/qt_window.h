#pragma once

#include <QWindow>
#include <bgfx/bgfx.h>

class QtBgfxWindow : public QWindow {
public:
    QtBgfxWindow();
    ~QtBgfxWindow();

protected:
    void exposeEvent(QExposeEvent* event) override;

private:
    bool m_initialized = false;
    bgfx::VertexBufferHandle m_vbh = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_ibh = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_program = BGFX_INVALID_HANDLE;
};
