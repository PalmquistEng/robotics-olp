#pragma once

#include <QMouseEvent>
#include <QTimer>
#include <QWindow>
#include <bgfx/bgfx.h>
#include <vector>
#include "core/camera.h"
#include "core/mesh.h"
#include "grid.h"
#include "renderer.h"

class Viewport : public QWindow {
public:
    Viewport();
    ~Viewport();

    void loadMesh(std::vector<float> vertices,
                  std::vector<float> normals,
                  std::vector<uint32_t> indices);

    void fitAll();
    void shutdown();

    void setShaderDir(const std::string& dir) { m_renderer.setShaderDir(dir); }

protected:
    void exposeEvent(QExposeEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    void recreateFBOs(uint16_t w, uint16_t h);
    void uploadPendingMesh();

    bool m_initialized = false;
    QTimer*  m_timer    = nullptr;
    Renderer m_renderer;
    Camera m_camera;
    Grid m_grid;

    bgfx::ProgramHandle      m_program      = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_pickProgram  = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_edgeProgram  = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_meshProgram  = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_cubeVbh      = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_cubeIbh      = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_screenVbh    = BGFX_INVALID_HANDLE;

    Mesh m_mesh;
    float m_meshCenter[3] = {0, 0, 0};
    float m_meshRadius    = 1.0f;
    bool  m_shuttingDown  = false;

    struct PendingMesh {
        std::vector<float>    vertices;
        std::vector<float>    normals;
        std::vector<uint32_t> indices;
        bool ready = false;
    };
    PendingMesh m_pendingMesh;

    bgfx::FrameBufferHandle m_pickFbo  = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle m_maskFbo  = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle     m_blitTex  = BGFX_INVALID_HANDLE;
    uint16_t m_pickW = 0;
    uint16_t m_pickH = 0;

    bgfx::UniformHandle m_uIdColor       = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTint          = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineSel    = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineHov    = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_sMaskTex       = BGFX_INVALID_HANDLE;

    uint8_t  m_hoverData[4] = {};
    uint32_t m_hoverReadFrame = 0;
    int      m_hoveredId  = -1;
    int      m_selectedId = -1;

    QPoint m_mousePos;
    QPoint m_pressPos;
    QPoint m_lastMouse;
    float  m_time = 0.0f;
};
