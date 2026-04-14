#pragma once

#include <QMouseEvent>
#include <QTimer>
#include <QWindow>
#include <bgfx/bgfx.h>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "core/camera.h"
#include "core/mesh.h"
#include "grid.h"
#include "renderer.h"

struct RegisteredMesh {
    Mesh gpu;
    uint32_t meshId = 0;
    float localMin[3] = {};
    float localMax[3] = {};
};

struct SceneInstance {
    uint32_t id       = 0;
    uint32_t meshIdx  = 0;
    float    transform[16];
    bool     visible  = true;
    bool     selected = false;
    bool     hovered  = false;
    bool     ghosted  = false;
};

struct InstanceData {
    float    mtx[16];       // 64 bytes — model matrix (4 vec4s)
    float    idR, idG, idB; // 12 bytes — pre-encoded pick ID as RGB [0..1]
    float    flags;         //  4 bytes — 0=normal, 1=selected, 2=hovered
};  // 80 bytes = 5 vec4s
static_assert(sizeof(InstanceData) == 80, "InstanceData must be 80 bytes (5 vec4s)");

class Viewport : public QWindow {
public:
    Viewport();
    ~Viewport();

    void loadMesh(std::vector<float> vertices,
                  std::vector<float> normals,
                  std::vector<uint32_t> indices);

    // Batch scene build (full rebuild)
    void beginScene();
    void registerMesh(uint32_t meshId,
                      std::vector<float> vertices,
                      std::vector<float> normals,
                      std::vector<uint32_t> indices,
                      std::vector<float> edgeVertices = {});
    void addInstance(uint32_t instanceId, uint32_t meshId,
                     const std::vector<float>& transform);
    void endScene();

    // Runtime mutation (no rebuild)
    void addInstanceRuntime(uint32_t instanceId, uint32_t meshId,
                            const std::vector<float>& transform);
    void removeInstance(uint32_t instanceId);
    void updateInstanceTransform(uint32_t instanceId,
                                 const std::vector<float>& transform);
    void setVisibility(uint32_t instanceId, bool visible);
    void setGhosted(uint32_t instanceId, bool ghosted);
    void setGhostedIds(const std::vector<uint32_t>& ids);

    void fitAll();
    void recomputeSceneBounds();
    void shutdown();

    // View interactions
    void setViewPreset(int preset);       // 0=Free,1=Front,...,7=Isometric
    void setProjectionMode(bool ortho);
    void toggleProjection();
    bool isOrthographic() const { return m_camera.projection == ProjectionMode::Orthographic; }

    // Selection (multi-select)
    const std::unordered_set<uint32_t>& selectedIds() const { return m_selectedIds; }
    void setSelectedIds(const std::vector<uint32_t>& ids);
    void clearSelection();

    // Hover (Python-driven)
    int  hoveredId()  const { return m_hoveredId; }
    void setHoveredId(int instanceId);

    // Event callbacks (C++ → Python bridge)
    using HoverCallback     = std::function<void(int)>;
    using SelectionCallback = std::function<void(const std::vector<uint32_t>&)>;
    void setHoverCallback(HoverCallback cb)         { m_onHoverChanged = std::move(cb); }
    void setSelectionCallback(SelectionCallback cb)  { m_onSelectionChanged = std::move(cb); }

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
    void uploadPendingScene();
    void computeSceneBoundsFromPending();
    void emitSelectionChanged();
    void rebuildInstanceCache();
    void markInstancesDirty() { m_instancesDirty = true; }
    void setHoveredIdInternal(int newId);
    void syncSelectionFlags();

    bool     m_initialized  = false;
    bool     m_shuttingDown = false;
    QTimer*  m_timer        = nullptr;
    Renderer m_renderer;
    Camera   m_camera;
    Grid     m_grid;

    // Non-instanced programs (demo cubes / grid)
    bgfx::ProgramHandle      m_program      = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_edgeProgram  = BGFX_INVALID_HANDLE;

    // Instanced programs (scene rendering)
    bgfx::ProgramHandle      m_meshInstProgram = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_pickInstProgram = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_maskInstProgram = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle      m_edgeInstProgram = BGFX_INVALID_HANDLE;

    // FXAA post-process
    bgfx::ProgramHandle      m_fxaaProgram  = BGFX_INVALID_HANDLE;

    bgfx::VertexBufferHandle m_cubeVbh      = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  m_cubeIbh      = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_screenVbh    = BGFX_INVALID_HANDLE;

    // ── Scene ──
    std::vector<RegisteredMesh> m_meshes;
    std::vector<SceneInstance>  m_instances;
    std::unordered_map<uint32_t, size_t> m_meshIdToIdx;
    std::unordered_map<uint32_t, size_t> m_instanceIdToIdx;
    float m_sceneCenter[3] = {0, 0, 0};
    float m_sceneRadius    = 1.0f;

    struct PendingMesh {
        uint32_t              meshId;
        std::vector<float>    vertices;
        std::vector<float>    normals;
        std::vector<uint32_t> indices;
        std::vector<float>    edgeVertices;
        float localMin[3];
        float localMax[3];
    };
    struct PendingInstance {
        uint32_t id;
        uint32_t meshId;
        float    transform[16];
    };
    struct PendingScene {
        std::vector<PendingMesh>     meshes;
        std::vector<PendingInstance>  instances;
        std::unordered_map<uint32_t, size_t> meshIdToIdx;
        bool ready = false;
    };
    PendingScene m_pendingScene;

    // ── Scene FBO (render-to-texture for FXAA) ──
    bgfx::FrameBufferHandle m_sceneFbo = BGFX_INVALID_HANDLE;

    // ── Pick / hover / selection ──
    bgfx::FrameBufferHandle m_pickFbo  = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle m_maskFbo  = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle     m_blitTex  = BGFX_INVALID_HANDLE;
    uint16_t m_pickW = 0;
    uint16_t m_pickH = 0;

    bgfx::UniformHandle m_uIdColor       = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTint          = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTintBase      = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTintSel       = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTintHov       = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTintGhost     = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineSel    = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineHov    = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uOutlineParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_sMaskTex       = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uTexelSize     = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_sTexColor      = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle m_uEdgeColor    = BGFX_INVALID_HANDLE;

    uint8_t  m_hoverData[4]   = {};
    uint32_t m_hoverReadFrame = 0;
    QPoint   m_hoverReadPos;
    int      m_hoveredId  = -1;
    std::unordered_set<uint32_t> m_selectedIds;

    QPoint m_mousePos;
    QPoint m_pressPos;
    QPoint m_lastMouse;
    float  m_time = 0.0f;

    // ── Instance buffer cache ──
    struct CachedBatch {
        uint32_t meshIdx = 0;
        std::vector<InstanceData> allData;
        std::vector<InstanceData> maskData;
    };
    std::vector<CachedBatch> m_cachedBatches;
    bool m_instancesDirty   = true;
    bool m_hasMaskInstances = false;

    // Event callbacks
    HoverCallback     m_onHoverChanged;
    SelectionCallback m_onSelectionChanged;
};
