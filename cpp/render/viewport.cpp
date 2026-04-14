#include "viewport.h"
#include "core/vertex.h"
#include "core/mesh.h"

#include <QTimer>
#include <bgfx/bgfx.h>
#include <bx/math.h>
#include <cstdio>
#include <cstring>
#include <algorithm>

static constexpr int NUM_CUBES = 5;

static PosColorVertex s_cubeVertices[] = {
    {-1, -1, -1, 0xff0000ff}, { 1, -1, -1, 0xff0000ff},
    { 1,  1, -1, 0xff0000ff}, {-1,  1, -1, 0xff0000ff},
    {-1, -1,  1, 0xff00ff00}, { 1, -1,  1, 0xff00ff00},
    { 1,  1,  1, 0xff00ff00}, {-1,  1,  1, 0xff00ff00},
};

static const uint16_t s_cubeIndices[] = {
    0,3,2, 2,1,0,  4,5,6, 6,7,4,
    0,1,5, 5,4,0,  2,3,7, 7,6,2,
    1,2,6, 6,5,1,  3,0,4, 4,7,3,
};

namespace {
    struct ScreenVertex {
        float x, y, z;
        static bgfx::VertexLayout layout;
        static void init() {
            layout.begin()
                .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
                .end();
        }
    };
    bgfx::VertexLayout ScreenVertex::layout;
}

bgfx::VertexLayout PosColorVertex::layout;
bgfx::VertexLayout MeshVertex::layout;
bgfx::VertexLayout EdgeVertex::layout;

// ── helpers ────────────────────────────────────────────────────────────

static void transformPoint(const float* m, float lx, float ly, float lz,
                           float& wx, float& wy, float& wz) {
    wx = lx*m[0] + ly*m[4] + lz*m[8]  + m[12];
    wy = lx*m[1] + ly*m[5] + lz*m[9]  + m[13];
    wz = lx*m[2] + ly*m[6] + lz*m[10] + m[14];
}

static void expandBounds(float* mn, float* mx, float x, float y, float z) {
    if (x < mn[0]) mn[0] = x; if (x > mx[0]) mx[0] = x;
    if (y < mn[1]) mn[1] = y; if (y > mx[1]) mx[1] = y;
    if (z < mn[2]) mn[2] = z; if (z > mx[2]) mx[2] = z;
}

// ── constructor / destructor ───────────────────────────────────────────

Viewport::Viewport() {
    m_timer = new QTimer(this);
    connect(m_timer, &QTimer::timeout, [this]() {
        if (!m_initialized || m_shuttingDown) return;

        if (m_pendingScene.ready)
            uploadPendingScene();

        constexpr float dt = 1.0f / 60.0f;
        m_camera.update(dt);

        float view[16], proj[16];
        m_camera.getViewMatrix(view);
        float aspect = float(width()) / float(height());
        m_camera.getProjMatrix(proj, aspect);

        bool useFxaa = bgfx::isValid(m_fxaaProgram) && bgfx::isValid(m_sceneFbo);

        // === View 0: Scene → scene FBO (or backbuffer as fallback) ===
        if (useFxaa)
            bgfx::setViewFrameBuffer(0, m_sceneFbo);
        bgfx::setViewClear(0, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x303030ff, 1.0f, 0);
        bgfx::setViewRect(0, 0, 0, width(), height());
        bgfx::setViewTransform(0, view, proj);
        bgfx::touch(0);
        m_grid.submit(0, m_uTint);

        constexpr uint64_t meshState =
            BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A | BGFX_STATE_WRITE_Z
            | BGFX_STATE_DEPTH_TEST_LESS | BGFX_STATE_CULL_CCW;
        constexpr uint64_t pickState =
            BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_Z
            | BGFX_STATE_DEPTH_TEST_LESS | BGFX_STATE_CULL_CCW;

        if (!m_instances.empty()) {
            if (m_instancesDirty)
                rebuildInstanceCache();

            // ── Set tint uniforms (constant across frame) ──
            float tintBase[4]  = {0.7f,  0.75f, 0.8f,  1.0f};
            float tintSel[4]   = {0.45f, 0.65f, 1.0f,  1.0f};
            float tintHov[4]   = {0.82f, 0.85f, 0.90f, 1.0f};
            float tintGhost[4] = {0.85f, 0.85f, 0.87f, 1.0f};
            bgfx::setUniform(m_uTintBase,  tintBase);
            bgfx::setUniform(m_uTintSel,   tintSel);
            bgfx::setUniform(m_uTintHov,   tintHov);
            bgfx::setUniform(m_uTintGhost, tintGhost);

            // === View 1: Pick pass setup ===
            bgfx::setViewFrameBuffer(1, m_pickFbo);
            bgfx::setViewRect(1, 0, 0, m_pickW, m_pickH);
            bgfx::setViewClear(1, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);
            bgfx::setViewTransform(1, view, proj);

            // === View 3: Mask pass setup ===
            bgfx::setViewFrameBuffer(3, m_maskFbo);
            bgfx::setViewRect(3, 0, 0, m_pickW, m_pickH);
            bgfx::setViewClear(3, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);
            bgfx::setViewTransform(3, view, proj);

            bool hasEdgeProgram = bgfx::isValid(m_edgeInstProgram);

            // ── Pass 1: mesh triangles + pick + mask (builds complete depth buffer) ──
            for (auto& batch : m_cachedBatches) {
                auto& mesh = m_meshes[batch.meshIdx];
                uint32_t count = (uint32_t)batch.allData.size();
                if (count == 0) continue;

                bgfx::InstanceDataBuffer idb;
                bgfx::allocInstanceDataBuffer(&idb, count, sizeof(InstanceData));
                std::memcpy(idb.data, batch.allData.data(), count * sizeof(InstanceData));

                // View 0: Beauty (mesh triangles)
                bgfx::setVertexBuffer(0, mesh.gpu.vbh);
                bgfx::setIndexBuffer(mesh.gpu.ibh);
                bgfx::setInstanceDataBuffer(&idb);
                bgfx::setState(meshState);
                bgfx::submit(0, m_meshInstProgram);

                // View 1: Pick
                bgfx::setVertexBuffer(0, mesh.gpu.vbh);
                bgfx::setIndexBuffer(mesh.gpu.ibh);
                bgfx::setInstanceDataBuffer(&idb);
                bgfx::setState(pickState);
                bgfx::submit(1, m_pickInstProgram);

                // View 3: Mask (only selected/hovered)
                if (!batch.maskData.empty()) {
                    uint32_t maskCount = (uint32_t)batch.maskData.size();
                    bgfx::InstanceDataBuffer maskIdb;
                    bgfx::allocInstanceDataBuffer(&maskIdb, maskCount, sizeof(InstanceData));
                    std::memcpy(maskIdb.data, batch.maskData.data(), maskCount * sizeof(InstanceData));

                    bgfx::setVertexBuffer(0, mesh.gpu.vbh);
                    bgfx::setIndexBuffer(mesh.gpu.ibh);
                    bgfx::setInstanceDataBuffer(&maskIdb);
                    bgfx::setState(pickState);
                    bgfx::submit(3, m_maskInstProgram);
                }
            }

            // ── Pass 2: edge lines (depth buffer is complete — edges are properly occluded) ──
            if (hasEdgeProgram) {
                constexpr uint64_t edgeState =
                    BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A
                    | BGFX_STATE_DEPTH_TEST_LEQUAL | BGFX_STATE_PT_LINES;

                float edgeColor[4] = {0.15f, 0.15f, 0.15f, 1.0f};
                bgfx::setUniform(m_uEdgeColor, edgeColor);

                for (auto& batch : m_cachedBatches) {
                    auto& mesh = m_meshes[batch.meshIdx];
                    uint32_t count = (uint32_t)batch.allData.size();
                    if (count == 0 || mesh.gpu.numEdgeVerts < 2) continue;

                    bgfx::InstanceDataBuffer idb;
                    bgfx::allocInstanceDataBuffer(&idb, count, sizeof(InstanceData));
                    std::memcpy(idb.data, batch.allData.data(), count * sizeof(InstanceData));

                    bgfx::setVertexBuffer(0, mesh.gpu.edgeVbh);
                    bgfx::setInstanceDataBuffer(&idb);
                    bgfx::setState(edgeState);
                    bgfx::submit(0, m_edgeInstProgram);
                }
            }

            // === View 2: Hover readback ===
            if (m_hoverReadFrame == 0) {
                uint16_t px = (uint16_t)std::clamp(m_mousePos.x(), 0, (int)m_pickW  - 1);
                uint16_t py = (uint16_t)std::clamp(m_mousePos.y(), 0, (int)m_pickH - 1);
                bgfx::blit(2, m_blitTex, 0, 0, bgfx::getTexture(m_pickFbo, 0), px, py, 1, 1);
                m_hoverReadFrame = bgfx::readTexture(m_blitTex, m_hoverData);
                m_hoverReadPos = m_mousePos;
            }

            // === View 4: Edge outline → scene FBO ===
            if (m_hasMaskInstances) {
                if (useFxaa)
                    bgfx::setViewFrameBuffer(4, m_sceneFbo);
                bgfx::setViewRect(4, 0, 0, width(), height());

                float selColor[4] = {0.4f, 0.7f, 1.0f, 1.0f};
                float hovColor[4] = {1.0f, 0.8f, 0.2f, 1.0f};
                float params[4]   = {2.0f, 0.0f, 0.0f, 0.0f};
                bgfx::setUniform(m_uOutlineSel, selColor);
                bgfx::setUniform(m_uOutlineHov, hovColor);
                bgfx::setUniform(m_uOutlineParams, params);

                bgfx::setTexture(0, m_sMaskTex, bgfx::getTexture(m_maskFbo, 0));
                bgfx::setVertexBuffer(0, m_screenVbh);
                bgfx::setState(0
                    | BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A
                    | BGFX_STATE_BLEND_FUNC(BGFX_STATE_BLEND_SRC_ALPHA,
                                            BGFX_STATE_BLEND_INV_SRC_ALPHA));
                bgfx::submit(4, m_edgeProgram);
            }
        } else {
            // ── Demo cubes (empty scene) ──
            m_time += 0.01f;
            float cubeTransforms[NUM_CUBES][16];
            for (int i = 0; i < NUM_CUBES; ++i) {
                float rot[16], trans[16];
                bx::mtxRotateZ(rot, m_time * (1.0f + i * 0.2f));
                bx::mtxTranslate(trans, i * 3.0f - 6.0f, 0.0f, 1.0f);
                bx::mtxMul(cubeTransforms[i], rot, trans);
            }
            for (int i = 0; i < NUM_CUBES; ++i) {
                float tint[4] = {1, 1, 1, 1};
                bgfx::setUniform(m_uTint, tint);
                bgfx::setTransform(cubeTransforms[i]);
                bgfx::setVertexBuffer(0, m_cubeVbh);
                bgfx::setIndexBuffer(m_cubeIbh);
                bgfx::setState(meshState);
                bgfx::submit(0, m_program);
            }
        }

        // === View 5: FXAA → backbuffer ===
        if (useFxaa) {
            bgfx::setViewFrameBuffer(5, BGFX_INVALID_HANDLE);
            bgfx::setViewRect(5, 0, 0, width(), height());

            float texel[4] = {
                1.0f / float(width()),
                1.0f / float(height()),
                0.0f, 0.0f
            };
            bgfx::setUniform(m_uTexelSize, texel);
            bgfx::setTexture(0, m_sTexColor, bgfx::getTexture(m_sceneFbo, 0));
            bgfx::setState(BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A);
            bgfx::setVertexBuffer(0, m_screenVbh);
            bgfx::submit(5, m_fxaaProgram);
        }

        uint32_t currentFrame = bgfx::frame();

        if (!m_instances.empty() && m_hoverReadFrame > 0 && currentFrame >= m_hoverReadFrame) {
            uint32_t id = m_hoverData[0]
                        | (uint32_t(m_hoverData[1]) << 8)
                        | (uint32_t(m_hoverData[2]) << 16);
            int newHover = (id > 0) ? (int)id : -1;
            if (newHover != m_hoveredId) {
                setHoveredIdInternal(newHover);
                if (m_onHoverChanged) m_onHoverChanged(m_hoveredId);
            }
            m_hoverReadFrame = 0;
        }
    });

    m_timer->start(16);
}

Viewport::~Viewport() {
    shutdown();
}

void Viewport::shutdown() {
    if (!m_initialized || m_shuttingDown) return;
    m_shuttingDown = true;

    if (m_timer) { m_timer->stop(); m_timer = nullptr; }

    for (auto& mesh : m_meshes) mesh.gpu.destroy();
    m_meshes.clear();
    m_instances.clear();
    m_meshIdToIdx.clear();
    m_instanceIdToIdx.clear();

    bgfx::destroy(m_uOutlineParams);
    bgfx::destroy(m_uOutlineHov);
    bgfx::destroy(m_uOutlineSel);
    bgfx::destroy(m_sMaskTex);
    bgfx::destroy(m_uTexelSize);
    bgfx::destroy(m_sTexColor);
    bgfx::destroy(m_uEdgeColor);
    bgfx::destroy(m_uTint);
    bgfx::destroy(m_uTintBase);
    bgfx::destroy(m_uTintSel);
    bgfx::destroy(m_uTintHov);
    bgfx::destroy(m_uTintGhost);
    bgfx::destroy(m_uIdColor);
    bgfx::destroy(m_blitTex);
    bgfx::destroy(m_sceneFbo);
    bgfx::destroy(m_maskFbo);
    bgfx::destroy(m_pickFbo);
    bgfx::destroy(m_fxaaProgram);
    bgfx::destroy(m_edgeProgram);
    bgfx::destroy(m_edgeInstProgram);
    bgfx::destroy(m_maskInstProgram);
    bgfx::destroy(m_pickInstProgram);
    bgfx::destroy(m_meshInstProgram);
    bgfx::destroy(m_program);
    bgfx::destroy(m_screenVbh);
    bgfx::destroy(m_cubeIbh);
    bgfx::destroy(m_cubeVbh);
    m_grid.shutdown();
    m_renderer.shutdown();
    m_initialized = false;
}

// ── Legacy single-mesh API ─────────────────────────────────────────────

void Viewport::loadMesh(std::vector<float> vertices,
                        std::vector<float> normals,
                        std::vector<uint32_t> indices) {
    beginScene();
    registerMesh(1, std::move(vertices), std::move(normals), std::move(indices));
    float identity[16]; bx::mtxIdentity(identity);
    addInstance(1, 1, std::vector<float>(identity, identity + 16));
    endScene();
}

// ── Scene API ──────────────────────────────────────────────────────────

void Viewport::beginScene() {
    m_pendingScene.meshes.clear();
    m_pendingScene.instances.clear();
    m_pendingScene.meshIdToIdx.clear();
    m_pendingScene.ready = false;
}

void Viewport::registerMesh(uint32_t meshId,
                            std::vector<float> vertices,
                            std::vector<float> normals,
                            std::vector<uint32_t> indices,
                            std::vector<float> edgeVertices) {
    PendingMesh pm;
    pm.meshId       = meshId;
    pm.vertices     = std::move(vertices);
    pm.normals      = std::move(normals);
    pm.indices      = std::move(indices);
    pm.edgeVertices = std::move(edgeVertices);

    float mn[3] = { 1e30f,  1e30f,  1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    size_t count = pm.vertices.size() / 3;
    for (size_t i = 0; i < count; ++i) {
        for (int a = 0; a < 3; ++a) {
            float v = pm.vertices[i*3 + a];
            if (v < mn[a]) mn[a] = v;
            if (v > mx[a]) mx[a] = v;
        }
    }
    for (int a = 0; a < 3; ++a) { pm.localMin[a] = mn[a]; pm.localMax[a] = mx[a]; }

    m_pendingScene.meshIdToIdx[meshId] = m_pendingScene.meshes.size();
    m_pendingScene.meshes.push_back(std::move(pm));
}

void Viewport::addInstance(uint32_t instanceId, uint32_t meshId,
                           const std::vector<float>& transform) {
    PendingInstance pi;
    pi.id     = instanceId;
    pi.meshId = meshId;
    if (transform.size() == 16)
        for (int i = 0; i < 16; ++i) pi.transform[i] = transform[i];
    else
        bx::mtxIdentity(pi.transform);
    m_pendingScene.instances.push_back(std::move(pi));
}

void Viewport::endScene() {
    computeSceneBoundsFromPending();
    m_pendingScene.ready = true;
    m_selectedIds.clear();
    m_hoveredId = -1;
    // flags on instances are default (false) after upload
}

// ── Runtime mutation (O(1) via ID map) ─────────────────────────────────

void Viewport::addInstanceRuntime(uint32_t instanceId, uint32_t meshId,
                                  const std::vector<float>& transform) {
    auto meshIt = m_meshIdToIdx.find(meshId);
    if (meshIt == m_meshIdToIdx.end()) return;
    if (m_instanceIdToIdx.count(instanceId)) return;

    SceneInstance inst;
    inst.id      = instanceId;
    inst.meshIdx = (uint32_t)meshIt->second;
    if (transform.size() == 16)
        for (int i = 0; i < 16; ++i) inst.transform[i] = transform[i];
    else
        bx::mtxIdentity(inst.transform);

    m_instanceIdToIdx[instanceId] = m_instances.size();
    m_instances.push_back(inst);
    markInstancesDirty();
}

void Viewport::removeInstance(uint32_t instanceId) {
    auto it = m_instanceIdToIdx.find(instanceId);
    if (it == m_instanceIdToIdx.end()) return;

    size_t idx = it->second;
    size_t last = m_instances.size() - 1;

    if (idx != last) {
        m_instances[idx] = m_instances[last];
        m_instanceIdToIdx[m_instances[idx].id] = idx;
    }
    m_instances.pop_back();
    m_instanceIdToIdx.erase(it);

    m_selectedIds.erase(instanceId);
    if ((int)instanceId == m_hoveredId) m_hoveredId = -1;
    markInstancesDirty();
    // flags on removed instance don't matter — it's gone
}

void Viewport::updateInstanceTransform(uint32_t instanceId,
                                       const std::vector<float>& transform) {
    if (transform.size() != 16) return;
    auto it = m_instanceIdToIdx.find(instanceId);
    if (it == m_instanceIdToIdx.end()) return;
    auto& inst = m_instances[it->second];
    for (int i = 0; i < 16; ++i) inst.transform[i] = transform[i];
    markInstancesDirty();
}

void Viewport::setVisibility(uint32_t instanceId, bool visible) {
    auto it = m_instanceIdToIdx.find(instanceId);
    if (it == m_instanceIdToIdx.end()) return;
    if (m_instances[it->second].visible != visible) {
        m_instances[it->second].visible = visible;
        markInstancesDirty();
    }
}

void Viewport::setGhosted(uint32_t instanceId, bool ghosted) {
    auto it = m_instanceIdToIdx.find(instanceId);
    if (it == m_instanceIdToIdx.end()) return;
    if (m_instances[it->second].ghosted != ghosted) {
        m_instances[it->second].ghosted = ghosted;
        markInstancesDirty();
    }
}

void Viewport::setGhostedIds(const std::vector<uint32_t>& ids) {
    std::unordered_set<uint32_t> ghostSet(ids.begin(), ids.end());
    bool changed = false;
    for (auto& inst : m_instances) {
        bool g = ghostSet.count(inst.id) > 0;
        if (inst.ghosted != g) {
            inst.ghosted = g;
            changed = true;
        }
    }
    if (changed) markInstancesDirty();
}

// ── Selection / hover state ────────────────────────────────────────────

void Viewport::setHoveredIdInternal(int newId) {
    if (newId == m_hoveredId) return;

    if (m_hoveredId > 0) {
        auto it = m_instanceIdToIdx.find((uint32_t)m_hoveredId);
        if (it != m_instanceIdToIdx.end())
            m_instances[it->second].hovered = false;
    }
    m_hoveredId = newId;
    if (m_hoveredId > 0) {
        auto it = m_instanceIdToIdx.find((uint32_t)m_hoveredId);
        if (it != m_instanceIdToIdx.end())
            m_instances[it->second].hovered = true;
    }
    markInstancesDirty();
}

void Viewport::setHoveredId(int instanceId) {
    setHoveredIdInternal(instanceId);
}

void Viewport::syncSelectionFlags() {
    for (auto& inst : m_instances)
        inst.selected = false;
    for (uint32_t sid : m_selectedIds) {
        auto it = m_instanceIdToIdx.find(sid);
        if (it != m_instanceIdToIdx.end())
            m_instances[it->second].selected = true;
    }
    markInstancesDirty();
}

void Viewport::emitSelectionChanged() {
    if (m_onSelectionChanged) {
        std::vector<uint32_t> ids(m_selectedIds.begin(), m_selectedIds.end());
        m_onSelectionChanged(ids);
    }
}

void Viewport::setSelectedIds(const std::vector<uint32_t>& ids) {
    m_selectedIds.clear();
    m_selectedIds.insert(ids.begin(), ids.end());
    syncSelectionFlags();
    emitSelectionChanged();
}

void Viewport::clearSelection() {
    if (m_selectedIds.empty()) return;
    m_selectedIds.clear();
    syncSelectionFlags();
    emitSelectionChanged();
}

// ── Scene bounds ───────────────────────────────────────────────────────

void Viewport::computeSceneBoundsFromPending() {
    float mn[3] = { 1e30f,  1e30f,  1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};

    for (auto& pi : m_pendingScene.instances) {
        auto it = m_pendingScene.meshIdToIdx.find(pi.meshId);
        if (it == m_pendingScene.meshIdToIdx.end()) continue;
        auto& pm = m_pendingScene.meshes[it->second];

        for (int c = 0; c < 8; ++c) {
            float lx = (c & 1) ? pm.localMax[0] : pm.localMin[0];
            float ly = (c & 2) ? pm.localMax[1] : pm.localMin[1];
            float lz = (c & 4) ? pm.localMax[2] : pm.localMin[2];
            float wx, wy, wz;
            transformPoint(pi.transform, lx, ly, lz, wx, wy, wz);
            expandBounds(mn, mx, wx, wy, wz);
        }
    }

    if (mn[0] > mx[0]) return;

    for (int a = 0; a < 3; ++a)
        m_sceneCenter[a] = (mn[a] + mx[a]) * 0.5f;
    float dx = mx[0]-mn[0], dy = mx[1]-mn[1], dz = mx[2]-mn[2];
    m_sceneRadius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
}

void Viewport::recomputeSceneBounds() {
    float mn[3] = { 1e30f,  1e30f,  1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};

    for (auto& inst : m_instances) {
        if (inst.meshIdx >= m_meshes.size()) continue;
        auto& mesh = m_meshes[inst.meshIdx];

        for (int c = 0; c < 8; ++c) {
            float lx = (c & 1) ? mesh.localMax[0] : mesh.localMin[0];
            float ly = (c & 2) ? mesh.localMax[1] : mesh.localMin[1];
            float lz = (c & 4) ? mesh.localMax[2] : mesh.localMin[2];
            float wx, wy, wz;
            transformPoint(inst.transform, lx, ly, lz, wx, wy, wz);
            expandBounds(mn, mx, wx, wy, wz);
        }
    }

    if (mn[0] > mx[0]) return;

    for (int a = 0; a < 3; ++a)
        m_sceneCenter[a] = (mn[a] + mx[a]) * 0.5f;
    float dx = mx[0]-mn[0], dy = mx[1]-mn[1], dz = mx[2]-mn[2];
    m_sceneRadius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
}

// ── Instance buffer cache ──────────────────────────────────────────────

void Viewport::rebuildInstanceCache() {
    m_cachedBatches.clear();
    m_hasMaskInstances = false;

    std::unordered_map<uint32_t, size_t> meshToBatch;

    for (auto& inst : m_instances) {
        if (!inst.visible) continue;

        auto it = meshToBatch.find(inst.meshIdx);
        if (it == meshToBatch.end()) {
            meshToBatch[inst.meshIdx] = m_cachedBatches.size();
            m_cachedBatches.push_back({inst.meshIdx, {}, {}});
            it = meshToBatch.find(inst.meshIdx);
        }
        auto& batch = m_cachedBatches[it->second];

        InstanceData d;
        std::memcpy(d.mtx, inst.transform, 64);
        d.idR = float((inst.id >>  0) & 0xFF) / 255.0f;
        d.idG = float((inst.id >>  8) & 0xFF) / 255.0f;
        d.idB = float((inst.id >> 16) & 0xFF) / 255.0f;
        d.flags = inst.selected ? 1.0f
               : inst.hovered  ? 2.0f
               : inst.ghosted  ? 3.0f
               : 0.0f;

        batch.allData.push_back(d);

        if (inst.selected || inst.hovered) {
            InstanceData md = d;
            md.flags = inst.selected ? 1.0f : 2.0f;
            batch.maskData.push_back(md);
            m_hasMaskInstances = true;
        }
    }

    m_instancesDirty = false;
}

// ── Upload / fit ───────────────────────────────────────────────────────

void Viewport::uploadPendingScene() {
    for (auto& mesh : m_meshes) mesh.gpu.destroy();
    m_meshes.clear();
    m_instances.clear();
    m_meshIdToIdx.clear();
    m_instanceIdToIdx.clear();

    for (auto& pm : m_pendingScene.meshes) {
        size_t vertCount = pm.vertices.size() / 3;
        if (vertCount == 0 || pm.normals.size() / 3 != vertCount)
            continue;

        std::vector<MeshVertex> verts(vertCount);
        for (size_t i = 0; i < vertCount; ++i) {
            verts[i].px = pm.vertices[i*3+0]; verts[i].py = pm.vertices[i*3+1]; verts[i].pz = pm.vertices[i*3+2];
            verts[i].nx = pm.normals [i*3+0]; verts[i].ny = pm.normals [i*3+1]; verts[i].nz = pm.normals [i*3+2];
        }

        RegisteredMesh rm;
        rm.meshId = pm.meshId;
        for (int a = 0; a < 3; ++a) { rm.localMin[a] = pm.localMin[a]; rm.localMax[a] = pm.localMax[a]; }
        rm.gpu.vbh = bgfx::createVertexBuffer(
            bgfx::copy(verts.data(), (uint32_t)(verts.size() * sizeof(MeshVertex))),
            MeshVertex::layout);
        rm.gpu.ibh = bgfx::createIndexBuffer(
            bgfx::copy(pm.indices.data(), (uint32_t)(pm.indices.size() * sizeof(uint32_t))),
            BGFX_BUFFER_INDEX32);
        rm.gpu.numIndices = (uint32_t)pm.indices.size();

        size_t edgeVertCount = pm.edgeVertices.size() / 3;
        if (edgeVertCount >= 2) {
            std::vector<EdgeVertex> everts(edgeVertCount);
            for (size_t i = 0; i < edgeVertCount; ++i) {
                everts[i].px = pm.edgeVertices[i*3+0];
                everts[i].py = pm.edgeVertices[i*3+1];
                everts[i].pz = pm.edgeVertices[i*3+2];
            }
            rm.gpu.edgeVbh = bgfx::createVertexBuffer(
                bgfx::copy(everts.data(), (uint32_t)(everts.size() * sizeof(EdgeVertex))),
                EdgeVertex::layout);
            rm.gpu.numEdgeVerts = (uint32_t)edgeVertCount;
        }

        m_meshIdToIdx[pm.meshId] = m_meshes.size();
        m_meshes.push_back(std::move(rm));
    }

    for (auto& pi : m_pendingScene.instances) {
        auto it = m_meshIdToIdx.find(pi.meshId);
        if (it == m_meshIdToIdx.end()) continue;

        SceneInstance inst;
        inst.id      = pi.id;
        inst.meshIdx = (uint32_t)it->second;
        for (int i = 0; i < 16; ++i) inst.transform[i] = pi.transform[i];
        m_instanceIdToIdx[pi.id] = m_instances.size();
        m_instances.push_back(inst);
    }

    m_pendingScene.meshes.clear();
    m_pendingScene.instances.clear();
    m_pendingScene.meshIdToIdx.clear();
    m_pendingScene.ready = false;

    markInstancesDirty();

    printf("Scene uploaded: %zu meshes, %zu instances (radius %.1f)\n",
           m_meshes.size(), m_instances.size(), m_sceneRadius);
    fflush(stdout);
}

void Viewport::fitAll() {
    if (m_pendingScene.ready || !m_instances.empty())
        m_camera.zoomTo(m_sceneCenter, m_sceneRadius);
}

// ── View interactions ───────────────────────────────────────────────────

void Viewport::setViewPreset(int preset) {
    if (preset < 0 || preset > 7) return;
    m_camera.setViewPreset(static_cast<ViewPreset>(preset));
}

void Viewport::setProjectionMode(bool ortho) {
    m_camera.setProjection(ortho ? ProjectionMode::Orthographic
                                 : ProjectionMode::Perspective);
}

void Viewport::toggleProjection() {
    m_camera.toggleProjection();
}

// ── Qt events ──────────────────────────────────────────────────────────

void Viewport::exposeEvent(QExposeEvent*) {
    if (m_initialized || !isExposed()) return;

    if (!m_renderer.init((void*)winId(), width(), height())) return;

    bgfx::setViewMode(0, bgfx::ViewMode::Sequential);

    m_uTint          = bgfx::createUniform("u_tint",          bgfx::UniformType::Vec4);
    m_uTintBase      = bgfx::createUniform("u_tintBase",      bgfx::UniformType::Vec4);
    m_uTintSel       = bgfx::createUniform("u_tintSel",       bgfx::UniformType::Vec4);
    m_uTintHov       = bgfx::createUniform("u_tintHov",       bgfx::UniformType::Vec4);
    m_uTintGhost     = bgfx::createUniform("u_tintGhost",     bgfx::UniformType::Vec4);
    m_uIdColor       = bgfx::createUniform("u_idColor",       bgfx::UniformType::Vec4);
    m_uOutlineSel    = bgfx::createUniform("u_outlineSel",    bgfx::UniformType::Vec4);
    m_uOutlineHov    = bgfx::createUniform("u_outlineHov",    bgfx::UniformType::Vec4);
    m_uOutlineParams = bgfx::createUniform("u_outlineParams", bgfx::UniformType::Vec4);
    m_sMaskTex       = bgfx::createUniform("s_maskTex",       bgfx::UniformType::Sampler);
    m_uTexelSize     = bgfx::createUniform("u_texelSize",     bgfx::UniformType::Vec4);
    m_sTexColor      = bgfx::createUniform("s_texColor",      bgfx::UniformType::Sampler);
    m_uEdgeColor     = bgfx::createUniform("u_edgeColor",     bgfx::UniformType::Vec4);

    m_program     = m_renderer.loadProgram("vs_simple", "fs_simple");
    m_edgeProgram = m_renderer.loadProgram("vs_grid",   "fs_edge");
    m_fxaaProgram = m_renderer.loadProgram("vs_fxaa",   "fs_fxaa");

    auto gridProgram = m_renderer.loadProgram("vs_grid", "fs_grid");
    if (!bgfx::isValid(m_program) || !bgfx::isValid(gridProgram)) {
        printf("FATAL: core shaders failed to load\n"); fflush(stdout);
        return;
    }

    if (!bgfx::isValid(m_fxaaProgram))
        printf("WARNING: FXAA shader failed to load — anti-aliasing disabled\n");

    m_meshInstProgram = m_renderer.loadProgram("vs_mesh_inst", "fs_mesh_inst");
    m_pickInstProgram = m_renderer.loadProgram("vs_mesh_inst", "fs_pick_inst");
    m_maskInstProgram = m_renderer.loadProgram("vs_mesh_inst", "fs_mask_inst");
    m_edgeInstProgram = m_renderer.loadProgram("vs_edge_inst", "fs_edge_inst");

    if (!bgfx::isValid(m_meshInstProgram) || !bgfx::isValid(m_pickInstProgram)
     || !bgfx::isValid(m_maskInstProgram))
        printf("WARNING: instanced shaders failed to load — scene rendering disabled\n");

    printf("bgfx initialized OK: %dx%d\n", width(), height());
    fflush(stdout);

    MeshVertex::init();
    EdgeVertex::init();

    m_cubeVbh = bgfx::createVertexBuffer(bgfx::copy(s_cubeVertices, sizeof(s_cubeVertices)), PosColorVertex::layout);
    m_cubeIbh = bgfx::createIndexBuffer(bgfx::copy(s_cubeIndices, sizeof(s_cubeIndices)));

    ScreenVertex::init();
    static const ScreenVertex screenVerts[] = {{-1,-1,0},{3,-1,0},{-1,3,0}};
    m_screenVbh = bgfx::createVertexBuffer(bgfx::copy(screenVerts, sizeof(screenVerts)), ScreenVertex::layout);

    m_blitTex = bgfx::createTexture2D(1, 1, false, 1, bgfx::TextureFormat::RGBA8,
        BGFX_TEXTURE_BLIT_DST | BGFX_TEXTURE_READ_BACK | BGFX_SAMPLER_MIN_POINT | BGFX_SAMPLER_MAG_POINT);

    recreateFBOs((uint16_t)width(), (uint16_t)height());
    m_grid.init(gridProgram, m_program);
    m_initialized = true;
}

void Viewport::keyPressEvent(QKeyEvent* event) {
    bool ctrl = event->modifiers() & Qt::ControlModifier;

    switch (event->key()) {
    case Qt::Key_F:       fitAll();          break;
    case Qt::Key_Escape:  clearSelection();  break;
    case Qt::Key_5:       toggleProjection(); break;
    case Qt::Key_1:
        setViewPreset(ctrl ? 2 : 1);  // Ctrl+1=Back, 1=Front
        break;
    case Qt::Key_3:
        setViewPreset(ctrl ? 4 : 3);  // Ctrl+3=Left, 3=Right
        break;
    case Qt::Key_7:
        setViewPreset(ctrl ? 6 : 5);  // Ctrl+7=Bottom, 7=Top
        break;
    case Qt::Key_0:
        setViewPreset(7);  // Isometric
        break;
    default: break;
    }
}

void Viewport::mousePressEvent(QMouseEvent* event) {
    m_lastMouse = event->pos();
    m_pressPos  = event->pos();
}

void Viewport::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        if ((event->pos() - m_pressPos).manhattanLength() < 5) {
            auto prev = m_selectedIds;
            bool toggle = event->modifiers() & (Qt::ControlModifier | Qt::MetaModifier);

            if (m_hoveredId > 0) {
                uint32_t hid = (uint32_t)m_hoveredId;
                if (toggle) {
                    if (m_selectedIds.count(hid))
                        m_selectedIds.erase(hid);
                    else
                        m_selectedIds.insert(hid);
                } else {
                    m_selectedIds.clear();
                    m_selectedIds.insert(hid);
                }
            } else {
                if (!toggle)
                    m_selectedIds.clear();
            }

            if (m_selectedIds != prev) {
                syncSelectionFlags();
                emitSelectionChanged();
            }
        }
    }
}

void Viewport::mouseMoveEvent(QMouseEvent* event) {
    m_mousePos = event->pos();
    QPoint delta = event->pos() - m_lastMouse;
    m_lastMouse = event->pos();
    if (event->buttons() & Qt::LeftButton) {
        m_camera.orbit(delta.x(), delta.y());
    } else if (event->buttons() & Qt::MiddleButton) {
        m_camera.pan(delta.x(), delta.y());
    }
}

void Viewport::wheelEvent(QWheelEvent* event) {
    float ndcX =  2.0f * float(event->position().x()) / float(width())  - 1.0f;
    float ndcY =  1.0f - 2.0f * float(event->position().y()) / float(height());
    m_camera.zoom(event->angleDelta().y() / 120.0f, ndcX, ndcY,
                  float(width()) / float(height()));
}

void Viewport::resizeEvent(QResizeEvent*) {
    if (!m_initialized) return;
    uint16_t w = (uint16_t)width(), h = (uint16_t)height();
    if (w == 0 || h == 0) return;
    bgfx::reset(w, h, BGFX_RESET_VSYNC);
    recreateFBOs(w, h);
}

void Viewport::recreateFBOs(uint16_t w, uint16_t h) {
    if (bgfx::isValid(m_sceneFbo)) bgfx::destroy(m_sceneFbo);
    if (bgfx::isValid(m_pickFbo))  bgfx::destroy(m_pickFbo);
    if (bgfx::isValid(m_maskFbo))  bgfx::destroy(m_maskFbo);
    m_pickW = w; m_pickH = h; m_hoverReadFrame = 0;

    auto makeRGBA  = [&]() { return bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::RGBA8,  BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP); };
    auto makeDepth = [&]() { return bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::D24S8,  BGFX_TEXTURE_RT_WRITE_ONLY); };

    // Scene FBO: BGRA8 color (sampled by FXAA) + depth
    auto makeSceneColor = [&]() { return bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::BGRA8, BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP); };
    bgfx::TextureHandle sceneTex[2] = { makeSceneColor(), makeDepth() };
    m_sceneFbo = bgfx::createFrameBuffer(2, sceneTex, true);

    bgfx::TextureHandle pickTex[2] = { makeRGBA(), makeDepth() };
    m_pickFbo = bgfx::createFrameBuffer(2, pickTex, true);
    bgfx::TextureHandle maskTex[2] = { makeRGBA(), makeDepth() };
    m_maskFbo = bgfx::createFrameBuffer(2, maskTex, true);
}
