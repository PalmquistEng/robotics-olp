#include "viewport.h"
#include "core/vertex.h"
#include "core/mesh.h"

#include <QTimer>
#include <bgfx/bgfx.h>
#include <bx/math.h>
#include <cstdio>
#include <algorithm>

static constexpr int NUM_CUBES = 5;

static PosColorVertex s_cubeVertices[] = {
    {-1, -1, -1, 0xff0000ff}, { 1, -1, -1, 0xff0000ff},
    { 1,  1, -1, 0xff0000ff}, {-1,  1, -1, 0xff0000ff},

    {-1, -1,  1, 0xff00ff00}, { 1, -1,  1, 0xff00ff00},
    { 1,  1,  1, 0xff00ff00}, {-1,  1,  1, 0xff00ff00},
};

static const uint16_t s_cubeIndices[] = {
    0,3,2, 2,1,0,
    4,5,6, 6,7,4,
    0,1,5, 5,4,0,
    2,3,7, 7,6,2,
    1,2,6, 6,5,1,
    3,0,4, 4,7,3,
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

Viewport::Viewport() {
    m_timer = new QTimer(this);
    connect(m_timer, &QTimer::timeout, [this]() {
        if (!m_initialized || m_shuttingDown) return;

        if (m_pendingMesh.ready)
            uploadPendingMesh();

        constexpr float dt = 1.0f / 60.0f;
        m_camera.update(dt);

        float view[16];
        float proj[16];
        m_camera.getViewMatrix(view);

        float nearPlane = std::max(m_camera.distance * 0.001f, 0.001f);
        float farPlane  = std::max(m_camera.distance * 20.0f, 100.0f);
        bx::mtxProj(proj,
            60.0f,
            float(width()) / float(height()),
            nearPlane,
            farPlane,
            bgfx::getCaps()->homogeneousDepth
        );

        // === View 0: Normal scene ===
        bgfx::setViewClear(0, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x303030ff, 1.0f, 0);
        bgfx::setViewRect(0, 0, 0, width(), height());
        bgfx::setViewTransform(0, view, proj);
        bgfx::touch(0);

        m_grid.submit(0, m_uTint);

        if (m_mesh.isValid()) {
            float model[16];
            bx::mtxIdentity(model);

            float tint[4] = {0.7f, 0.75f, 0.8f, 1.0f};
            bgfx::setUniform(m_uTint, tint);
            bgfx::setTransform(model);
            bgfx::setVertexBuffer(0, m_mesh.vbh);
            bgfx::setIndexBuffer(m_mesh.ibh);
            bgfx::setState(0
                | BGFX_STATE_WRITE_RGB
                | BGFX_STATE_WRITE_A
                | BGFX_STATE_WRITE_Z
                | BGFX_STATE_DEPTH_TEST_LESS
                | BGFX_STATE_CULL_CCW
                | BGFX_STATE_MSAA
            );
            bgfx::submit(0, m_meshProgram);
        } else {
            m_time += 0.01f;
            float cubeTransforms[NUM_CUBES][16];
            for (int i = 0; i < NUM_CUBES; ++i) {
                float rot[16];
                bx::mtxRotateZ(rot, m_time * (1.0f + i * 0.2f));
                float trans[16];
                bx::mtxTranslate(trans, i * 3.0f - 6.0f, 0.0f, 1.0f);
                bx::mtxMul(cubeTransforms[i], rot, trans);
            }

            for (int i = 0; i < NUM_CUBES; ++i) {
                float tint[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                bgfx::setUniform(m_uTint, tint);
                bgfx::setTransform(cubeTransforms[i]);
                bgfx::setVertexBuffer(0, m_cubeVbh);
                bgfx::setIndexBuffer(m_cubeIbh);
                bgfx::setState(0
                    | BGFX_STATE_WRITE_RGB
                    | BGFX_STATE_WRITE_A
                    | BGFX_STATE_WRITE_Z
                    | BGFX_STATE_DEPTH_TEST_LESS
                    | BGFX_STATE_CULL_CCW
                    | BGFX_STATE_MSAA
                );
                bgfx::submit(0, m_program);
            }

            // === View 1: Pick pass (cubes only) ===
            bgfx::setViewFrameBuffer(1, m_pickFbo);
            bgfx::setViewRect(1, 0, 0, m_pickW, m_pickH);
            bgfx::setViewClear(1, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);
            bgfx::setViewTransform(1, view, proj);

            for (int i = 0; i < NUM_CUBES; ++i) {
                uint32_t id = i + 1;
                float idColor[4] = {
                    float((id >>  0) & 0xFF) / 255.0f,
                    float((id >>  8) & 0xFF) / 255.0f,
                    float((id >> 16) & 0xFF) / 255.0f,
                    1.0f
                };
                bgfx::setUniform(m_uIdColor, idColor);
                bgfx::setTransform(cubeTransforms[i]);
                bgfx::setVertexBuffer(0, m_cubeVbh);
                bgfx::setIndexBuffer(m_cubeIbh);
                bgfx::setState(0
                    | BGFX_STATE_WRITE_RGB
                    | BGFX_STATE_WRITE_Z
                    | BGFX_STATE_DEPTH_TEST_LESS
                    | BGFX_STATE_CULL_CCW
                );
                bgfx::submit(1, m_pickProgram);
            }

            // === View 2: Hover readback ===
            if (m_hoverReadFrame == 0) {
                uint16_t px = (uint16_t)std::clamp(m_mousePos.x(), 0, (int)m_pickW  - 1);
                uint16_t py = (uint16_t)std::clamp(m_mousePos.y(), 0, (int)m_pickH - 1);
                bgfx::blit(2, m_blitTex, 0, 0, bgfx::getTexture(m_pickFbo, 0), px, py, 1, 1);
                m_hoverReadFrame = bgfx::readTexture(m_blitTex, m_hoverData);
            }

            // === View 3: Mask pass (selected=R, hovered=G) ===
            bgfx::setViewFrameBuffer(3, m_maskFbo);
            bgfx::setViewRect(3, 0, 0, m_pickW, m_pickH);
            bgfx::setViewClear(3, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);
            bgfx::setViewTransform(3, view, proj);

            for (int i = 0; i < NUM_CUBES; ++i) {
                bool selected = (i + 1 == m_selectedId);
                bool hovered  = (i + 1 == m_hoveredId && !selected);
                if (!selected && !hovered) continue;

                float maskColor[4] = {
                    selected ? 1.0f : 0.0f,
                    hovered  ? 1.0f : 0.0f,
                    0.0f, 1.0f
                };
                bgfx::setUniform(m_uIdColor, maskColor);
                bgfx::setTransform(cubeTransforms[i]);
                bgfx::setVertexBuffer(0, m_cubeVbh);
                bgfx::setIndexBuffer(m_cubeIbh);
                bgfx::setState(0
                    | BGFX_STATE_WRITE_RGB
                    | BGFX_STATE_WRITE_Z
                    | BGFX_STATE_DEPTH_TEST_LESS
                    | BGFX_STATE_CULL_CCW
                );
                bgfx::submit(3, m_pickProgram);
            }

            // === View 4: Edge outline ===
            if (m_selectedId > 0 || m_hoveredId > 0) {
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
                    | BGFX_STATE_WRITE_RGB
                    | BGFX_STATE_WRITE_A
                    | BGFX_STATE_BLEND_FUNC(BGFX_STATE_BLEND_SRC_ALPHA, BGFX_STATE_BLEND_INV_SRC_ALPHA)
                );
                bgfx::submit(4, m_edgeProgram);
            }
        }

        uint32_t currentFrame = bgfx::frame();

        if (!m_mesh.isValid() && m_hoverReadFrame > 0 && currentFrame >= m_hoverReadFrame) {
            uint32_t id = m_hoverData[0]
                        | (uint32_t(m_hoverData[1]) << 8)
                        | (uint32_t(m_hoverData[2]) << 16);
            m_hoveredId = (id > 0) ? (int)id : -1;
            m_hoverReadFrame = 0;
        }
    });

    m_timer->start(16);
}

Viewport::~Viewport() {
    shutdown();
}

void Viewport::shutdown() {
    if (!m_initialized || m_shuttingDown)
        return;

    m_shuttingDown = true;
    if (m_timer) {
        m_timer->stop();
        m_timer = nullptr;
    }

    m_mesh.destroy();
    bgfx::destroy(m_uOutlineParams);
    bgfx::destroy(m_uOutlineHov);
    bgfx::destroy(m_uOutlineSel);
    bgfx::destroy(m_sMaskTex);
    bgfx::destroy(m_uTint);
    bgfx::destroy(m_uIdColor);
    bgfx::destroy(m_blitTex);
    bgfx::destroy(m_maskFbo);
    bgfx::destroy(m_pickFbo);
    bgfx::destroy(m_edgeProgram);
    bgfx::destroy(m_meshProgram);
    bgfx::destroy(m_pickProgram);
    bgfx::destroy(m_program);
    bgfx::destroy(m_screenVbh);
    bgfx::destroy(m_cubeIbh);
    bgfx::destroy(m_cubeVbh);
    m_grid.shutdown();
    m_renderer.shutdown();

    m_initialized = false;
}

void Viewport::fitAll() {
    if (m_pendingMesh.ready) {
        auto& pm = m_pendingMesh;
        size_t vertCount = pm.vertices.size() / 3;
        if (vertCount > 0) {
            float mn[3] = { 1e30f,  1e30f,  1e30f};
            float mx[3] = {-1e30f, -1e30f, -1e30f};
            for (size_t i = 0; i < vertCount; ++i) {
                for (int a = 0; a < 3; ++a) {
                    float v = pm.vertices[i * 3 + a];
                    if (v < mn[a]) mn[a] = v;
                    if (v > mx[a]) mx[a] = v;
                }
            }
            for (int a = 0; a < 3; ++a)
                m_meshCenter[a] = (mn[a] + mx[a]) * 0.5f;
            float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
            m_meshRadius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
        }
    }
    if (m_mesh.isValid() || m_pendingMesh.ready) {
        m_camera.zoomTo(m_meshCenter, m_meshRadius);
    }
}

void Viewport::loadMesh(std::vector<float> vertices,
                        std::vector<float> normals,
                        std::vector<uint32_t> indices) {
    m_pendingMesh.vertices = std::move(vertices);
    m_pendingMesh.normals  = std::move(normals);
    m_pendingMesh.indices  = std::move(indices);
    m_pendingMesh.ready    = true;
}

void Viewport::uploadPendingMesh() {
    auto& pm = m_pendingMesh;
    size_t vertCount = pm.vertices.size() / 3;
    if (vertCount == 0 || pm.normals.size() / 3 != vertCount) {
        printf("Invalid mesh data: %zu verts, %zu normals\n",
               pm.vertices.size(), pm.normals.size());
        pm.ready = false;
        return;
    }

    std::vector<MeshVertex> verts(vertCount);
    for (size_t i = 0; i < vertCount; ++i) {
        verts[i].px = pm.vertices[i * 3 + 0];
        verts[i].py = pm.vertices[i * 3 + 1];
        verts[i].pz = pm.vertices[i * 3 + 2];
        verts[i].nx = pm.normals[i * 3 + 0];
        verts[i].ny = pm.normals[i * 3 + 1];
        verts[i].nz = pm.normals[i * 3 + 2];
    }

    m_mesh.destroy();

    m_mesh.vbh = bgfx::createVertexBuffer(
        bgfx::copy(verts.data(), (uint32_t)(verts.size() * sizeof(MeshVertex))),
        MeshVertex::layout
    );

    m_mesh.ibh = bgfx::createIndexBuffer(
        bgfx::copy(pm.indices.data(), (uint32_t)(pm.indices.size() * sizeof(uint32_t))),
        BGFX_BUFFER_INDEX32
    );

    m_mesh.numIndices = (uint32_t)pm.indices.size();

    float mn[3] = { 1e30f,  1e30f,  1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < vertCount; ++i) {
        for (int a = 0; a < 3; ++a) {
            float v = pm.vertices[i * 3 + a];
            if (v < mn[a]) mn[a] = v;
            if (v > mx[a]) mx[a] = v;
        }
    }
    for (int a = 0; a < 3; ++a)
        m_meshCenter[a] = (mn[a] + mx[a]) * 0.5f;
    float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
    m_meshRadius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);

    pm.ready = false;

    printf("Mesh uploaded: %zu vertices, %u indices (radius %.1f)\n",
           vertCount, m_mesh.numIndices, m_meshRadius);
    fflush(stdout);
}

void Viewport::exposeEvent(QExposeEvent*) {
    if (m_initialized) return;
    if (!isExposed()) return;

    if (!m_renderer.init((void*)winId(), width(), height()))
        return;

    bgfx::setViewMode(0, bgfx::ViewMode::Sequential);

    m_uTint          = bgfx::createUniform("u_tint",          bgfx::UniformType::Vec4);
    m_uIdColor       = bgfx::createUniform("u_idColor",       bgfx::UniformType::Vec4);
    m_uOutlineSel    = bgfx::createUniform("u_outlineSel",    bgfx::UniformType::Vec4);
    m_uOutlineHov    = bgfx::createUniform("u_outlineHov",    bgfx::UniformType::Vec4);
    m_uOutlineParams = bgfx::createUniform("u_outlineParams", bgfx::UniformType::Vec4);
    m_sMaskTex       = bgfx::createUniform("s_maskTex",       bgfx::UniformType::Sampler);

    m_program     = m_renderer.loadProgram("vs_simple", "fs_simple");
    m_pickProgram = m_renderer.loadProgram("vs_simple", "fs_pick");
    m_edgeProgram = m_renderer.loadProgram("vs_grid",   "fs_edge");
    m_meshProgram = m_renderer.loadProgram("vs_mesh",   "fs_mesh");

    if (!bgfx::isValid(m_program) || !bgfx::isValid(m_pickProgram)
     || !bgfx::isValid(m_edgeProgram) || !bgfx::isValid(m_meshProgram))
        return;

    auto gridProgram = m_renderer.loadProgram("vs_grid", "fs_grid");
    if (!bgfx::isValid(gridProgram))
        return;

    MeshVertex::init();

    m_cubeVbh = bgfx::createVertexBuffer(
        bgfx::copy(s_cubeVertices, sizeof(s_cubeVertices)),
        PosColorVertex::layout
    );
    m_cubeIbh = bgfx::createIndexBuffer(
        bgfx::copy(s_cubeIndices, sizeof(s_cubeIndices))
    );

    ScreenVertex::init();
    static const ScreenVertex screenVerts[] = {
        {-1.0f, -1.0f, 0.0f},
        { 3.0f, -1.0f, 0.0f},
        {-1.0f,  3.0f, 0.0f},
    };
    m_screenVbh = bgfx::createVertexBuffer(
        bgfx::copy(screenVerts, sizeof(screenVerts)),
        ScreenVertex::layout
    );

    m_blitTex = bgfx::createTexture2D(
        1, 1, false, 1,
        bgfx::TextureFormat::RGBA8,
        BGFX_TEXTURE_BLIT_DST
        | BGFX_TEXTURE_READ_BACK
        | BGFX_SAMPLER_MIN_POINT
        | BGFX_SAMPLER_MAG_POINT
    );

    recreateFBOs((uint16_t)width(), (uint16_t)height());

    m_grid.init(gridProgram, m_program);

    m_initialized = true;
}

void Viewport::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_F) {
        if (m_mesh.isValid()) {
            m_camera.zoomTo(m_meshCenter, m_meshRadius);
        } else if (m_selectedId > 0) {
            int idx = m_selectedId - 1;
            float center[3] = {idx * 3.0f - 6.0f, 0.0f, 1.0f};
            constexpr float halfExtent = 1.0f;
            constexpr float radius = halfExtent * 1.732f;
            m_camera.zoomTo(center, radius);
        } else {
            float mn[3] = { 1e9f,  1e9f,  1e9f};
            float mx[3] = {-1e9f, -1e9f, -1e9f};
            for (int i = 0; i < NUM_CUBES; ++i) {
                float cx = i * 3.0f - 6.0f, cy = 0.0f, cz = 1.0f;
                float lo[3] = {cx - 1.0f, cy - 1.0f, cz - 1.0f};
                float hi[3] = {cx + 1.0f, cy + 1.0f, cz + 1.0f};
                for (int j = 0; j < 3; ++j) {
                    if (lo[j] < mn[j]) mn[j] = lo[j];
                    if (hi[j] > mx[j]) mx[j] = hi[j];
                }
            }
            float center[3] = {
                (mn[0] + mx[0]) * 0.5f,
                (mn[1] + mx[1]) * 0.5f,
                (mn[2] + mx[2]) * 0.5f,
            };
            float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
            float radius = 0.5f * sqrtf(dx*dx + dy*dy + dz*dz);
            m_camera.zoomTo(center, radius);
        }
    }
}

void Viewport::mousePressEvent(QMouseEvent* event) {
    m_lastMouse = event->pos();
    m_pressPos  = event->pos();
}

void Viewport::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        QPoint delta = event->pos() - m_pressPos;
        if (delta.manhattanLength() < 5)
            m_selectedId = m_hoveredId;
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
    const float ndcX =  2.0f * float(event->position().x()) / float(width())  - 1.0f;
    const float ndcY =  1.0f - 2.0f * float(event->position().y()) / float(height());
    const float aspect = float(width()) / float(height());

    m_camera.zoom(event->angleDelta().y() / 120.0f, ndcX, ndcY, 60.0f, aspect);
}

void Viewport::resizeEvent(QResizeEvent*) {
    if (!m_initialized) return;

    uint16_t w = (uint16_t)width();
    uint16_t h = (uint16_t)height();
    if (w == 0 || h == 0) return;

    bgfx::reset(w, h, BGFX_RESET_VSYNC);
    recreateFBOs(w, h);
}

void Viewport::recreateFBOs(uint16_t w, uint16_t h) {
    if (bgfx::isValid(m_pickFbo))
        bgfx::destroy(m_pickFbo);
    if (bgfx::isValid(m_maskFbo))
        bgfx::destroy(m_maskFbo);

    m_pickW = w;
    m_pickH = h;
    m_hoverReadFrame = 0;

    auto makeRGBA = [&]() {
        return bgfx::createTexture2D(w, h, false, 1,
            bgfx::TextureFormat::RGBA8,
            BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP);
    };
    auto makeDepth = [&]() {
        return bgfx::createTexture2D(w, h, false, 1,
            bgfx::TextureFormat::D24S8,
            BGFX_TEXTURE_RT_WRITE_ONLY);
    };

    bgfx::TextureHandle pickTex[2] = { makeRGBA(), makeDepth() };
    m_pickFbo = bgfx::createFrameBuffer(2, pickTex, true);

    bgfx::TextureHandle maskTex[2] = { makeRGBA(), makeDepth() };
    m_maskFbo = bgfx::createFrameBuffer(2, maskTex, true);
}
