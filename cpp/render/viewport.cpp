#include "viewport.h"
#include "core/vertex.h"

#include <QTimer>
#include <bgfx/bgfx.h>
#include <bx/math.h>
#include <cstdio>

static constexpr int NUM_CUBES = 5;

static PosColorVertex s_cubeVertices[] = {
    {-1, -1, -1, 0xff0000ff}, { 1, -1, -1, 0xff0000ff},
    { 1,  1, -1, 0xff0000ff}, {-1,  1, -1, 0xff0000ff},

    {-1, -1,  1, 0xff00ff00}, { 1, -1,  1, 0xff00ff00},
    { 1,  1,  1, 0xff00ff00}, {-1,  1,  1, 0xff00ff00},
};

static const uint16_t s_cubeIndices[] = {
    0,3,2, 2,1,0,   // bottom (z=-1), normal facing down
    4,5,6, 6,7,4,   // top    (z=+1), normal facing up
    0,1,5, 5,4,0,   // front  (y=-1)
    2,3,7, 7,6,2,   // back   (y=+1)
    1,2,6, 6,5,1,   // right  (x=+1)
    3,0,4, 4,7,3,   // left   (x=-1)
};

bgfx::VertexLayout PosColorVertex::layout;

Viewport::Viewport() {
    resize(800, 600);

    auto* timer = new QTimer(this);
    connect(timer, &QTimer::timeout, [this]() {
        if (!m_initialized) return;

        // --- Camera matrices ---
        float view[16];
        float proj[16];
        m_camera.getViewMatrix(view);
        bx::mtxProj(proj,
            60.0f,
            float(width()) / float(height()),
            0.1f,
            100.0f,
            bgfx::getCaps()->homogeneousDepth
        );

        // --- Pre-compute cube transforms ---
        m_time += 0.01f;
        float cubeTransforms[NUM_CUBES][16];
        for (int i = 0; i < NUM_CUBES; ++i) {
            float rot[16];
            bx::mtxRotateZ(rot, m_time * (1.0f + i * 0.2f));
            float trans[16];
            bx::mtxTranslate(trans, i * 3.0f - 6.0f, 0.0f, 1.0f);
            bx::mtxMul(cubeTransforms[i], rot, trans);
        }

        // === View 0: Normal scene ===
        bgfx::setViewClear(0, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x303030ff, 1.0f, 0);
        bgfx::setViewRect(0, 0, 0, width(), height());
        bgfx::setViewTransform(0, view, proj);
        bgfx::touch(0);

        m_grid.submit(0, m_uTint);

        for (int i = 0; i < NUM_CUBES; ++i) {
            float tint[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (i + 1 == m_selectedId) {
                tint[0] = 2.0f; tint[1] = 1.5f; tint[2] = 0.5f;
            }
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

        // === View 1: Pick pass (only when a pick is requested) ===
        if (m_pickPending) {
            bgfx::setViewFrameBuffer(1, m_pickFbo);
            bgfx::setViewRect(1, 0, 0, width(), height());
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

            uint16_t px = (uint16_t)m_pickCoords.x();
            uint16_t py = (uint16_t)m_pickCoords.y();

            bgfx::blit(2, m_blitTex, 0, 0, bgfx::getTexture(m_pickFbo, 0), px, py, 1, 1);
            m_pickReadFrame = bgfx::readTexture(m_blitTex, m_pickData);
            m_pickPending = false;
        }

        uint32_t currentFrame = bgfx::frame();

        if (m_pickReadFrame > 0 && currentFrame >= m_pickReadFrame) {
            uint32_t id = m_pickData[0]
                        | (uint32_t(m_pickData[1]) << 8)
                        | (uint32_t(m_pickData[2]) << 16);
            m_selectedId = (id > 0) ? (int)id : -1;
            printf("Pick: id=%d\n", m_selectedId);
            m_pickReadFrame = 0;
        }
    });

    timer->start(16);
}

Viewport::~Viewport() {
    if (m_initialized) {
        bgfx::destroy(m_uTint);
        bgfx::destroy(m_uIdColor);
        bgfx::destroy(m_blitTex);
        bgfx::destroy(m_pickFbo);
        bgfx::destroy(m_pickProgram);
        bgfx::destroy(m_program);
        bgfx::destroy(m_cubeIbh);
        bgfx::destroy(m_cubeVbh);
        m_grid.shutdown();
        m_renderer.shutdown();
    }
}

void Viewport::exposeEvent(QExposeEvent*) {
    if (m_initialized) return;
    if (!isExposed()) return;

    if (!m_renderer.init((void*)winId(), width(), height()))
        return;

    bgfx::setViewMode(0, bgfx::ViewMode::Sequential);

    m_uTint    = bgfx::createUniform("u_tint",    bgfx::UniformType::Vec4);
    m_uIdColor = bgfx::createUniform("u_idColor", bgfx::UniformType::Vec4);

    m_program = m_renderer.loadProgram("vs_simple", "fs_simple");
    if (!bgfx::isValid(m_program))
        return;

    m_pickProgram = m_renderer.loadProgram("vs_simple", "fs_pick");
    if (!bgfx::isValid(m_pickProgram))
        return;

    auto gridProgram = m_renderer.loadProgram("vs_grid", "fs_grid");
    if (!bgfx::isValid(gridProgram))
        return;

    m_cubeVbh = bgfx::createVertexBuffer(
        bgfx::copy(s_cubeVertices, sizeof(s_cubeVertices)),
        PosColorVertex::layout
    );

    m_cubeIbh = bgfx::createIndexBuffer(
        bgfx::copy(s_cubeIndices, sizeof(s_cubeIndices))
    );

    // Pick framebuffer (RGBA8 color + D24S8 depth)
    bgfx::TextureHandle pickTextures[2];
    pickTextures[0] = bgfx::createTexture2D(
        width(), height(), false, 1,
        bgfx::TextureFormat::RGBA8,
        BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP
    );
    pickTextures[1] = bgfx::createTexture2D(
        width(), height(), false, 1,
        bgfx::TextureFormat::D24S8,
        BGFX_TEXTURE_RT_WRITE_ONLY
    );
    m_pickFbo = bgfx::createFrameBuffer(2, pickTextures, true);

    m_blitTex = bgfx::createTexture2D(
        1, 1, false, 1,
        bgfx::TextureFormat::RGBA8,
        BGFX_TEXTURE_BLIT_DST
        | BGFX_TEXTURE_READ_BACK
        | BGFX_SAMPLER_MIN_POINT
        | BGFX_SAMPLER_MAG_POINT
    );

    m_grid.init(gridProgram, m_program);

    m_initialized = true;
}

void Viewport::mousePressEvent(QMouseEvent* event) {
    m_lastMouse = event->pos();
    m_pressPos  = event->pos();
}

void Viewport::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        QPoint delta = event->pos() - m_pressPos;
        if (delta.manhattanLength() < 5) {
            m_pickPending = true;
            m_pickCoords  = event->pos();
        }
    }
}

void Viewport::mouseMoveEvent(QMouseEvent* event) {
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
