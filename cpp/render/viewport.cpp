#include "viewport.h"
#include "core/vertex.h"

#include <QTimer>
#include <bgfx/bgfx.h>
#include <bx/math.h>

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

        bgfx::setViewClear(0,
            BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH,
            0x303030ff,
            1.0f,
            0
        );

        bgfx::setViewRect(0, 0, 0, width(), height());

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
        bgfx::setViewTransform(0, view, proj);

        bgfx::touch(0);

        m_grid.submit(0);

        m_time += 0.01f;

        for (int i = 0; i < 5; ++i) {
            float rot[16];
            bx::mtxRotateZ(rot, m_time * (1.0f + i * 0.2f));

            float model[16];
            bx::mtxTranslate(model, i * 3.0f - 6.0f, 0.0f, 1.0f);

            float mtx[16];
            bx::mtxMul(mtx, rot, model);

            bgfx::setTransform(mtx);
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

        bgfx::frame();
    });

    timer->start(16);
}

Viewport::~Viewport() {
    if (m_initialized) {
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

    m_program = m_renderer.loadProgram("vs_simple", "fs_simple");
    if (!bgfx::isValid(m_program))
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

    m_grid.init(gridProgram, m_program);

    m_initialized = true;
}

void Viewport::mousePressEvent(QMouseEvent* event) {
    m_lastMouse = event->pos();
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
