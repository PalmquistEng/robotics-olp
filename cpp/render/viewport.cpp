#include "viewport.h"
#include "core/vertex.h"

#include <QTimer>
#include <bgfx/bgfx.h>
#include <bx/math.h>

static PosColorVertex s_vertices[] = {
    {  0.0f,  0.5f, 0.0f, 0xff0000ff },
    { -0.5f, -0.5f, 0.0f, 0xff00ff00 },
    {  0.5f, -0.5f, 0.0f, 0xffff0000 },
};

static uint16_t s_indices[] = { 0, 1, 2 };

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

        bgfx::setVertexBuffer(0, m_vbh);
        bgfx::setIndexBuffer(m_ibh);
        bgfx::setState(BGFX_STATE_DEFAULT);
        bgfx::submit(0, m_program);

        bgfx::frame();
    });

    timer->start(16);
}

Viewport::~Viewport() {
    if (m_initialized) {
        bgfx::destroy(m_program);
        bgfx::destroy(m_ibh);
        bgfx::destroy(m_vbh);
        m_grid.shutdown();
        m_renderer.shutdown();
    }
}

void Viewport::exposeEvent(QExposeEvent*) {
    if (m_initialized) return;
    if (!isExposed()) return;

    if (!m_renderer.init((void*)winId(), width(), height()))
        return;

    m_program = m_renderer.loadProgram("vs_simple", "fs_simple");
    if (!bgfx::isValid(m_program))
        return;

    m_vbh = bgfx::createVertexBuffer(
        bgfx::copy(s_vertices, sizeof(s_vertices)),
        PosColorVertex::layout
    );

    m_ibh = bgfx::createIndexBuffer(
        bgfx::copy(s_indices, sizeof(s_indices))
    );

    m_grid.init(m_program);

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
