#include "qt_window.h"

#include <QCoreApplication>
#include <QTimer>
#include <bgfx/bgfx.h>
#include <bgfx/platform.h>
#include <bx/math.h>

struct PosColorVertex {
    float x, y, z;
    uint32_t abgr;

    static bgfx::VertexLayout layout;

    static void init() {
        layout.begin()
            .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
            .add(bgfx::Attrib::Color0, 4, bgfx::AttribType::Uint8, true)
            .end();
    }
};

bgfx::VertexLayout PosColorVertex::layout;

static PosColorVertex s_vertices[] = {
    {  0.0f,  0.5f, 0.0f, 0xff0000ff },
    { -0.5f, -0.5f, 0.0f, 0xff00ff00 },
    {  0.5f, -0.5f, 0.0f, 0xffff0000 },
};

static uint16_t s_indices[] = { 0, 1, 2 };

static bgfx::ShaderHandle loadShader(const char* path) {
    FILE* file = fopen(path, "rb");
    if (!file) {
        printf("Failed to open shader: %s\n", path);
        return BGFX_INVALID_HANDLE;
    }

    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);

    const bgfx::Memory* mem = bgfx::alloc(size + 1);
    fread(mem->data, 1, size, file);
    mem->data[size] = '\0';
    fclose(file);

    return bgfx::createShader(mem);
}

QtBgfxWindow::QtBgfxWindow() {
    resize(800, 600);

    QTimer* timer = new QTimer(this);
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

        bgfx::setVertexBuffer(0, m_vbh);
        bgfx::setIndexBuffer(m_ibh);
        bgfx::setState(BGFX_STATE_DEFAULT);
        bgfx::submit(0, m_program);

        bgfx::frame();
    });

    timer->start(16);
}

QtBgfxWindow::~QtBgfxWindow() {
    if (m_initialized) {
        bgfx::destroy(m_program);
        bgfx::destroy(m_ibh);
        bgfx::destroy(m_vbh);
        bgfx::shutdown();
    }
}

void QtBgfxWindow::exposeEvent(QExposeEvent*) {
    if (m_initialized) return;
    if (!isExposed()) return;

    bgfx::Init init{};
    init.platformData.nwh = (void*)winId();
    init.type = bgfx::RendererType::Metal;
    init.resolution.width = width();
    init.resolution.height = height();
    init.resolution.reset = BGFX_RESET_VSYNC;

    if (!bgfx::init(init)) {
        printf("bgfx init failed\n");
        return;
    }

    PosColorVertex::init();

    m_vbh = bgfx::createVertexBuffer(
        bgfx::copy(s_vertices, sizeof(s_vertices)),
        PosColorVertex::layout
    );

    m_ibh = bgfx::createIndexBuffer(
        bgfx::copy(s_indices, sizeof(s_indices))
    );

    QString appDir = QCoreApplication::applicationDirPath();
    QString vsPath = appDir + "/shaders/vs_simple.bin";
    QString fsPath = appDir + "/shaders/fs_simple.bin";

    auto vs = loadShader(vsPath.toUtf8().constData());
    auto fs = loadShader(fsPath.toUtf8().constData());

    if (!bgfx::isValid(vs) || !bgfx::isValid(fs)) {
        printf("Failed to load shaders\n");
        return;
    }

    m_program = bgfx::createProgram(vs, fs, true);

    m_initialized = true;
}

void QtBgfxWindow::mousePressEvent(QMouseEvent* event) {
    m_lastMouse = event->pos();
}

void QtBgfxWindow::mouseMoveEvent(QMouseEvent* event) {
    QPoint delta = event->pos() - m_lastMouse;
    m_lastMouse = event->pos();

    if (event->buttons() & Qt::LeftButton) {
        m_camera.orbit(delta.x(), delta.y());
    } else if (event->buttons() & Qt::MiddleButton) {
        m_camera.pan(delta.x(), delta.y());
    }
}

void QtBgfxWindow::wheelEvent(QWheelEvent* event) {
    const float ndcX =  2.0f * float(event->position().x()) / float(width())  - 1.0f;
    const float ndcY =  1.0f - 2.0f * float(event->position().y()) / float(height());
    const float aspect = float(width()) / float(height());

    m_camera.zoom(event->angleDelta().y() / 120.0f, ndcX, ndcY, 60.0f, aspect);
}
