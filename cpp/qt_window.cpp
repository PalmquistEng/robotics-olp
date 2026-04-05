#include "qt_window.h"

#include <QCoreApplication>
#include <QTimer>
#include <bgfx/bgfx.h>
#include <bgfx/platform.h>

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
