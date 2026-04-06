#include "renderer.h"
#include "core/vertex.h"

#include <QCoreApplication>
#include <bgfx/platform.h>
#include <cstdio>

bool Renderer::init(void* nativeWindowHandle, uint16_t width, uint16_t height) {
    if (!nativeWindowHandle || width == 0 || height == 0) {
        printf("bgfx init skipped: nwh=%p size=%dx%d\n",
               nativeWindowHandle, width, height);
        return false;
    }

    if (m_initAttempted) return false;
    m_initAttempted = true;

    // Signal single-threaded mode before init.
    // On macOS, bgfx otherwise creates a render thread that conflicts
    // with Qt's main-thread Metal/event loop.
    bgfx::renderFrame();

    bgfx::Init bgfxInit{};
    bgfxInit.platformData.nwh = nativeWindowHandle;
    bgfxInit.type = bgfx::RendererType::Metal;
    bgfxInit.resolution.width = width;
    bgfxInit.resolution.height = height;
    bgfxInit.resolution.reset = BGFX_RESET_VSYNC;

    if (!bgfx::init(bgfxInit)) {
        printf("bgfx init failed: nwh=%p size=%dx%d\n",
               nativeWindowHandle, width, height);
        return false;
    }

    PosColorVertex::init();

    if (m_shaderDir.empty())
        m_shaderDir = QCoreApplication::applicationDirPath().toStdString() + "/shaders";

    m_initialized = true;
    return true;
}

void Renderer::shutdown() {
    if (m_initialized) {
        bgfx::shutdown();
        m_initialized = false;
    }
}

bgfx::ProgramHandle Renderer::loadProgram(const char* vsName, const char* fsName) {
    std::string vsPath = m_shaderDir + "/" + vsName + ".bin";
    std::string fsPath = m_shaderDir + "/" + fsName + ".bin";

    auto vs = loadShader(vsPath.c_str());
    auto fs = loadShader(fsPath.c_str());

    if (!bgfx::isValid(vs) || !bgfx::isValid(fs)) {
        printf("Failed to load shaders: %s (valid=%d), %s (valid=%d) dir=%s\n",
               vsName, bgfx::isValid(vs), fsName, bgfx::isValid(fs),
               m_shaderDir.c_str());
        return BGFX_INVALID_HANDLE;
    }

    auto prog = bgfx::createProgram(vs, fs, true);
    if (!bgfx::isValid(prog)) {
        printf("Failed to link program: %s + %s\n", vsName, fsName);
        return BGFX_INVALID_HANDLE;
    }

    return prog;
}

bgfx::ShaderHandle Renderer::loadShader(const char* path) {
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
