#include "renderer.h"
#include "core/vertex.h"

#include <QCoreApplication>
#include <bgfx/platform.h>
#include <cstdio>

bool Renderer::init(void* nativeWindowHandle, uint16_t width, uint16_t height) {
    bgfx::Init bgfxInit{};
    bgfxInit.platformData.nwh = nativeWindowHandle;
    bgfxInit.type = bgfx::RendererType::Metal;
    bgfxInit.resolution.width = width;
    bgfxInit.resolution.height = height;
    bgfxInit.resolution.reset = BGFX_RESET_VSYNC;

    if (!bgfx::init(bgfxInit)) {
        printf("bgfx init failed\n");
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
        printf("Failed to load shaders: %s, %s\n", vsName, fsName);
        return BGFX_INVALID_HANDLE;
    }

    return bgfx::createProgram(vs, fs, true);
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
