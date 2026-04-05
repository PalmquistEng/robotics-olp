#pragma once

#include <bgfx/bgfx.h>
#include <cstdint>

class Renderer {
public:
    bool init(void* nativeWindowHandle, uint16_t width, uint16_t height);
    void shutdown();

    bgfx::ProgramHandle loadProgram(const char* vsName, const char* fsName);

private:
    static bgfx::ShaderHandle loadShader(const char* path);

    bool m_initialized = false;
};
