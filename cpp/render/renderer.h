#pragma once

#include <bgfx/bgfx.h>
#include <cstdint>
#include <string>

class Renderer {
public:
    bool init(void* nativeWindowHandle, uint16_t width, uint16_t height);
    void shutdown();

    void setShaderDir(const std::string& dir) { m_shaderDir = dir; }

    bgfx::ProgramHandle loadProgram(const char* vsName, const char* fsName);

private:
    static bgfx::ShaderHandle loadShader(const char* path);

    bool m_initialized = false;
    bool m_initAttempted = false;
    std::string m_shaderDir;
};
