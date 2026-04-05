#pragma once

#include <bgfx/bgfx.h>

class Grid {
public:
    void init(bgfx::ProgramHandle gridProgram, bgfx::ProgramHandle lineProgram);
    void submit(bgfx::ViewId view, bgfx::UniformHandle uTint) const;
    void shutdown();

private:
    bgfx::VertexBufferHandle m_quadVbh = BGFX_INVALID_HANDLE;
    bgfx::VertexBufferHandle m_axisVbh = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle m_gridProgram = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle m_lineProgram = BGFX_INVALID_HANDLE;
};
