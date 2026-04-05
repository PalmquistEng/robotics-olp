#pragma once

#include <bgfx/bgfx.h>

class Grid {
public:
    void init(bgfx::ProgramHandle program);
    void submit(bgfx::ViewId view) const;
    void shutdown();

private:
    bgfx::VertexBufferHandle m_vbh = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle m_program = BGFX_INVALID_HANDLE;
};
