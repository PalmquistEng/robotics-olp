#include "grid.h"
#include "core/vertex.h"

#include <vector>

void Grid::init(bgfx::ProgramHandle program) {
    m_program = program;

    std::vector<PosColorVertex> verts;
    constexpr int N = 20;
    constexpr float step = 1.0f;
    constexpr float extent = N * step;

    for (int i = -N; i <= N; ++i) {
        float pos = i * step;
        uint32_t color = (i == 0) ? 0xff606060 : 0xff404040;

        verts.push_back({pos,     0.0f, -extent, color});
        verts.push_back({pos,     0.0f,  extent, color});
        verts.push_back({-extent, 0.0f,  pos,    color});
        verts.push_back({ extent, 0.0f,  pos,    color});
    }

    constexpr float axisLen = 5.0f;
    // X — red
    verts.push_back({0.0f,    0.0f, 0.0f, 0xff0000ff});
    verts.push_back({axisLen, 0.0f, 0.0f, 0xff0000ff});
    // Y — green
    verts.push_back({0.0f, 0.0f,    0.0f, 0xff00ff00});
    verts.push_back({0.0f, axisLen,  0.0f, 0xff00ff00});
    // Z — blue
    verts.push_back({0.0f, 0.0f, 0.0f,    0xffff0000});
    verts.push_back({0.0f, 0.0f, axisLen,  0xffff0000});

    m_vbh = bgfx::createVertexBuffer(
        bgfx::copy(verts.data(), uint32_t(verts.size() * sizeof(PosColorVertex))),
        PosColorVertex::layout
    );
}

void Grid::submit(bgfx::ViewId view) const {
    bgfx::setVertexBuffer(0, m_vbh);
    bgfx::setState(0
        | BGFX_STATE_PT_LINES
        | BGFX_STATE_WRITE_RGB
        | BGFX_STATE_WRITE_A
        | BGFX_STATE_WRITE_Z
        | BGFX_STATE_DEPTH_TEST_LESS
        | BGFX_STATE_MSAA
    );
    bgfx::submit(view, m_program);
}

void Grid::shutdown() {
    if (bgfx::isValid(m_vbh))
        bgfx::destroy(m_vbh);
}
