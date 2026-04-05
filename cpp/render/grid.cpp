#include "grid.h"
#include "core/vertex.h"

namespace {
    struct ScreenVertex {
        float x, y, z;

        static bgfx::VertexLayout layout;
        static void init() {
            layout.begin()
                .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
                .end();
        }
    };
    bgfx::VertexLayout ScreenVertex::layout;
}

void Grid::init(bgfx::ProgramHandle gridProgram, bgfx::ProgramHandle lineProgram) {
    m_gridProgram = gridProgram;
    m_lineProgram = lineProgram;

    // Fullscreen triangle (oversized, clipped by viewport)
    ScreenVertex::init();
    static const ScreenVertex quadVerts[] = {
        {-1.0f, -1.0f, 0.0f},
        { 3.0f, -1.0f, 0.0f},
        {-1.0f,  3.0f, 0.0f},
    };
    m_quadVbh = bgfx::createVertexBuffer(
        bgfx::copy(quadVerts, sizeof(quadVerts)),
        ScreenVertex::layout
    );

    // Origin axis gizmo (short colored lines)
    constexpr float len = 2.0f;
    static const PosColorVertex axisVerts[] = {
        {0.0f, 0.0f, 0.0f, 0xff0000ff}, {len,  0.0f, 0.0f, 0xff0000ff},  // X red
        {0.0f, 0.0f, 0.0f, 0xff00ff00}, {0.0f, len,  0.0f, 0xff00ff00},  // Y green
        {0.0f, 0.0f, 0.0f, 0xffff0000}, {0.0f, 0.0f, len,  0xffff0000},  // Z blue
    };
    m_axisVbh = bgfx::createVertexBuffer(
        bgfx::copy(axisVerts, sizeof(axisVerts)),
        PosColorVertex::layout
    );
}

void Grid::submit(bgfx::ViewId view, bgfx::UniformHandle uTint) const {
    // Infinite grid (fullscreen triangle, shader does the work)
    bgfx::setVertexBuffer(0, m_quadVbh);
    bgfx::setState(0
        | BGFX_STATE_WRITE_RGB
        | BGFX_STATE_WRITE_A
        | BGFX_STATE_BLEND_FUNC(BGFX_STATE_BLEND_SRC_ALPHA, BGFX_STATE_BLEND_INV_SRC_ALPHA)
    );
    bgfx::submit(view, m_gridProgram);

    // Axis gizmo at origin (neutral tint so vertex colors pass through)
    float white[] = {1.0f, 1.0f, 1.0f, 1.0f};
    bgfx::setUniform(uTint, white);
    bgfx::setVertexBuffer(0, m_axisVbh);
    bgfx::setState(0
        | BGFX_STATE_PT_LINES
        | BGFX_STATE_WRITE_RGB
        | BGFX_STATE_WRITE_A
        | BGFX_STATE_WRITE_Z
        | BGFX_STATE_DEPTH_TEST_LESS
        | BGFX_STATE_MSAA
    );
    bgfx::submit(view, m_lineProgram);
}

void Grid::shutdown() {
    if (bgfx::isValid(m_quadVbh))
        bgfx::destroy(m_quadVbh);
    if (bgfx::isValid(m_axisVbh))
        bgfx::destroy(m_axisVbh);
}
