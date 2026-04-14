#pragma once

#include <bgfx/bgfx.h>
#include <vector>

struct MeshVertex {
    float px, py, pz;
    float nx, ny, nz;

    static bgfx::VertexLayout layout;

    static void init() {
        layout.begin()
            .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
            .add(bgfx::Attrib::Normal,   3, bgfx::AttribType::Float)
            .end();
    }
};

struct EdgeVertex {
    float px, py, pz;

    static bgfx::VertexLayout layout;

    static void init() {
        layout.begin()
            .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
            .end();
    }
};

struct Mesh {
    bgfx::VertexBufferHandle vbh = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle  ibh = BGFX_INVALID_HANDLE;
    uint32_t numIndices = 0;

    bgfx::VertexBufferHandle edgeVbh = BGFX_INVALID_HANDLE;
    uint32_t numEdgeVerts = 0;

    bool isValid() const { return bgfx::isValid(vbh); }

    void destroy() {
        if (bgfx::isValid(vbh)) bgfx::destroy(vbh);
        if (bgfx::isValid(ibh)) bgfx::destroy(ibh);
        if (bgfx::isValid(edgeVbh)) bgfx::destroy(edgeVbh);
        vbh = BGFX_INVALID_HANDLE;
        ibh = BGFX_INVALID_HANDLE;
        edgeVbh = BGFX_INVALID_HANDLE;
        numIndices = 0;
        numEdgeVerts = 0;
    }
};
