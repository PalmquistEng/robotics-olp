#!/usr/bin/env python3
"""Test script: upload a cube mesh and render it in the viewport."""

import sys
import os

# Add build dir to path so olp_renderer can be imported
build_dir = os.path.join(os.path.dirname(__file__), "cpp", "build")
sys.path.insert(0, build_dir)

import olp_renderer

shader_dir = os.path.join(build_dir, "shaders")

olp_renderer.init(shader_dir)

# Unit cube centered at origin, Z-up
vertices = [
    # bottom face (z = -1)
    -1, -1, -1,
     1, -1, -1,
     1,  1, -1,
    -1,  1, -1,
    # top face (z = +1)
    -1, -1,  1,
     1, -1,  1,
     1,  1,  1,
    -1,  1,  1,
]

normals = [
    # bottom verts get averaged normals (good enough for test)
     0,  0, -1,
     0,  0, -1,
     0,  0, -1,
     0,  0, -1,
     0,  0,  1,
     0,  0,  1,
     0,  0,  1,
     0,  0,  1,
]

indices = [
    # bottom (z = -1, facing -Z)
    0, 3, 2,  2, 1, 0,
    # top (z = +1, facing +Z)
    4, 5, 6,  6, 7, 4,
    # front (y = -1, facing -Y)
    0, 1, 5,  5, 4, 0,
    # back (y = +1, facing +Y)
    2, 3, 7,  7, 6, 2,
    # right (x = +1, facing +X)
    1, 2, 6,  6, 5, 1,
    # left (x = -1, facing -X)
    3, 0, 4,  4, 7, 3,
]

olp_renderer.load_mesh(vertices, normals, indices)
olp_renderer.run()
