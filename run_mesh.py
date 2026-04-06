#!/usr/bin/env python3
"""Test script: upload a cube mesh and render it in the viewport."""

import sys
import os

# Add build dir to path so olp_renderer can be imported
build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "build")
sys.path.insert(0, build_dir)


def main():
    import olp_renderer

    shader_dir = os.path.join(build_dir, "shaders")
    olp_renderer.init(shader_dir)

    # Unit cube: 24 vertices (4 per face) with proper face normals
    # fmt: off
    vertices = [
        # -Z face (bottom)
        -1, -1, -1,   1, -1, -1,   1,  1, -1,  -1,  1, -1,
        # +Z face (top)
        -1, -1,  1,   1, -1,  1,   1,  1,  1,  -1,  1,  1,
        # -Y face (front)
        -1, -1, -1,   1, -1, -1,   1, -1,  1,  -1, -1,  1,
        # +Y face (back)
        -1,  1, -1,   1,  1, -1,   1,  1,  1,  -1,  1,  1,
        # +X face (right)
         1, -1, -1,   1,  1, -1,   1,  1,  1,   1, -1,  1,
        # -X face (left)
        -1, -1, -1,  -1,  1, -1,  -1,  1,  1,  -1, -1,  1,
    ]

    normals = [
         0,  0, -1,   0,  0, -1,   0,  0, -1,   0,  0, -1,
         0,  0,  1,   0,  0,  1,   0,  0,  1,   0,  0,  1,
         0, -1,  0,   0, -1,  0,   0, -1,  0,   0, -1,  0,
         0,  1,  0,   0,  1,  0,   0,  1,  0,   0,  1,  0,
         1,  0,  0,   1,  0,  0,   1,  0,  0,   1,  0,  0,
        -1,  0,  0,  -1,  0,  0,  -1,  0,  0,  -1,  0,  0,
    ]

    indices = [
         0,  3,  2,   2,  1,  0,  # -Z
         4,  5,  6,   6,  7,  4,  # +Z
         8,  9, 10,  10, 11,  8,  # -Y
        15, 14, 13,  13, 12, 15,  # +Y
        16, 17, 18,  18, 19, 16,  # +X
        23, 22, 21,  21, 20, 23,  # -X
    ]
    # fmt: on

    olp_renderer.load_mesh(vertices, normals, indices)
    olp_renderer.run()


if __name__ == "__main__":
    main()
