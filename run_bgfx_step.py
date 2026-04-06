"""Quick test: load a STEP file through the full pipeline → bgfx viewport."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "cpp", "build"))

from robotics_olp.geometry.step import load_step_as_assembly
from robotics_olp.infrastructure.bgfx.mesh_extract import extract_assembly_mesh


def main():
    step_path = os.path.join(
        os.path.dirname(__file__),
        "tests/python/resources/step_files/Xcelite L4G Pliers.step",
    )
    print(f"Loading STEP: {step_path}")
    assembly = load_step_as_assembly(step_path)
    print(f"Assembly: {assembly.name}, {len(assembly.nodes)} nodes")

    vertices, normals, indices = extract_assembly_mesh(assembly)
    print(f"Mesh: {len(vertices)//3} verts, {len(indices)} indices")

    if not vertices:
        print("ERROR: no mesh data extracted!")
        return

    import olp_renderer

    shader_dir = os.path.join(os.path.dirname(__file__), "cpp", "build", "shaders")
    olp_renderer.init(shader_dir)
    olp_renderer.load_mesh(vertices, normals, indices)
    olp_renderer.fit_all()
    olp_renderer.run()


if __name__ == "__main__":
    main()
