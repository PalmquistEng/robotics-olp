# Test catalog

Unit and integration tests for robotics-olp. Run from repo root with:

```bash
pytest
# or
python -m pytest tests -v
# integration only
python -m pytest tests/integration -v
```

Requires `PYTHONPATH=src` (or install the package); `pytest.ini` sets `pythonpath = src`. Install the test runner with `pip install pytest` (or use the project’s dev environment).

Integration tests require OCC (pythonocc) and CAD files under `tests/resources/` (see resources/README.md).

---

## Layout

- **`conftest.py`** — Pytest config and shared fixtures (`root_assembly_id`, `instance_id`, `test_resources_dir`).
- **`resources/`** — Test model catalog: STEP and IGES files for integration tests. See [resources/README.md](resources/README.md).
- **`unit/`** — Unit tests only; no GUI, no OCC display, no real file I/O except where noted.
- **`integration/`** — Integration tests: load STEP/IGES from `resources/` via `load_model` and geometry loaders; assert Assembly structure and metadata.

Tests mirror the source layout where it helps:

- `unit/ui/` — UI layer (selection state machine).
- `unit/geometry/` — Geometry (transform, STEP header parsing, IGES healing stats).
- `unit/domain/` — Domain model and services.
  - `domain/model/` — FileMetadata, ModelSummary, ComponentInstance.effective_visual.
  - `domain/services/` — model_summary, material_service (resolve_material, mass, parent_chain).
- `unit/domain/scene_model/` — Domain scene model utils (mesh/edge offset, merge, transform, grid).
- `unit/infrastructure/panda3d/` — Boundary edges, part_geometry helpers, highlight_manager (no Panda3D runtime for boundary_edges/part_geometry; highlight_manager uses headless Panda3D).

---

## What is tested

| Area | Module / function | What is tested |
|------|-------------------|----------------|
| **Selection state machine** | `domain/selection/state_machine.transition()` | CLICK_EMPTY → GLOBAL from any state; VIEWPORT_PICK with/without result; GLOBAL/SUBASSEMBLY/INSTANCE scope transitions; subtree membership; INSTANCE scope with FACE/EDGE/VERTEX pick; SUBASSEMBLY with active_node_id None → noop; TREE_SELECT_ASSEMBLY (root vs child); TREE_SELECT_INSTANCE; no-op when event data missing or pick invalid. |
| **Geometry transform** | `geometry/transform.rigid_safe_4x4()` | Valid rigid matrix passthrough; identity for wrong size, non-finite, singular or non-rigid det. |
| **STEP header** | `geometry/step_header` | Quoted string extraction (incl. escaped quotes); humanize schema name; FILE_DESCRIPTION parsing; FILE_NAME section; FILE_SCHEMA (AP214/AP242); timestamp parsing; `parse_step_header()` on missing file, minimal STEP file, and FILE_DESCRIPTION-only fallback. |
| **IGES healing** | `geometry/iges.HealingStats` | `is_watertight` and `topology_label` for default, solid-only, mixed, loose faces; mutable accumulation. |
| **Scene model utils** | `domain/scene_model/utils` | `offset_mesh` / `offset_edges`; `merge_meshes` / `merge_edges_list` (empty, single, reindex); `transform_mesh` / `transform_edges` (identity, translation, rotation with renormalized normals, zero-length normal fallback); `build_grid_placement` (1×1, 2×2). |
| **Model summary** | `domain/services/model_summary.compute_model_summary()` | Empty assembly; single instance; nested assemblies; shared part (parts count = 1); mixed tree face/edge/vertex counts. |
| **File metadata** | `domain/model/file_metadata` | `FileMetadata.format_file_size()` (B, KB, MB, None); `ModelSummary` defaults and explicit values. |
| **Effective visual** | `domain/model/assembly.ComponentInstance.effective_visual()` | No override → part visual; color override → override color + base transparency. |
| **Material service** | `domain/services/material_service` | `resolve_material` (instance → parent → part → None); `compute_instance_mass` / `compute_assembly_mass`; `build_parent_chain` (root-level, one and two levels deep, exclude root). |
| **Boundary edges** | `infrastructure/panda3d/boundary_edges` | `boundary_polylines` (empty, single triangle, two triangles); `face_boundary_polylines` (out of range, single face loop); `build_boundary_to_brep_map` (match, no match, midpoint disambiguation). |
| **Part geometry** | `infrastructure/panda3d/part_geometry` | `has_transparency` (default opaque/transparent, face colors, None entries). |
| **Highlight manager** | `infrastructure/panda3d/highlight_manager` | `build_highlight` (instance cache miss early return; instance selection no overlay); `clear_highlight` (per-parent isolation); `_build_face_geom` (out of range, valid face). |
| **Picking** | `infrastructure/panda3d/pick_registry`, `pick_buffer` | `PickRegistry.color_to_id` / `id_to_color` roundtrip; `PickBuffer._read_pixel` (bounds, BGRA, Y-flip); `PickBuffer._scan_window` (circular radius, dist_sq, background exclusion). Skips when Panda3D is not installed. |

---

## Integration tests

| Area | What is tested |
|------|----------------|
| **STEP loading** | `load_model(path)` and `load_step_as_assembly(path)` on files in `resources/step_files/` (Xcelite Pliers.step, Netzsch .stp); Assembly with `file_metadata`, `model_summary`; `parse_step_header` on resource file; part definitions and BRep on instances. |
| **IGES loading** | `load_model(path)` on files in `resources/iges_files/` (Xcelite Pliers.iges); Assembly with `file_metadata`, `model_summary`; `load_iges_healed_bodies` returns bodies, face colors, and `HealingStats`; instances have part.brep and part.mesh. |
| **load_model dispatch** | `.step` / `.stp` → STEP loader; `.iges` → IGES loader; unsupported extension raises `ValueError`; nonexistent file raises. |

Tests skip with a message if a resource file is missing (e.g. in CI without committed assets).

---

## What is not tested

- Pydantic or Python built-ins.
- GUI (main window, viewport, controllers) — would require Qt and Panda3D display.
- End-to-end (load file → render in viewport) — out of scope; integration tests cover load → Assembly only.

---

## Adding tests

1. Prefer pure logic and small, focused tests.
2. Use `tests/unit/<layer>/test_<module>.py` and classes `Test*` for grouping.
3. Reuse fixtures from `conftest.py`; add new fixtures there if shared.
4. Avoid testing third-party behaviour; mock only when necessary to isolate our code.
