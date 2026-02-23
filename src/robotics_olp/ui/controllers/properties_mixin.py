"""Properties panel: section-based display for file metadata, assemblies, instances, topology."""

from __future__ import annotations

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.file_metadata import FileMetadata
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.model_summary import compute_model_summary
from robotics_olp.domain.services.material_service import (
    compute_assembly_bbox,
    compute_assembly_mass,
    compute_assembly_volume,
    compute_instance_mass,
    resolve_material,
)
from robotics_olp.ui.utils import format_number
from robotics_olp.ui.widgets.property_section import PropertySection


class PropertiesMixin:
    """Mixin providing property panel population for file metadata and pick results."""

    @staticmethod
    def _fmt(value: float | None, decimals: int = 3, unit: str = "") -> str:
        return format_number(value, decimals, unit)

    def _show_root_or_empty(self) -> None:
        """Show file metadata when nothing selected, if root has it."""
        panel = self._window.property_panel
        panel.clear()
        if self._assembly is not None and self._assembly.file_metadata is not None:
            self._build_file_properties(self._assembly, is_root=True)
        else:
            pass  # empty panel

    def _show_file_metadata(self, assembly: Assembly) -> None:
        """Populate property panel for root or sub-assembly selection."""
        panel = self._window.property_panel
        panel.clear()
        is_root = assembly.file_metadata is not None
        self._build_file_properties(assembly, is_root=is_root)

    def _build_file_properties(self, assembly: Assembly, *, is_root: bool) -> None:
        """Build sections for root assembly (file info) or sub-assembly."""
        if is_root and assembly.file_metadata is not None:
            self._add_file_information_section(assembly.file_metadata)
        self._add_structure_section(assembly)
        if is_root:
            self._add_root_physical_section(assembly)
            self._add_root_geometry_section(assembly)
        else:
            self._add_subassembly_physical_section(assembly)
            self._add_subassembly_geometry_section(assembly)

    def _add_file_information_section(self, meta: FileMetadata) -> None:
        """File name, type, schema, authoring system, units, etc."""
        section = PropertySection("File Information")
        section.add_row("File name", meta.file_name)
        section.add_row("Schema", meta.step_schema or "—")
        section.add_row("Authoring system", meta.authoring_system or "—")
        section.add_row("Units", meta.units or "—")
        if meta.export_date is not None:
            section.add_row("Export date", meta.export_date.strftime("%Y-%m-%d %H:%M"))
        else:
            section.add_row("Export date", "—")
        section.add_row("Author", meta.author or "—")
        section.add_row("Organization", meta.organization or "—")
        section.add_row("File size", meta.format_file_size())
        self._window.property_panel.add_section(section)

    def _add_structure_section(self, assembly: Assembly) -> None:
        """Assemblies, parts, instances, faces, edges, vertices."""
        summary = assembly.model_summary
        if summary is None:
            summary = compute_model_summary(assembly)
        section = PropertySection("Structure")
        section.add_row("Assemblies", f"{summary.assemblies:,}")
        section.add_row("Parts", f"{summary.parts:,}")
        section.add_row("Instances", f"{summary.instances:,}")
        section.add_row("Faces", f"{summary.faces:,}")
        section.add_row("Edges", f"{summary.edges:,}")
        section.add_row("Vertices", f"{summary.vertices:,}")
        self._window.property_panel.add_section(section)

    def _add_root_physical_section(self, assembly: Assembly) -> None:
        """Total mass and volume for root (when available)."""
        section = PropertySection("Physical Properties")
        parent_chain = self._get_assembly_parent_chain(assembly)
        mass = compute_assembly_mass(assembly, parent_chain)
        if mass is not None:
            if mass < 1.0:
                section.add_row("Total Mass", self._fmt(mass * 1000, 2, "g"))
            else:
                section.add_row("Total Mass", self._fmt(mass, 3, "kg"))
        else:
            section.add_row("Total Mass", "—")
        vol_m3 = compute_assembly_volume(assembly)
        if vol_m3 is not None:
            vol_cm3 = vol_m3 * 1e6
            section.add_row("Total Volume", self._fmt(vol_cm3, 2, "cm³"))
        else:
            section.add_row("Total Volume", "—")
        self._window.property_panel.add_section(section)

    def _add_root_geometry_section(self, assembly: Assembly) -> None:
        """Overall bounding box for root."""
        section = PropertySection("Geometric Properties")
        parent_chain = self._get_assembly_parent_chain(assembly)
        bbox = compute_assembly_bbox(assembly, parent_chain)
        if bbox is not None:
            lo, hi = bbox
            dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            dim_str = f"{self._fmt(dx)} x {self._fmt(dy)} x {self._fmt(dz)} mm"
            section.add_row("Bounding Box", dim_str)
        else:
            section.add_row("Bounding Box", "—")
        self._window.property_panel.add_section(section)

    def _add_subassembly_physical_section(self, assembly: Assembly) -> None:
        """Total mass and volume for subtree."""
        section = PropertySection("Physical Properties")
        parent_chain = self._get_assembly_parent_chain(assembly)
        mass = compute_assembly_mass(assembly, parent_chain)
        if mass is not None:
            if mass < 1.0:
                section.add_row("Total Mass", self._fmt(mass * 1000, 2, "g"))
            else:
                section.add_row("Total Mass", self._fmt(mass, 3, "kg"))
        else:
            section.add_row("Total Mass", "—")
        vol_m3 = compute_assembly_volume(assembly)
        if vol_m3 is not None:
            vol_cm3 = vol_m3 * 1e6
            section.add_row("Total Volume", self._fmt(vol_cm3, 2, "cm³"))
        else:
            section.add_row("Total Volume", "—")
        self._window.property_panel.add_section(section)

    def _add_subassembly_geometry_section(self, assembly: Assembly) -> None:
        """Bounding box for subtree."""
        section = PropertySection("Geometric Properties")
        parent_chain = self._get_assembly_parent_chain(assembly)
        bbox = compute_assembly_bbox(assembly, parent_chain)
        if bbox is not None:
            lo, hi = bbox
            dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            dim_str = f"{self._fmt(dx)} x {self._fmt(dy)} x {self._fmt(dz)} mm"
            section.add_row("Bounding Box", dim_str)
        else:
            section.add_row("Bounding Box", "—")
        self._window.property_panel.add_section(section)

    def _show_pick_result(self, result: PickResult | None) -> None:
        panel = self._window.property_panel
        panel.clear()

        if result is None:
            self._set_selected_tree_item(None)
            self._window.assembly_tree.clearSelection()
            self._window.widget.statusBar().showMessage("No selection", 3000)
            return

        self._select_tree_instance(result.instance_id)
        self._set_selected_tree_item(self._instance_items.get(result.instance_id))
        instance = self._find_instance(result.instance_id)

        if result.mode == PickMode.INSTANCE:
            self._build_instance_properties(instance)
        elif result.mode == PickMode.FACE and result.face_index is not None:
            self._build_face_properties(instance, result.face_index)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            self._build_edge_properties(instance, result.edge_index)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            self._build_vertex_properties(instance, result.vertex_index)

        status = f"Picked: {result.mode.name}"
        if result.face_index is not None:
            status += f" face {result.face_index}"
        self._window.widget.statusBar().showMessage(status, 5000)

    def _build_instance_properties(self, instance: ComponentInstance | None) -> None:
        """Build General, Physical, Geometry, Model Information sections for instance."""
        if instance is None:
            section = PropertySection("Instance")
            section.add_row("Status", "(not found)")
            self._window.property_panel.add_section(section)
            return

        # Physical
        phys = PropertySection("Physical Properties")
        parent_chain = self._get_parent_chain(instance)
        material = resolve_material(instance, parent_chain)
        if material is not None:
            phys.add_row("Material", material.name)
            phys.add_row("Density", self._fmt(material.density, 1, "kg/m³"))
            mass = compute_instance_mass(instance, parent_chain)
            if mass is not None:
                if mass < 1.0:
                    phys.add_row("Mass", self._fmt(mass * 1000, 2, "g"))
                else:
                    phys.add_row("Mass", self._fmt(mass, 3, "kg"))
            phys.add_row("Metallic", f"{material.metallic:.2f}")
            phys.add_row("Roughness", f"{material.roughness:.2f}")
        else:
            phys.add_row("Material", "—")
        if instance.part.volume_m3 is not None:
            vol_cm3 = instance.part.volume_m3 * 1e6
            phys.add_row("Volume", self._fmt(vol_cm3, 2, "cm³"))
        else:
            phys.add_row("Volume", self._fmt(instance.part.mesh.volume(), 2, "mm³"))
        self._window.property_panel.add_section(phys)

        # Geometry
        geom = PropertySection("Geometric Properties")
        mesh = instance.part.mesh
        bbox = mesh.bounding_box()
        if bbox is not None:
            lo, hi = bbox
            dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            dim_str = f"{self._fmt(dx)} x {self._fmt(dy)} x {self._fmt(dz)} mm"
            geom.add_row("Bounding Box", dim_str)
        geom.add_row("Surface Area", self._fmt(mesh.surface_area(), 2, "mm²"))
        self._window.property_panel.add_section(geom)

        # Model Information
        model_info = PropertySection("Model Information")
        model_info.add_row("Body Type", instance.part.metadata.get("body_type", "—"))
        model_info.add_row("Watertight", instance.part.metadata.get("watertight", "—"))
        self._window.property_panel.add_section(model_info)

    def _build_face_properties(
        self,
        instance: ComponentInstance | None,
        face_index: int,
    ) -> None:
        """Build Geometry section for face."""
        section = PropertySection("Geometry")
        if instance is None:
            section.add_row("Face", f"#{face_index}")
            self._window.property_panel.add_section(section)
            return
        brep = instance.part.brep
        if face_index >= len(brep.faces):
            section.add_row("Face", f"#{face_index}")
            self._window.property_panel.add_section(section)
            return
        face = brep.faces[face_index]
        section.add_row("Surface Type", face.surface_type)
        section.add_row("Area", self._fmt(face.area, 3, "mm²"))
        if face.radius is not None:
            section.add_row("Radius", self._fmt(face.radius, 3, "mm"))
        self._window.property_panel.add_section(section)

    def _build_edge_properties(
        self,
        instance: ComponentInstance | None,
        edge_index: int,
    ) -> None:
        """Build Geometry section for edge."""
        section = PropertySection("Geometry")
        if instance is None:
            section.add_row("Edge", f"#{edge_index}")
            self._window.property_panel.add_section(section)
            return
        brep_idx = self._viewer.resolve_brep_edge_index(instance.part, edge_index)
        if brep_idx is not None and brep_idx < len(instance.part.brep.edges):
            edge = instance.part.brep.edges[brep_idx]
            section.add_row("Curve Type", edge.curve_type)
            section.add_row("Length", self._fmt(edge.length, 3, "mm"))
            if edge.radius is not None:
                section.add_row("Radius", self._fmt(edge.radius, 3, "mm"))
        else:
            section.add_row("Edge", f"#{edge_index} (no B-Rep match)")
        self._window.property_panel.add_section(section)

    def _build_vertex_properties(
        self,
        instance: ComponentInstance | None,
        vertex_index: int,
    ) -> None:
        """Build Geometry section for vertex."""
        section = PropertySection("Geometry")
        if instance is None:
            section.add_row("Vertex", f"#{vertex_index}")
            self._window.property_panel.add_section(section)
            return
        brep = instance.part.brep
        if vertex_index < len(brep.vertices):
            v = brep.vertices[vertex_index]
            x, y, z = v.position
            section.add_row("Coordinates", f"({x:.3f}, {y:.3f}, {z:.3f})")
        else:
            section.add_row("Vertex", f"#{vertex_index}")
        self._window.property_panel.add_section(section)
