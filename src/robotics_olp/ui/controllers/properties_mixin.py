"""Properties table: file metadata, model summary, pick result (instance/face/edge/vertex)."""

from __future__ import annotations

from PySide6.QtWidgets import QTableWidgetItem

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.model_summary import compute_model_summary
from robotics_olp.domain.services.material_service import (
    compute_instance_mass,
    resolve_material,
)


class PropertiesMixin:
    """Mixin providing property table population for file metadata and pick results."""

    @staticmethod
    def _fmt(value: float | None, decimals: int = 3, unit: str = "") -> str:
        if value is None:
            return "—"
        s = f"{value:.{decimals}f}"
        return f"{s} {unit}".strip()

    def _show_root_or_empty(self) -> None:
        """Show file metadata when nothing selected, if root has it."""
        if self._assembly is not None and self._assembly.file_metadata is not None:
            self._show_file_metadata(self._assembly)
        else:
            self._window.properties_table.setRowCount(0)

    def _show_file_metadata(self, assembly: Assembly) -> None:
        """Populate property table with File Information and Model Summary."""
        props: list[tuple[str, str]] = []
        meta = assembly.file_metadata
        summary = assembly.model_summary

        if meta is not None:
            props.append(("File name", meta.file_name))
            props.append(("Schema", meta.step_schema or "—"))
            props.append(("Authoring system", meta.authoring_system or "—"))
            if meta.export_date is not None:
                props.append(("Export date", meta.export_date.strftime("%Y-%m-%d %H:%M")))
            else:
                props.append(("Export date", "—"))
            props.append(("Author", meta.author or "—"))
            props.append(("Organization", meta.organization or "—"))
            props.append(("File size", meta.format_file_size()))
            props.append(("", ""))  # separator

        if summary is None:
            summary = compute_model_summary(assembly)
        props.append(("Assemblies", f"{summary.assemblies:,}"))
        props.append(("Parts", f"{summary.parts:,}"))
        props.append(("Instances", f"{summary.instances:,}"))
        props.append(("Faces", f"{summary.faces:,}"))
        props.append(("Edges", f"{summary.edges:,}"))
        props.append(("Vertices", f"{summary.vertices:,}"))

        self._fill_table(props)

    def _show_pick_result(self, result: PickResult | None) -> None:
        table = self._window.properties_table
        table.setRowCount(0)

        if result is None:
            self._set_selected_tree_item(None)
            self._window.assembly_tree.clearSelection()
            self._window.widget.statusBar().showMessage("No selection", 3000)
            return

        self._select_tree_instance(result.instance_id)
        self._set_selected_tree_item(self._instance_items.get(result.instance_id))
        instance = self._find_instance(result.instance_id)

        props: list[tuple[str, str]] = []

        if result.mode == PickMode.INSTANCE:
            self._props_for_instance(props, instance)
        elif result.mode == PickMode.FACE and result.face_index is not None:
            self._props_for_face(props, instance, result.face_index)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            self._props_for_edge(props, instance, result.edge_index)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            self._props_for_vertex(props, instance, result.vertex_index)

        self._fill_table(props)

        status = f"Picked: {result.mode.name}"
        if result.face_index is not None:
            status += f" face {result.face_index}"
        self._window.widget.statusBar().showMessage(status, 5000)

    def _props_for_instance(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
    ) -> None:
        if instance is None:
            props.append(("Instance", "(not found)"))
            return
        name = instance.name or instance.part.metadata.get("name", "—")
        props.append(("Name", name))

        mesh = instance.part.mesh
        bbox = mesh.bounding_box()
        if bbox is not None:
            lo, hi = bbox
            dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            props.append(("Dimensions", f"{self._fmt(dx)} x {self._fmt(dy)} x {self._fmt(dz)} mm"))

        if instance.part.volume_m3 is not None:
            vol_cm3 = instance.part.volume_m3 * 1e6
            props.append(("Volume", self._fmt(vol_cm3, 2, "cm³")))
        else:
            props.append(("Volume", self._fmt(mesh.volume(), 2, "mm³")))

        props.append(("Surface Area", self._fmt(mesh.surface_area(), 2, "mm²")))

        parent_chain = self._get_parent_chain(instance)
        material = resolve_material(instance, parent_chain)
        if material is not None:
            props.append(("Material", material.name))
            props.append(("Density", self._fmt(material.density, 1, "kg/m³")))
            props.append(("Metallic", f"{material.metallic:.2f}"))
            props.append(("Roughness", f"{material.roughness:.2f}"))
            mass = compute_instance_mass(instance, parent_chain)
            if mass is not None:
                if mass < 1.0:
                    props.append(("Mass", self._fmt(mass * 1000, 2, "g")))
                else:
                    props.append(("Mass", self._fmt(mass, 3, "kg")))
        else:
            props.append(("Material", "—"))

    def _props_for_face(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        face_index: int,
    ) -> None:
        if instance is None:
            props.append(("Face", f"#{face_index}"))
            return
        brep = instance.part.brep
        if face_index < len(brep.faces):
            face = brep.faces[face_index]
            props.append(("Type", face.surface_type))
            props.append(("Area", self._fmt(face.area, 3, "mm²")))
            if face.radius is not None:
                props.append(("Radius", self._fmt(face.radius, 3, "mm")))
        else:
            props.append(("Face", f"#{face_index}"))

    def _props_for_edge(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        edge_index: int,
    ) -> None:
        if instance is None:
            props.append(("Edge", f"#{edge_index}"))
            return
        brep_idx = self._viewer.resolve_brep_edge_index(instance.part, edge_index)
        if brep_idx is not None and brep_idx < len(instance.part.brep.edges):
            edge = instance.part.brep.edges[brep_idx]
            props.append(("Type", edge.curve_type))
            props.append(("Length", self._fmt(edge.length, 3, "mm")))
            if edge.radius is not None:
                props.append(("Radius", self._fmt(edge.radius, 3, "mm")))
        else:
            props.append(("Edge", f"#{edge_index} (no B-Rep match)"))

    def _props_for_vertex(
        self,
        props: list[tuple[str, str]],
        instance: ComponentInstance | None,
        vertex_index: int,
    ) -> None:
        if instance is None:
            props.append(("Vertex", f"#{vertex_index}"))
            return
        brep = instance.part.brep
        if vertex_index < len(brep.vertices):
            v = brep.vertices[vertex_index]
            x, y, z = v.position
            props.append(("Position", f"({x:.3f}, {y:.3f}, {z:.3f})"))
        else:
            props.append(("Vertex", f"#{vertex_index}"))

    def _fill_table(self, props: list[tuple[str, str]]) -> None:
        table = self._window.properties_table
        table.setRowCount(len(props))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Property", "Value"])
        for row, (key, value) in enumerate(props):
            table.setItem(row, 0, QTableWidgetItem(key))
            table.setItem(row, 1, QTableWidgetItem(value))
