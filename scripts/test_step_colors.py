#!/usr/bin/env python3
"""Test STEP color extraction including name attribute from OCC."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from OCC.Core.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCC.Core.TDF import TDF_Label, TDF_LabelSequence
from OCC.Core.TDataStd import TDataStd_Name
from OCC.Core.XCAFDoc import (
    XCAFDoc_Color,
    XCAFDoc_ColorCurv,
    XCAFDoc_ColorGen,
    XCAFDoc_ColorSurf,
    XCAFDoc_ColorTool,
    XCAFDoc_DocumentTool,
    XCAFDoc_ShapeTool,
)
from OCC.Core.STEPCAFControl import STEPCAFControl_Reader
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods


def _rgba_from_quantity(c) -> tuple[float, float, float, float]:
    rgb = c.GetRGB()
    r, g, b = rgb.Values(Quantity_TOC_sRGB)
    return (r, g, b, c.Alpha())


def _get_label_name(label: TDF_Label) -> str | None:
    """Get TDataStd_Name from label if present."""
    try:
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID(), attr):
            return attr.Get().ToExtString()
    except Exception:
        pass
    return None


def _get_color_from_color_table_label(label: TDF_Label) -> Quantity_ColorRGBA | None:
    """Get color from a color table label via XCAFDoc_Color attribute.

    Color table labels store the actual color in XCAFDoc_Color; GetColor(label, type, c)
    expects shape labels with color references, not color table labels.
    """
    try:
        from OCC.Core.TDF import TDF_AttributeIterator

        it = TDF_AttributeIterator(label)
        while it.More():
            attr = it.Value()
            xc = XCAFDoc_Color.DownCast(attr)
            if xc is not None:
                return xc.GetColorRGBA()
            it.Next()
    except Exception:
        pass
    return None


def _iter_instances(assembly):
    """Recursively yield ComponentInstance from assembly tree."""
    from robotics_olp.domain.model.assembly import Assembly, ComponentInstance

    for node in assembly.nodes:
        if isinstance(node, ComponentInstance):
            yield node
        elif isinstance(node, Assembly):
            yield from _iter_instances(node)


def main():
    path = Path("/Users/fredrik/Downloads/Xcelite L4G Pliers.step")
    if not path.exists():
        print(f"File not found: {path}")
        return 1

    doc = TDocStd_Document("MDTV-XCAF")
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    if reader.ReadFile(str(path)) != 1:
        print("Failed to read STEP file")
        return 1

    reader.Transfer(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    # Get all color labels from the color table
    color_labels = TDF_LabelSequence()
    color_tool.GetColors(color_labels)

    print("=== Color table (Colors section) ===")
    print(f"Total color definitions: {color_labels.Length()}")
    for i in range(1, color_labels.Length() + 1):
        lab = color_labels.Value(i)
        lab_name = _get_label_name(lab)
        c = _get_color_from_color_table_label(lab)
        if c is not None:
            rgba = _rgba_from_quantity(c)
            print(f"  Color {i}: RGB={rgba[:3]}, name on label={lab_name!r}")
        else:
            print(f"  Color {i}: (no XCAFDoc_Color attr), name on label={lab_name!r}")

    # Traverse shapes and get face colors + their color labels
    print("\n=== Shape/face colors (first few) ===")
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    face_count = 0
    seen_color_labels = set()

    for i in range(1, min(labels.Length() + 1, 4)):  # Limit to first 3 top shapes
        lab = labels.Value(i)
        shape = shape_tool.GetShape(lab)
        shape_name = _get_label_name(lab)
        print(f"\nShape {i}: name={shape_name!r}")

        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More() and face_count < 10:
            face = topods.Face(exp.Current())
            sub_label = TDF_Label()
            if shape_tool.FindSubShape(lab, face, sub_label):
                c = Quantity_ColorRGBA()
                color_label = TDF_Label()
                # Try to get color label
                if color_tool.GetColor(sub_label, XCAFDoc_ColorSurf, c):
                    rgba = _rgba_from_quantity(c)
                    # Get the color table label - FindColor by value
                    color_lab = color_tool.FindColor(c)
                    if not color_lab.IsNull():
                        key = color_lab.Tag()
                        if key not in seen_color_labels:
                            seen_color_labels.add(key)
                            color_name = _get_label_name(color_lab)
                            print(f"  Face {face_count}: RGB={rgba[:3]}, color_label name={color_name!r}")
                    else:
                        print(f"  Face {face_count}: RGB={rgba[:3]} (no color table label)")
                elif color_tool.GetColor(sub_label, XCAFDoc_ColorGen, c):
                    rgba = _rgba_from_quantity(c)
                    print(f"  Face {face_count}: RGB={rgba[:3]} (ColorGen)")
            exp.Next()
            face_count += 1

    # Load via robotics_olp and show part colors
    print("\n=== Via robotics_olp load_model ===")
    try:
        from robotics_olp.app.services.model_loader import load_model
        from robotics_olp.config.models import AppConfig
        config = AppConfig()
        assembly = load_model(str(path), config=config.cad)
        if assembly:
            for inst in _iter_instances(assembly):
                fc = inst.part.face_colors
                print(f"  Part {inst.part.id.hex[:8]}: default={inst.part.visual.color[:3]}, face_colors={len(fc) if fc else 0} faces")
                if fc:
                    unique = list({c for c in fc if c is not None})
                    print(f"    Unique face colors: {len(unique)}")
                    for j, c in enumerate(unique[:3]):
                        print(f"      {c}")
    except Exception as e:
        print(f"  load_model failed: {e}")

    # Also try Quantity_Color.Name() for nearest OCC name
    print("\n=== Quantity_Color.Name() (nearest OCC enum) for first color ===")
    if color_labels.Length() >= 1:
        lab = color_labels.Value(1)
        c = _get_color_from_color_table_label(lab)
        if c is not None:
            qc = c.GetRGB()
            r, g, b = qc.Values(Quantity_TOC_sRGB)
            try:
                name_enum = Quantity_Color.Name(r, g, b)
                name_str = Quantity_Color.StringName(name_enum)
                print(f"  RGB -> nearest OCC name: {name_str}")
            except Exception as e:
                print(f"  Error: {e}")
        else:
            print("  (no color on first color table label)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
