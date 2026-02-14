from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh


def create_box():
    shape = BRepPrimAPI_MakeBox(100, 100, 100).Shape()
    BRepMesh_IncrementalMesh(shape, 0.5)
    return shape