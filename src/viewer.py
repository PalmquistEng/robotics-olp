import math

from direct.filter.CommonFilters import CommonFilters
from direct.filter.FilterManager import FilterManager
from panda3d.core import Shader, Texture
from panda3d.core import loadPrcFileData, AntialiasAttrib, LineSegs

loadPrcFileData("", "load-display pandagl")
loadPrcFileData("", "gl-version 3 2")

# Enable 4x MSAA
loadPrcFileData("", "framebuffer-multisample 1")
loadPrcFileData("", "multisamples 4")

from direct.showbase.ShowBase import ShowBase

from panda3d.core import Geom, GeomNode, GeomTriangles
from panda3d.core import GeomVertexFormat, GeomVertexData
from panda3d.core import GeomVertexWriter
from panda3d.core import NodePath
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopoDS import TopoDS_Face
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopLoc import TopLoc_Location
from panda3d.core import DirectionalLight, AmbientLight, Vec4
from panda3d.core import Material


class PandaViewer(ShowBase):
    def __init__(self, shape):
        ShowBase.__init__(self)

        self.render.setAntialias(AntialiasAttrib.MAuto)


        self.disableMouse()
        self.camera.setPos(200, -300, 200)
        self.camera.lookAt(0, 0, 0)
        self.render_shape(shape)

        # Ambient light
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.6, 0.6, 0.6, 1))
        self.render.setLight(self.render.attachNewNode(ambient))

        headlight = DirectionalLight("headlight")
        headlight.setColor(Vec4(0.8, 0.8, 0.8, 1))
        headlight_np = self.camera.attachNewNode(headlight)
        self.render.setLight(headlight_np)

        self.add_grid()

        # Directional light
        dlight = DirectionalLight("dlight")
        dlight.setColor(Vec4(0.8, 0.8, 0.8, 1))
        dlight_np = self.render.attachNewNode(dlight)
        dlight_np.setHpr(45, -45, 0)
        self.render.setLight(dlight_np)

        self.accept("w", self.toggle_wireframe)
        self.setBackgroundColor(0.95, 0.95, 0.97, 1)

        self.cam_target = self.render.attachNewNode("cam_target")
        self.cam_target.setPos(0, 0, 50)

        self.cam_distance = 400
        self.cam_pitch = -30
        self.cam_yaw = 45

        self.update_camera()

        # Initialize interaction state
        self.action = None
        self.last_mouse_pos = None

        self.accept("wheel_up", self.zoom_in)
        self.accept("wheel_down", self.zoom_out)

        self.taskMgr.add(self.mouse_task, "mouse_task")

    def toggle_wireframe(self):
        self.toggleWireframe()


    def render_shape(self, shape):
        format = GeomVertexFormat.getV3n3()
        vdata = GeomVertexData("mesh", format, Geom.UHStatic)
        vertex = GeomVertexWriter(vdata, "vertex")
        triangles = GeomTriangles(Geom.UHStatic)
        normal = GeomVertexWriter(vdata, "normal")

        exp = TopExp_Explorer(shape, TopAbs_FACE)
        vert_count = 0

        while exp.More():
            face = topods.Face(exp.Current())
            loc = TopLoc_Location()
            triangulation = BRep_Tool.Triangulation(face, loc)

            if triangulation:
                for i in range(1, triangulation.NbNodes() + 1):
                    p = triangulation.Node(i)
                    vertex.addData3(p.X(), p.Y(), p.Z())

                    if triangulation.HasNormals():
                        n = triangulation.Normal(i)
                        normal.addData3(n.X(), n.Y(), n.Z())
                    else:
                        normal.addData3(0, 0, 1)

                for i in range(1, triangulation.NbTriangles() + 1):
                    tri = triangulation.Triangle(i)
                    from OCC.Core.TopAbs import TopAbs_REVERSED

                    i1, i2, i3 = tri.Get()

                    if face.Orientation() == TopAbs_REVERSED:
                        triangles.addVertices(
                            vert_count + i1 - 1,
                            vert_count + i3 - 1,
                            vert_count + i2 - 1
                        )
                    else:
                        triangles.addVertices(
                            vert_count + i1 - 1,
                            vert_count + i2 - 1,
                            vert_count + i3 - 1
                        )

                vert_count += triangulation.NbNodes()

            exp.Next()

        geom = Geom(vdata)
        geom.addPrimitive(triangles)
        node = GeomNode("occ_mesh")
        node.addGeom(geom)

        self.render.attachNewNode(node)
        nodepath = self.render.attachNewNode(node)
        nodepath.setColor(0.6, 0.7, 0.9, 1)
        nodepath.setTwoSided(True)

        wire = nodepath.copyTo(self.render)
        wire.setRenderModeWireframe()
        wire.setColor(0, 0, 0, 1)
        wire.setRenderModeThickness(1)
        wire.setLightOff()
        wire.setDepthWrite(False)  # 👈 critical
        wire.setDepthTest(True)
        wire.setBin("fixed", 10)  # render after solid

        mat = Material()
        mat.setDiffuse((0.75, 0.75, 0.78, 1))
        mat.setSpecular((0.4, 0.4, 0.4, 1))
        mat.setShininess(50.0)

    def add_grid(self, size=1000, step=50, major_step=200):
        lines = LineSegs()
        lines.setThickness(1)

        half = size // 2

        for x in range(-half, half + step, step):
            if x % major_step == 0:
                lines.setColor(Vec4(0.6, 0.6, 0.6, 1))
            else:
                lines.setColor(Vec4(0.8, 0.8, 0.8, 1))

            lines.moveTo(x, -half, 0)
            lines.drawTo(x, half, 0)

        for y in range(-half, half + step, step):
            if y % major_step == 0:
                lines.setColor(Vec4(0.6, 0.6, 0.6, 1))
            else:
                lines.setColor(Vec4(0.8, 0.8, 0.8, 1))

            lines.moveTo(-half, y, 0)
            lines.drawTo(half, y, 0)

        node = lines.create()
        grid = self.render.attachNewNode(node)
        grid.setLightOff()


    def update_camera(self):
        rad_pitch = math.radians(self.cam_pitch)
        rad_yaw = math.radians(self.cam_yaw)

        x = self.cam_distance * math.cos(rad_pitch) * math.sin(rad_yaw)
        y = -self.cam_distance * math.cos(rad_pitch) * math.cos(rad_yaw)
        z = self.cam_distance * math.sin(rad_pitch)

        self.camera.setPos(
            self.cam_target.getX() + x,
            self.cam_target.getY() + y,
            self.cam_target.getZ() + z
        )
        self.camera.lookAt(self.cam_target)

    def zoom_in(self):
        self.cam_distance *= 0.9
        self.update_camera()

    def zoom_out(self):
        self.cam_distance *= 1.1
        self.update_camera()

    def mouse_task(self, task):

        if not self.mouseWatcherNode.hasMouse():
            return task.cont

        m = self.mouseWatcherNode.getMouse()
        mouse = (m.getX(), m.getY())

        # Determine action from button state
        if self.mouseWatcherNode.isButtonDown("mouse1"):
            action = "orbit"
        elif self.mouseWatcherNode.isButtonDown("mouse3"):
            action = "pan"
        else:
            self.last_mouse_pos = None
            return task.cont

        if self.last_mouse_pos is not None:
            dx = mouse[0] - self.last_mouse_pos[0]
            dy = mouse[1] - self.last_mouse_pos[1]

            if action == "orbit":
                self.cam_yaw += dx * 200
                self.cam_pitch -= dy * 200
                self.cam_pitch = max(-89, min(89, self.cam_pitch))

            elif action == "pan":
                mat = self.camera.getMat(self.render)
                right = mat.getRow3(0)
                up = mat.getRow3(2)

                scale = self.cam_distance * 0.2

                self.cam_target.setPos(
                    self.cam_target.getPos()
                    - right * dx * scale
                    + up * dy * scale
                )

            self.update_camera()

        self.last_mouse_pos = mouse

        return task.cont
