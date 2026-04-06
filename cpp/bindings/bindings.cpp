#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <QGuiApplication>
#include "render/viewport.h"

namespace py = pybind11;

static QGuiApplication* s_app = nullptr;
static Viewport* s_viewport = nullptr;

PYBIND11_MODULE(olp_renderer, m) {
    m.doc() = "Minimal 3D viewport for robotics OLP";

    m.def("init", [](const std::string& shader_dir) {
        static int    argc = 1;
        static char   arg0[] = "olp";
        static char*  argv[] = {arg0, nullptr};

        s_app = new QGuiApplication(argc, argv);
        s_viewport = new Viewport();

        if (!shader_dir.empty())
            s_viewport->setShaderDir(shader_dir);

        s_viewport->show();
    },
    py::arg("shader_dir") = std::string());

    m.def("load_mesh", [](std::vector<float> vertices,
                          std::vector<float> normals,
                          std::vector<uint32_t> indices) {
        if (s_viewport)
            s_viewport->loadMesh(std::move(vertices),
                                 std::move(normals),
                                 std::move(indices));
    },
    py::arg("vertices"),
    py::arg("normals"),
    py::arg("indices"));

    m.def("run", []() {
        if (s_app)
            s_app->exec();
    });
}
