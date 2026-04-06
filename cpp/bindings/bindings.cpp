#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <QGuiApplication>
#include "render/viewport.h"

namespace py = pybind11;

static Viewport* s_viewport = nullptr;

PYBIND11_MODULE(olp_renderer, m) {
    m.doc() = "Minimal 3D viewport for robotics OLP";

    m.def("create_viewport", []() -> uintptr_t {
        s_viewport = new Viewport();
        return reinterpret_cast<uintptr_t>(static_cast<QWindow*>(s_viewport));
    }, "Create the bgfx viewport QWindow and return its pointer for embedding.");

    m.def("set_shader_dir", [](const std::string& dir) {
        if (s_viewport)
            s_viewport->setShaderDir(dir);
    }, py::arg("shader_dir"));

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

    m.def("fit_all", []() {
        if (s_viewport)
            s_viewport->fitAll();
    });

    m.def("shutdown", []() {
        if (s_viewport) {
            s_viewport->shutdown();
            s_viewport = nullptr;
        }
    });

    // Standalone mode (for run_mesh.py and other test scripts)
    m.def("init", [](const std::string& shader_dir) {
        if (!qApp) {
            static int    argc = 1;
            static char   arg0[] = "olp";
            static char*  argv[] = {arg0, nullptr};
            new QGuiApplication(argc, argv);
        }
        s_viewport = new Viewport();
        s_viewport->resize(800, 600);

        if (!shader_dir.empty())
            s_viewport->setShaderDir(shader_dir);

        s_viewport->show();
    },
    py::arg("shader_dir") = std::string());

    m.def("run", []() {
        auto* app = qApp;
        if (app)
            app->exec();
    });
}
