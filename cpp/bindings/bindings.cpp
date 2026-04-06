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

    // ── Instanced scene API (preferred) ──

    m.def("begin_scene", []() {
        if (s_viewport)
            s_viewport->beginScene();
    });

    m.def("register_mesh", [](uint32_t meshId,
                              std::vector<float> vertices,
                              std::vector<float> normals,
                              std::vector<uint32_t> indices) {
        if (s_viewport)
            s_viewport->registerMesh(meshId,
                                     std::move(vertices),
                                     std::move(normals),
                                     std::move(indices));
    },
    py::arg("mesh_id"),
    py::arg("vertices"),
    py::arg("normals"),
    py::arg("indices"));

    m.def("add_instance", [](uint32_t instanceId, uint32_t meshId,
                             std::vector<float> transform) {
        if (s_viewport)
            s_viewport->addInstance(instanceId, meshId, transform);
    },
    py::arg("instance_id"),
    py::arg("mesh_id"),
    py::arg("transform"));

    m.def("end_scene", []() {
        if (s_viewport)
            s_viewport->endScene();
    });

    // ── Runtime mutation (no rebuild) ──

    m.def("add_instance_runtime", [](uint32_t instanceId, uint32_t meshId,
                                     std::vector<float> transform) {
        if (s_viewport)
            s_viewport->addInstanceRuntime(instanceId, meshId, transform);
    },
    py::arg("instance_id"),
    py::arg("mesh_id"),
    py::arg("transform"));

    m.def("remove_instance", [](uint32_t instanceId) {
        if (s_viewport)
            s_viewport->removeInstance(instanceId);
    },
    py::arg("instance_id"));

    m.def("update_instance_transform", [](uint32_t instanceId,
                                          std::vector<float> transform) {
        if (s_viewport)
            s_viewport->updateInstanceTransform(instanceId, transform);
    },
    py::arg("instance_id"),
    py::arg("transform"));

    m.def("set_visibility", [](uint32_t instanceId, bool visible) {
        if (s_viewport)
            s_viewport->setVisibility(instanceId, visible);
    },
    py::arg("instance_id"),
    py::arg("visible"));

    m.def("recompute_scene_bounds", []() {
        if (s_viewport)
            s_viewport->recomputeSceneBounds();
    });

    // ── Legacy flat API (kept for backwards compat) ──

    m.def("add_object", [](uint32_t id,
                           std::vector<float> vertices,
                           std::vector<float> normals,
                           std::vector<uint32_t> indices,
                           std::vector<float> transform) {
        if (s_viewport) {
            s_viewport->registerMesh(id, std::move(vertices),
                                     std::move(normals),
                                     std::move(indices));
            s_viewport->addInstance(id, id, transform);
        }
    },
    py::arg("id"),
    py::arg("vertices"),
    py::arg("normals"),
    py::arg("indices"),
    py::arg("transform"));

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

    // ── View / query ──

    m.def("fit_all", []() {
        if (s_viewport)
            s_viewport->fitAll();
    });

    m.def("get_selected_id", []() -> int {
        return s_viewport ? s_viewport->selectedId() : -1;
    });

    m.def("get_hovered_id", []() -> int {
        return s_viewport ? s_viewport->hoveredId() : -1;
    });

    m.def("shutdown", []() {
        if (s_viewport) {
            s_viewport->shutdown();
            s_viewport = nullptr;
        }
    });

    // ── Standalone mode (test scripts) ──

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
