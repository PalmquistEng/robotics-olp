#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <QGuiApplication>
#include "render/viewport.h"

namespace py = pybind11;

static Viewport* s_viewport = nullptr;

// GIL-safe wrappers: Qt callbacks fire from the event loop where the GIL
// may not be held, so we acquire it before entering Python.
static void wrapHoverCallback(Viewport* vp, py::function pyFn) {
    auto shared = std::make_shared<py::function>(std::move(pyFn));
    vp->setHoverCallback([shared](int id) {
        py::gil_scoped_acquire gil;
        try { (*shared)(id); }
        catch (py::error_already_set& e) { e.discard_as_unraisable(__func__); }
    });
}

static void wrapSelectionCallback(Viewport* vp, py::function pyFn) {
    auto shared = std::make_shared<py::function>(std::move(pyFn));
    vp->setSelectionCallback([shared](const std::vector<uint32_t>& ids) {
        py::gil_scoped_acquire gil;
        try { (*shared)(ids); }
        catch (py::error_already_set& e) { e.discard_as_unraisable(__func__); }
    });
}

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
                              std::vector<uint32_t> indices,
                              std::vector<float> edgeVertices) {
        if (s_viewport)
            s_viewport->registerMesh(meshId,
                                     std::move(vertices),
                                     std::move(normals),
                                     std::move(indices),
                                     std::move(edgeVertices));
    },
    py::arg("mesh_id"),
    py::arg("vertices"),
    py::arg("normals"),
    py::arg("indices"),
    py::arg("edge_vertices") = std::vector<float>());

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

    m.def("set_ghosted", [](uint32_t instanceId, bool ghosted) {
        if (s_viewport)
            s_viewport->setGhosted(instanceId, ghosted);
    },
    py::arg("instance_id"),
    py::arg("ghosted"));

    m.def("set_ghosted_ids", [](std::vector<uint32_t> ids) {
        if (s_viewport)
            s_viewport->setGhostedIds(ids);
    },
    py::arg("ids"));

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

    m.def("get_selected_ids", []() -> std::vector<uint32_t> {
        if (!s_viewport) return {};
        auto& ids = s_viewport->selectedIds();
        return std::vector<uint32_t>(ids.begin(), ids.end());
    });

    m.def("set_selected_ids", [](std::vector<uint32_t> ids) {
        if (s_viewport)
            s_viewport->setSelectedIds(ids);
    },
    py::arg("ids"));

    m.def("clear_selection", []() {
        if (s_viewport)
            s_viewport->clearSelection();
    });

    m.def("get_hovered_id", []() -> int {
        return s_viewport ? s_viewport->hoveredId() : -1;
    });

    m.def("set_hovered_id", [](int instanceId) {
        if (s_viewport)
            s_viewport->setHoveredId(instanceId);
    },
    py::arg("instance_id"));

    // ── Event callbacks (C++ → Python) ──

    m.def("on_hover_changed", [](py::function callback) {
        if (s_viewport)
            wrapHoverCallback(s_viewport, std::move(callback));
    },
    py::arg("callback"));

    m.def("on_selection_changed", [](py::function callback) {
        if (s_viewport)
            wrapSelectionCallback(s_viewport, std::move(callback));
    },
    py::arg("callback"));

    // ── View interactions ──

    m.def("set_view_preset", [](int preset) {
        if (s_viewport)
            s_viewport->setViewPreset(preset);
    },
    py::arg("preset"),
    "Set a view preset: 0=Free,1=Front,2=Back,3=Right,4=Left,5=Top,6=Bottom,7=Isometric");

    m.def("set_projection", [](bool ortho) {
        if (s_viewport)
            s_viewport->setProjectionMode(ortho);
    },
    py::arg("ortho"));

    m.def("toggle_projection", []() {
        if (s_viewport)
            s_viewport->toggleProjection();
    });

    m.def("is_orthographic", []() -> bool {
        return s_viewport && s_viewport->isOrthographic();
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
