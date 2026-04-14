cmake_minimum_required(VERSION 3.22)

project(robotics_olp_cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)

# ---- Qt ----
find_package(Qt6 REQUIRED COMPONENTS Widgets)

# ---- bgfx ----
set(BGFX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BGFX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/bgfx.cmake)

# ---- core sources (shared between targets) ----
set(CORE_SOURCES
        render/viewport.cpp
        render/renderer.cpp
        render/grid.cpp
)

# ---- standalone executable ----
add_executable(test_app
        main.cpp
        ${CORE_SOURCES}
)

target_include_directories(test_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(test_app
        bgfx
        bx
        bimg
        Qt6::Widgets
)

# ---- pybind11 module (optional) ----
find_package(pybind11 QUIET)
if(pybind11_FOUND)
    pybind11_add_module(olp_renderer
            bindings/bindings.cpp
            ${CORE_SOURCES}
    )

    target_include_directories(olp_renderer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    target_link_libraries(olp_renderer PRIVATE
            bgfx
            bx
            bimg
            Qt6::Widgets
    )

    # Copy shaders next to the .so after build
    add_custom_command(TARGET olp_renderer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_BINARY_DIR}/shaders
            $<TARGET_FILE_DIR:olp_renderer>/shaders
    )
    add_dependencies(olp_renderer compile_shaders)

    message(STATUS "pybind11 found — building olp_renderer Python module")
else()
    message(STATUS "pybind11 not found — skipping Python module (pip install pybind11)")
endif()

# ---- shader compilation ----
set(SHADER_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)
set(BGFX_SHADER_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/external/bgfx.cmake/bgfx/src)
set(VARYING_DEF      ${SHADER_SRC_DIR}/varying.def.sc)
set(VARYING_GRID_DEF ${SHADER_SRC_DIR}/varying_grid.def.sc)
set(VARYING_MESH_DEF      ${SHADER_SRC_DIR}/varying_mesh.def.sc)
set(VARYING_MESH_INST_DEF ${SHADER_SRC_DIR}/varying_mesh_inst.def.sc)
set(VARYING_FXAA_DEF      ${SHADER_SRC_DIR}/varying_fxaa.def.sc)
set(VARYING_EDGE_INST_DEF ${SHADER_SRC_DIR}/varying_edge_inst.def.sc)

add_custom_target(compile_shaders ALL
    DEPENDS shaderc
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT_DIR}
    # --- simple color shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_simple.sc
        -o ${SHADER_OUT_DIR}/vs_simple.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_simple.sc
        -o ${SHADER_OUT_DIR}/fs_simple.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_DEF}
    # --- pick shader ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_pick.sc
        -o ${SHADER_OUT_DIR}/fs_pick.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_DEF}
    # --- outline shader ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_outline.sc
        -o ${SHADER_OUT_DIR}/fs_outline.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_DEF}
    # --- edge detection shader ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_edge.sc
        -o ${SHADER_OUT_DIR}/fs_edge.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_GRID_DEF}
    # --- infinite grid shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_grid.sc
        -o ${SHADER_OUT_DIR}/vs_grid.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_GRID_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_grid.sc
        -o ${SHADER_OUT_DIR}/fs_grid.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_GRID_DEF}
    # --- mesh shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_mesh.sc
        -o ${SHADER_OUT_DIR}/vs_mesh.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_mesh.sc
        -o ${SHADER_OUT_DIR}/fs_mesh.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_DEF}
    # --- instanced mesh shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_mesh_inst.sc
        -o ${SHADER_OUT_DIR}/vs_mesh_inst.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_INST_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_mesh_inst.sc
        -o ${SHADER_OUT_DIR}/fs_mesh_inst.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_INST_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_pick_inst.sc
        -o ${SHADER_OUT_DIR}/fs_pick_inst.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_INST_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_mask_inst.sc
        -o ${SHADER_OUT_DIR}/fs_mask_inst.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_MESH_INST_DEF}
    # --- instanced edge line shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_edge_inst.sc
        -o ${SHADER_OUT_DIR}/vs_edge_inst.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_EDGE_INST_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_edge_inst.sc
        -o ${SHADER_OUT_DIR}/fs_edge_inst.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_EDGE_INST_DEF}
    # --- FXAA post-process shaders ---
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/vs_fxaa.sc
        -o ${SHADER_OUT_DIR}/vs_fxaa.bin
        --type vertex
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_FXAA_DEF}
    COMMAND $<TARGET_FILE:shaderc>
        -f ${SHADER_SRC_DIR}/fs_fxaa.sc
        -o ${SHADER_OUT_DIR}/fs_fxaa.bin
        --type fragment
        --platform osx
        --profile metal
        -i ${BGFX_SHADER_INCLUDE}
        --varyingdef ${VARYING_FXAA_DEF}
    COMMENT "Compiling shaders for Metal..."
)

add_dependencies(test_app compile_shaders)

# Copy compiled shaders next to the test_app executable
add_custom_command(TARGET test_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${SHADER_OUT_DIR}
        $<TARGET_FILE_DIR:test_app>/shaders
)
