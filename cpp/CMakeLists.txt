cmake_minimum_required(VERSION 3.22)

project(robotics_olp_cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)

# ---- Qt ----
find_package(Qt6 REQUIRED COMPONENTS Widgets)

# ---- bgfx ----
set(BGFX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BGFX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/bgfx.cmake)

# ---- executable ----
add_executable(test_app
        main.cpp
        render/viewport.cpp
        render/renderer.cpp
        render/grid.cpp
)

target_include_directories(test_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(test_app
        bgfx
        bx
        bimg
        Qt6::Widgets
)

# ---- shader compilation ----
set(SHADER_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SHADER_OUT_DIR $<TARGET_FILE_DIR:test_app>/shaders)
set(BGFX_SHADER_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/external/bgfx.cmake/bgfx/src)
set(VARYING_DEF      ${SHADER_SRC_DIR}/varying.def.sc)
set(VARYING_GRID_DEF ${SHADER_SRC_DIR}/varying_grid.def.sc)

add_custom_command(
    TARGET test_app POST_BUILD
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
    COMMENT "Compiling shaders for Metal..."
)
add_dependencies(test_app shaderc)
