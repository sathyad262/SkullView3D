cmake_minimum_required(VERSION 3.24)
project(SkullView3D LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(SKULLVIEW_ENABLE_OPENMP "Enable OpenMP CPU parallelization" ON)
option(SKULLVIEW_BUILD_TESTS "Build automated C++ verification test suite" ON)
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA SM architecture (RTX 2050 = 86)")

include(FetchContent)

# --- GLFW 3.4 ---
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
)
FetchContent_MakeAvailable(glfw)

# --- Dear ImGui v1.91.5 ---
FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.5
)
FetchContent_MakeAvailable(imgui)

add_library(imgui_lib STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui_lib PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui_lib PUBLIC glfw opengl32)

# --- Core Compute, Imaging, Reconstruction & Reporting Library ---
add_library(skullview_core STATIC
    src/volume.cpp
    src/image_loader.cpp
    src/preprocessing.cpp
    src/segmentation.cpp
    src/cuda_processor.cu
    src/openmp_processor.cpp
    src/reconstruction.cpp
    src/annotations.cpp
    src/session.cpp
    src/benchmark.cpp
    src/pdf_report.cpp
)
target_include_directories(skullview_core PUBLIC include)
target_compile_definitions(skullview_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)

if(WIN32)
    target_link_libraries(skullview_core PUBLIC gdiplus ole32 comdlg32 uuid)
endif()

if(SKULLVIEW_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(skullview_core PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(skullview_core PUBLIC SKULLVIEW_HAS_OPENMP=1)
    endif()
endif()

# --- Desktop Workstation Application ---
add_executable(SkullView3D
    src/main.cpp
    src/gl_loader.cpp
    src/renderer.cpp
    src/gui.cpp
)
target_link_libraries(SkullView3D PRIVATE skullview_core imgui_lib glfw opengl32)

if(MSVC)
    target_compile_options(skullview_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    target_compile_options(skullview_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
    target_compile_options(SkullView3D PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(skullview_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    target_compile_options(SkullView3D PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endif()

# Copy shaders alongside built executable so it runs from build/ or repo root.
add_custom_command(TARGET SkullView3D POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:SkullView3D>/shaders"
)

# --- Native Compute Engine CLI (Bridge for FastAPI Web Backend) ---
add_executable(SkullViewEngine src/engine_cli.cpp)
target_link_libraries(SkullViewEngine PRIVATE skullview_core)
if(MSVC)
    target_compile_options(SkullViewEngine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

# --- Automated Verification Tests ---
if(SKULLVIEW_BUILD_TESTS)
    enable_testing()
    add_executable(SkullView3D_Tests tests/test_suite.cpp)
    target_link_libraries(SkullView3D_Tests PRIVATE skullview_core)
    if(MSVC)
        target_compile_options(SkullView3D_Tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    endif()
    add_test(NAME SkullView3D_CoreVerification COMMAND SkullView3D_Tests)
endif()
