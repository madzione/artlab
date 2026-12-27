# wtivo-cli — artlab's Linux port of WTiVo (docs/watertight.md). Standalone: OpenVDB, CGAL (header-only, GPL triangulation),
# oneTBB and Vulkan from the system. No Python, no CUDA. The program is GPL-3.0-or-later because it links CGAL's
# triangulation (see NOTICE).
cmake_minimum_required(VERSION 3.20)
set(CMAKE_POLICY_DEFAULT_CMP0167 NEW)  # FindOpenVDB looks for Boost: use Boost's own config
project(wtivo CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# OpenVDB brings FindOpenVDB.cmake: a distribution's in /usr, the build container's in /usr/local.
list(APPEND CMAKE_MODULE_PATH /usr/local/lib/cmake/OpenVDB /usr/lib/cmake/OpenVDB)
find_package(OpenVDB REQUIRED)
find_package(TBB REQUIRED)
find_package(CGAL REQUIRED)

add_executable(wtivo-cli wtivo_cli.cpp wtivo_vdb.cpp wtivo_core.cpp wtivo_graph.cpp)
include(CGAL_TBB_support)
target_link_libraries(wtivo-cli PRIVATE OpenVDB::openvdb TBB::tbb TBB::tbbmalloc CGAL::CGAL CGAL::TBB_support)

# The graph cut's max-flow on the GPU (Vulkan compute, 64-bit atomics), as pixal3d.cpp builds its QEM shader.
find_package(Vulkan REQUIRED COMPONENTS glslc)
set(WTIVO_PR_SPV_H ${CMAKE_CURRENT_BINARY_DIR}/wtivo_pr_comp.h)
add_custom_command(
  OUTPUT ${WTIVO_PR_SPV_H}
  COMMAND ${Vulkan_GLSLC_EXECUTABLE} -O -mfmt=c --target-env=vulkan1.2 -o ${WTIVO_PR_SPV_H} ${CMAKE_CURRENT_SOURCE_DIR}/wtivo_pr.comp
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/wtivo_pr.comp
  COMMENT "glslc wtivo_pr.comp -> SPIR-V (C array)")
add_custom_target(wtivo_pr_spv DEPENDS ${WTIVO_PR_SPV_H})
target_sources(wtivo-cli PRIVATE wtivo_vk.cpp)
add_dependencies(wtivo-cli wtivo_pr_spv)
target_include_directories(wtivo-cli PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(wtivo-cli PRIVATE Vulkan::Vulkan)
set_source_files_properties(wtivo_vk.cpp PROPERTIES COMPILE_DEFINITIONS "WTIVO_PR_SPV_HEADER=\"wtivo_pr_comp.h\"")
