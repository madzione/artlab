# unimate.cpp — UniMate (moves for any skeleton) for artlab, docs/rig-and-moves.md#any-shape. A project of its own on ggml 0.20.2 (the
# commit kimodo.cpp pins); artlab's installer checks ggml out at that commit and writes these files into unimate/.
cmake_minimum_required(VERSION 3.18)
project(unimate CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(UNIMATE_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "ggml source tree")
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${UNIMATE_GGML_DIR}" "${CMAKE_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

add_library(unimate_core STATIC unimate_nn.cpp unimate_net.cpp)
target_include_directories(unimate_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(unimate_core PUBLIC ggml)
if(GGML_VULKAN)
  target_compile_definitions(unimate_core PUBLIC GGML_USE_VULKAN)
endif()

add_executable(unimate-cli unimate_cli.cpp)
target_link_libraries(unimate-cli PRIVATE unimate_core)
set_target_properties(unimate-cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_executable(unimate-test-ops test_unimate_ops.cpp)
target_link_libraries(unimate-test-ops PRIVATE unimate_core)
set_target_properties(unimate-test-ops PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
