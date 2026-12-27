# lato2.cpp — LATO.2 mesh generation engine for artlab (docs/game-ready.md#triangles-with-lato2). Built as a subdirectory of pixal3d.cpp at the
# pinned commit (artlab adds the add_subdirectory hook), so it links trellis_core and its ggml.
add_library(lato2_core STATIC lato2_nn.cpp lato2_net.cpp)
target_include_directories(lato2_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lato2_core PUBLIC trellis_core)

add_executable(lato2-cli lato2_cli.cpp)
target_link_libraries(lato2-cli PRIVATE lato2_core)
set_target_properties(lato2-cli PROPERTIES BUILD_RPATH "${GGML_RPATH}" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_executable(lato2-test-ops test_lato2_ops.cpp)
target_link_libraries(lato2-test-ops PRIVATE lato2_core)
set_target_properties(lato2-test-ops PROPERTIES BUILD_RPATH "${GGML_RPATH}" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
