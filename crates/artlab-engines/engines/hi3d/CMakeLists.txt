# hi3d.cpp — Hi3D v1.0 refine engine for artlab (docs/model-and-refine.md#hi3d). Built as a subdirectory of pixal3d.cpp at the
# pinned commit (artlab adds the add_subdirectory hook and its patches), so it links trellis_core and its ggml.
add_library(hi3d_core STATIC hi3d_flow.cpp hi3d_sample.cpp hi3d_cond.cpp hi3d_decoder.cpp hi3d_mesh.cpp)
target_include_directories(hi3d_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hi3d_core PUBLIC trellis_core)

foreach(t hi3d-cli hi3d-test-flow)
  if(t STREQUAL "hi3d-cli")
    add_executable(${t} hi3d_cli.cpp)
  else()
    add_executable(${t} test_hi3d_flow.cpp)
  endif()
  target_link_libraries(${t} PRIVATE hi3d_core)
  set_target_properties(${t} PROPERTIES BUILD_RPATH "${GGML_RPATH}" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()

add_executable(hi3d-test-bigops test_hi3d_bigops.cpp)
target_link_libraries(hi3d-test-bigops PRIVATE trellis_core)
set_target_properties(hi3d-test-bigops PROPERTIES BUILD_RPATH "${GGML_RPATH}" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
