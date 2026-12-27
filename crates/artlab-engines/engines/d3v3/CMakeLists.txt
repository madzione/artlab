# d3v3 engine — VecShape and Direct3D-V3 for artlab (docs/model-and-refine.md#vecshape--direct3d-v3). Built as a subdirectory of pixal3d.cpp at the pinned
# commit (artlab adds the add_subdirectory hook), so it links trellis_core and its ggml.
add_library(d3v3_core STATIC d3v3_nn.cpp d3v3_mesh.cpp d3v3_image.cpp d3v3_dit.cpp d3v3_dino.cpp vecshape.cpp)
target_include_directories(d3v3_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(d3v3_core PUBLIC trellis_core)

foreach(t vecshape-cli d3v3-cli test-d3v3-mesh)
  string(REPLACE "-" "_" src ${t})
  if(t STREQUAL "test-d3v3-mesh")
    set(src test_d3v3_mesh)
  endif()
  add_executable(${t} ${src}.cpp)
  target_link_libraries(${t} PRIVATE d3v3_core)
  set_target_properties(${t} PROPERTIES BUILD_RPATH "${GGML_RPATH}" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
