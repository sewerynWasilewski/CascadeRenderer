add_executable(rg_tests
    test_compile.cpp
    test_frame_constants.cpp
    test_model_loader.cpp
    test_renderer_graph.cpp
    test_shader_loader.cpp
    test_texture_atlas.cpp
    test_vulkan_backend.cpp
)

target_link_libraries(rg_tests PRIVATE renderer)
target_include_directories(rg_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/vendor
)
target_compile_definitions(rg_tests PRIVATE
    RG_ENABLE_TESTS
    SHADER_DIR="${SHADER_OUTPUT_DIR}"
)

if(TARGET shaders)
    add_dependencies(rg_tests shaders)
endif()

add_test(NAME rg_tests COMMAND rg_tests)
