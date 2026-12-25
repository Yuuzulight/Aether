cmake_minimum_required(VERSION 3.20)

project(aether VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AETHER_BUILD_TESTS "Build Aether GoogleTest unit tests" ON)
option(AETHER_BUILD_CLI "Build aether-cli executable" ON)
option(AETHER_ENABLE_HIP "Enable optional ROCm HIP HSACO kernel compilation when hipcc is available" OFF)
option(AETHER_WITH_WEBP "Enable native WebP image decoding via libwebp" ON)
set(AETHER_GTEST_SOURCE_DIR "" CACHE PATH "Optional local path to GoogleTest source directory for offline builds")
set(AETHER_LIBWEBP_SOURCE_DIR "" CACHE PATH "Optional local path to libwebp source directory for offline builds")

if(MSVC)
  add_compile_options(/W4 /EHsc /bigobj /utf-8)
  add_compile_options($<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/arch:AVX2>)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  add_compile_options($<$<CONFIG:Release>:-O3>)
endif()

option(AETHER_PREFIX_CPU_TESTS_ONLY "Build standalone CPU prefix tests without accelerator discovery" OFF)
option(AETHER_CLI_CPU_TESTS_ONLY "Only CLI parser and release staging tests" OFF)
if(AETHER_PREFIX_CPU_TESTS_ONLY OR AETHER_CLI_CPU_TESTS_ONLY)
  enable_testing()
  if(AETHER_PREFIX_CPU_TESTS_ONLY)
    add_executable(prefix_cache_test tests/prefix_cache_test.cpp src/model/sequence_state.cpp
                   src/quant/formats.cpp src/quant/trellis.cpp src/core/dtype.cpp
                   src/core/tensor.cpp src/core/thread_pool.cpp src/tokenizer/bpe_tokenizer.cpp
                   src/format/json.cpp src/format/gguf.cpp src/format/mmap_file.cpp src/core/sha256.cpp)
    target_include_directories(prefix_cache_test PRIVATE include)
    add_test(NAME prefix_cache_test COMMAND prefix_cache_test)
  endif()
  if(AETHER_CLI_CPU_TESTS_ONLY)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(cli_options_test tests/cli_options_test.cpp)
    target_compile_definitions(cli_options_test PRIVATE AETHER_VERSION="${PROJECT_VERSION}")
    target_include_directories(cli_options_test PRIVATE src/cli)
    add_test(NAME cli_options COMMAND cli_options_test)
    add_test(NAME package_release COMMAND "${Python3_EXECUTABLE}" -B
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/package_release_test.py")
  endif()
  return()
endif()

# Isolate portable staging tests from all accelerator sources and discovery.
option(AETHER_MOE_CPU_TESTS_ONLY "Build only the standalone CPU MoE suite" OFF)
if(AETHER_MOE_CPU_TESTS_ONLY)
  enable_testing()
  foreach(name IN ITEMS moe_tiles_test moe_prefill_scope_test moe_mapped_stage_test moe_full_test)
    add_executable(${name} tests/${name}.cpp)
    target_include_directories(${name} PRIVATE include)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  target_sources(moe_mapped_stage_test PRIVATE src/format/mmap_file.cpp)
  return()
endif()

add_library(aether_core STATIC
  src/core/dtype.cpp
  src/core/tensor.cpp
  src/core/thread_pool.cpp
  src/core/sha256.cpp
  src/format/json.cpp
  src/format/mmap_file.cpp
  src/format/safetensors.cpp
  src/format/gguf.cpp
  src/backend/cpu_backend.cpp
  src/backend/cuda_driver.cpp
  src/backend/cuda_backend.cpp
  src/backend/cuda_moe_streamer.cpp
  src/backend/hip/hip_backend.cpp
  src/backend/vulkan/vulkan_backend.cpp
  src/backend/factory.cpp
  src/memory/memory_manager.cpp
  src/memory/direct_io.cpp
  src/memory/paged_table.cpp
  src/memory/engram.cpp
  src/scheduler/schedulers.cpp
  src/quant/formats.cpp
  src/quant/trellis.cpp
  src/quant/compiler.cpp
  src/model/config.cpp
  src/model/json_constraint.cpp
  src/model/rope.cpp
  src/model/sequence_state.cpp
  src/model/transformer.cpp
  src/model/moe.cpp
  src/model/hybrid_attention.cpp
  src/model/hybrid_model.cpp
  src/model/speculative.cpp
  src/model/sampler.cpp
  src/tokenizer/bpe_tokenizer.cpp
  src/vision/stb_image_impl.cpp
  src/vision/vision_encoder.cpp
  src/model/output_lora.cpp
  src/runtime/engine.cpp
  src/server/chat_template.cpp
  src/server/http_server.cpp
)

target_include_directories(aether_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(aether_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)

if(AETHER_WITH_WEBP)
  include(FetchContent)
  set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_LIBWEBPMUX OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
  set(WEBP_BUILD_WEBP_JS OFF CACHE BOOL "" FORCE)
  set(WEBP_LINK_STATIC ON CACHE BOOL "" FORCE)
  if(AETHER_LIBWEBP_SOURCE_DIR AND EXISTS "${AETHER_LIBWEBP_SOURCE_DIR}/CMakeLists.txt")
    FetchContent_Declare(libwebp SOURCE_DIR "${AETHER_LIBWEBP_SOURCE_DIR}")
  else()
    FetchContent_Declare(
      libwebp
      GIT_REPOSITORY https://chromium.googlesource.com/webm/libwebp
      GIT_TAG v1.4.0
      GIT_SHALLOW TRUE
    )
  endif()
  FetchContent_MakeAvailable(libwebp)
  target_link_libraries(aether_core PRIVATE webpdecoder)
  target_compile_definitions(aether_core PRIVATE AETHER_HAVE_WEBP=1)
  if(DEFINED libwebp_SOURCE_DIR)
    target_include_directories(aether_core PRIVATE "${libwebp_SOURCE_DIR}/src")
  endif()
endif()

if(MSVC)
  set_source_files_properties(src/vision/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "/W0")
else()
  set_source_files_properties(src/vision/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "-Wno-unused-function;-Wno-sign-compare")
endif()

if(NOT MSVC)
  target_compile_options(aether_core PRIVATE -Wno-overlength-strings)
endif()

if(WIN32)
  target_link_libraries(aether_core PUBLIC ws2_32)
endif()

if(NOT APPLE)
  target_sources(aether_core PRIVATE src/backend/metal/metal_stub.cpp)
endif()

if(UNIX AND NOT APPLE)
  find_package(Threads REQUIRED)
  target_link_libraries(aether_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
elseif(APPLE)
  enable_language(OBJCXX)
  target_sources(aether_core PRIVATE src/backend/metal/metal_backend.mm)
  set_source_files_properties(src/backend/metal/metal_backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  find_package(Threads REQUIRED)
  target_link_libraries(aether_core PUBLIC Threads::Threads "-framework Metal" "-framework Foundation")
endif()

if(AETHER_BUILD_CLI)
  add_executable(aether-cli src/cli/main.cpp)
  target_compile_definitions(aether-cli PRIVATE AETHER_VERSION="${PROJECT_VERSION}")
  target_link_libraries(aether-cli PRIVATE aether_core)
  install(TARGETS aether-cli RUNTIME DESTINATION bin)
endif()

install(TARGETS aether_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/aether DESTINATION include)
install(FILES LICENSE THIRD_PARTY_NOTICES.md README.md DESTINATION .)

set(CPACK_PACKAGE_NAME "aether")
set(CPACK_PACKAGE_VENDOR "Mashiron Labs")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Aether Independent Adaptive LLM Inference Engine")
if(WIN32)
  set(CPACK_GENERATOR "ZIP")
else()
  set(CPACK_GENERATOR "TGZ")
endif()
include(CPack)

if(AETHER_BUILD_TESTS)
  enable_testing()
  add_executable(prefix_cache_test tests/prefix_cache_test.cpp)
  target_link_libraries(prefix_cache_test PRIVATE aether_core)
  add_test(NAME prefix_cache_test COMMAND prefix_cache_test)
  foreach(test_name IN ITEMS moe_tiles_test moe_prefill_scope_test moe_mapped_stage_test moe_full_test)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE aether_core)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()

  if(AETHER_GTEST_SOURCE_DIR AND EXISTS "${AETHER_GTEST_SOURCE_DIR}/CMakeLists.txt")
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    add_subdirectory("${AETHER_GTEST_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/googletest-local" EXCLUDE_FROM_ALL)
  else()
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
      include(FetchContent)
      set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
      FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
      )
      FetchContent_MakeAvailable(googletest)
    endif()
  endif()

  include(GoogleTest)

  foreach(test_name IN ITEMS
    test_core
    test_formats
    test_gguf_execution
    test_cpu_ops
    test_cuda_two_bit
    test_cuda_backend
    test_rotated_kv
    test_cuda_moe_streaming
    test_backends
    test_memory_tiers
    test_engram
    test_scheduler
    test_quant
    test_moe_hybrid
    test_transformer
    test_constraint
    test_chat_template
    test_tokenizer
    test_vision
    test_reliability
  )
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE aether_core GTest::gtest_main)
    gtest_discover_tests(${test_name})
  endforeach()

  # External GGUF fixtures run explicitly via run_gpu_validation_1_1.ps1.
  add_executable(lora_probe tests/lora_probe.cpp)
  target_link_libraries(lora_probe PRIVATE aether_core)
  foreach(test_name IN ITEMS test_cuda_qwen3 test_cuda_qwen35)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE aether_core GTest::gtest_main)
  endforeach()
endif()
