include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# SYSTEM only marks GoogleTest's headers as system headers for consumers;
# GoogleTest's own sources still include them with -I, so silence warnings
# when building its libraries.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(gtest_target IN ITEMS gtest gtest_main gmock gmock_main)
    if(TARGET ${gtest_target})
      target_compile_options(${gtest_target} PRIVATE -w)
    endif()
  endforeach()
endif()

include(GoogleTest)

add_executable(qubolt_tests test_statevector.cpp test_index.cpp test_fusion.cpp)
target_link_libraries(qubolt_tests PRIVATE qubolt::qubolt GTest::gtest_main)

gtest_discover_tests(qubolt_tests)

# Driver for the fusion differential test in tests/py (qubolt_run cannot fuse).
add_executable(qubolt_fuse_run fuse_run.cpp)
target_link_libraries(qubolt_fuse_run PRIVATE qubolt::qubolt)

if(QUBOLT_ENABLE_CUDA)
  add_executable(qubolt_cuda_tests test_cuda.cpp)
  target_link_libraries(qubolt_cuda_tests PRIVATE qubolt::qubolt GTest::gtest_main)
  # PRE_TEST lists the tests when ctest runs, not at build time, so the build
  # does not execute a CUDA binary on a machine without a GPU.
  gtest_discover_tests(qubolt_cuda_tests DISCOVERY_MODE PRE_TEST)
endif()
