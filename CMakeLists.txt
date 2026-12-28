cmake_minimum_required(VERSION 3.25)

project(qcsim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(QCSIM_ENABLE_CUDA "Build the CUDA backend" OFF)
option(QCSIM_ENABLE_OPENMP "Use OpenMP if available" ON)
option(QCSIM_BUILD_TESTS "Build the GoogleTest suite" ON)
option(QCSIM_BUILD_TOOLS "Build command-line tools" ON)
option(QCSIM_ENABLE_CUSTATEVEC "Build the benchmark against NVIDIA cuStateVec" OFF)
option(QCSIM_BENCH_VARIANTS "Build the benchmark of experimental kernel variants" OFF)

if(QCSIM_ENABLE_CUSTATEVEC AND NOT QCSIM_ENABLE_CUDA)
  message(FATAL_ERROR "QCSIM_ENABLE_CUSTATEVEC needs QCSIM_ENABLE_CUDA=ON.")
endif()
if(QCSIM_BENCH_VARIANTS AND NOT QCSIM_ENABLE_CUDA)
  message(FATAL_ERROR "QCSIM_BENCH_VARIANTS needs QCSIM_ENABLE_CUDA=ON.")
endif()

# Must come before add_library: a target takes its CUDA standard from these
# variables at the moment it is created.
if(QCSIM_ENABLE_CUDA)
  enable_language(CUDA)
  # The fused-gate kernel takes its matrix by value: 16 KiB for 5 qubits in
  # complex128. The limit was 4 KiB before 12.1, and still is below Volta.
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.1)
    message(FATAL_ERROR
      "qcsim needs CUDA 12.1 or newer, but found ${CMAKE_CUDA_COMPILER_VERSION} "
      "(${CMAKE_CUDA_COMPILER}). Install a newer CUDA toolkit, or configure with "
      "-DQCSIM_ENABLE_CUDA=OFF for a CPU-only build.")
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
add_library(qcsim
  src/cpu/statevector.cpp
  src/cpu/gates.cpp
  src/passes/fusion.cpp
)
add_library(qcsim::qcsim ALIAS qcsim)

target_include_directories(qcsim PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(qcsim PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # C++ only: -Wpedantic floods warnings from the host code nvcc generates.
  target_compile_options(qcsim PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
elseif(MSVC)
  target_compile_options(qcsim PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
endif()

if(QCSIM_ENABLE_OPENMP)
  include(QcsimOpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(qcsim PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(qcsim PUBLIC QCSIM_HAVE_OPENMP)
    message(STATUS "qcsim: OpenMP enabled (${OpenMP_CXX_VERSION})")
  else()
    message(STATUS "qcsim: OpenMP not found, building without it")
  endif()
endif()

if(QCSIM_ENABLE_CUDA)
  file(GLOB QCSIM_CUDA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cu")
  if(QCSIM_CUDA_SOURCES)
    target_sources(qcsim PRIVATE ${QCSIM_CUDA_SOURCES})
  endif()
  target_compile_definitions(qcsim PUBLIC QCSIM_HAVE_CUDA)
endif()

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
if(QCSIM_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(QCSIM_ENABLE_CUDA)
  add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(QCSIM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
