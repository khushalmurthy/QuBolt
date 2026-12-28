# Added only when QCSIM_ENABLE_CUDA is ON. These files use the CUDA runtime, and
# bench_cuda holds a kernel, so they are compiled as CUDA despite the extension.
#
# NVML, for GPU clocks, comes with the toolkit and the driver. Only the benchmarks
# link it, never the library.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(NOT TARGET CUDA::nvml)
  message(FATAL_ERROR "The benchmarks need NVML (libnvidia-ml), but the CUDA toolkit has none.")
endif()

set(cuda_benchmarks bench_cuda bench_fusion)
if(QCSIM_BENCH_VARIANTS)
  list(APPEND cuda_benchmarks bench_variants)
endif()
foreach(bench IN LISTS cuda_benchmarks)
  set_source_files_properties(${bench}.cpp PROPERTIES LANGUAGE CUDA)
  add_executable(${bench} ${bench}.cpp)
  target_link_libraries(${bench} PRIVATE qcsim::qcsim CUDA::nvml Threads::Threads)
endforeach()

if(QCSIM_ENABLE_CUSTATEVEC)
  set(cuquantum_root "${CUQUANTUM_ROOT}")
  if(NOT cuquantum_root)
    set(cuquantum_root "$ENV{CUQUANTUM_ROOT}")
  endif()

  # The pip wheel ships only libcustatevec.so.1, without the unversioned link.
  find_path(CUSTATEVEC_INCLUDE_DIR custatevec.h
    PATHS "${cuquantum_root}/include" NO_DEFAULT_PATH NO_CACHE)
  find_library(CUSTATEVEC_LIBRARY NAMES custatevec libcustatevec.so.1
    PATHS "${cuquantum_root}/lib" "${cuquantum_root}/lib64" NO_DEFAULT_PATH NO_CACHE)
  if(NOT cuquantum_root OR NOT CUSTATEVEC_INCLUDE_DIR OR NOT CUSTATEVEC_LIBRARY)
    message(FATAL_ERROR
      "cuStateVec not found (CUQUANTUM_ROOT is \"${cuquantum_root}\"). Set CUQUANTUM_ROOT, as a "
      "CMake or environment variable, to a directory holding include/custatevec.h and "
      "lib/libcustatevec.so.1. With the pip package custatevec-cu12 or -cu13 that is "
      "<site-packages>/cuquantum.")
  endif()

  set_source_files_properties(bench_custatevec.cpp PROPERTIES LANGUAGE CUDA)
  add_executable(bench_custatevec bench_custatevec.cpp)
  target_include_directories(bench_custatevec PRIVATE "${CUSTATEVEC_INCLUDE_DIR}")
  # libcustatevec needs cuBLAS, but its RUNPATH only reaches a pip-installed one,
  # and ours covers direct dependencies only. So the executable must keep both
  # cuBLAS libraries as its own, although it calls neither: --no-as-needed does
  # that, and link options come before the libraries on the link line. CMake leaves
  # the toolkit's directory out of the RUNPATH when nvcc links it implicitly, so
  # it is added explicitly.
  set_target_properties(bench_custatevec PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  target_link_options(bench_custatevec PRIVATE "LINKER:--no-as-needed")
  target_link_libraries(bench_custatevec PRIVATE
    qcsim::qcsim "${CUSTATEVEC_LIBRARY}" CUDA::cublas CUDA::cublasLt
    CUDA::nvml Threads::Threads)
endif()
