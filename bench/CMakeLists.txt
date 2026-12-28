# Added only when QCSIM_ENABLE_CUDA is ON. The file holds a CUDA kernel, so it
# must be compiled as CUDA despite its .cpp extension.
set_source_files_properties(bench_cuda.cpp PROPERTIES LANGUAGE CUDA)
add_executable(bench_cuda bench_cuda.cpp)
target_link_libraries(bench_cuda PRIVATE qcsim::qcsim)
