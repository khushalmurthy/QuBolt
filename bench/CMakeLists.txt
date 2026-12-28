# Added only when QCSIM_ENABLE_CUDA is ON. These files use the CUDA runtime, and
# bench_cuda holds a kernel, so they are compiled as CUDA despite the extension.
foreach(bench IN ITEMS bench_cuda bench_fusion)
  set_source_files_properties(${bench}.cpp PROPERTIES LANGUAGE CUDA)
  add_executable(${bench} ${bench}.cpp)
  target_link_libraries(${bench} PRIVATE qcsim::qcsim)
endforeach()
