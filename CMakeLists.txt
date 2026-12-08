cmake_minimum_required(VERSION 3.20)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native")
add_compile_options(-Wall -Wextra)

find_package(Threads REQUIRED)

add_executable(infer src/main.cpp src/model.cpp src/kernels.cpp src/tokenizer.cpp src/sampler.cpp src/thread_pool.cpp)
target_link_libraries(infer PRIVATE Threads::Threads)

add_executable(test_kernels tests/test_kernels.cpp src/kernels.cpp src/thread_pool.cpp)
target_include_directories(test_kernels PRIVATE src)
target_link_libraries(test_kernels PRIVATE Threads::Threads)