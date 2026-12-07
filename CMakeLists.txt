cmake_minimum_required(VERSION 3.20)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native")
add_compile_options(-Wall -Wextra)

add_executable(infer src/main.cpp src/model.cpp src/kernels.cpp src/tokenizer.cpp src/sampler.cpp)

add_executable(test_kernels tests/test_kernels.cpp src/kernels.cpp)
target_include_directories(test_kernels PRIVATE src)