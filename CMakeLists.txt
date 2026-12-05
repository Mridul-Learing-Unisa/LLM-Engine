cmake_minimum_required(VERSION 3.20)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 20)              # use C++20
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)         # optimised build by default
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native")   # full optimisation for your M4
add_compile_options(-Wall -Wextra)                # show all warnings
    # build a program called "infer"
add_executable(infer src/main.cpp src/model.cpp src/kernels.cpp)

add_executable(test_kernels tests/test_kernels.cpp src/kernels.cpp)
target_include_directories(test_kernels PRIVATE src)