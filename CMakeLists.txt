cmake_minimum_required(VERSION 3.16)
project(anyprec_cpu LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(OpenMP REQUIRED)

add_library(anyprec_cpu SHARED native/packed_linear.cpp)
target_compile_features(anyprec_cpu PUBLIC cxx_std_20)
target_compile_options(anyprec_cpu PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(anyprec_cpu PRIVATE OpenMP::OpenMP_CXX)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_packed native/test_packed.cpp)
    target_link_libraries(test_packed PRIVATE anyprec_cpu)
    add_test(NAME packed COMMAND test_packed)
endif
