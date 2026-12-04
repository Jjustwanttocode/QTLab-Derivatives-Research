cmake_minimum_required(VERSION 3.16)
project(qtlab_options VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Reusable Black-Scholes-Merton library (continuous dividend yield).
add_library(qtlab_options STATIC cpp/src/bsm.cpp)
target_include_directories(qtlab_options PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(qtlab_options PUBLIC cxx_std_17)

# Standalone JSON CLI.
add_executable(bsm_pricer_cli cpp/src/bsm_cli.cpp)
target_link_libraries(bsm_pricer_cli PRIVATE qtlab_options)

# Unit + CLI subprocess tests.
enable_testing()
add_executable(test_bsm cpp/tests/test_bsm.cpp)
target_link_libraries(test_bsm PRIVATE qtlab_options)
target_compile_definitions(test_bsm PRIVATE BSM_CLI_PATH="$<TARGET_FILE:bsm_pricer_cli>")
add_dependencies(test_bsm bsm_pricer_cli)
add_test(NAME test_bsm COMMAND test_bsm)

if(MSVC)
  foreach(tgt qtlab_options bsm_pricer_cli test_bsm)
    target_compile_options(${tgt} PRIVATE /W4 /fp:precise)
  endforeach()
else()
  foreach(tgt qtlab_options bsm_pricer_cli test_bsm)
    target_compile_options(${tgt} PRIVATE -Wall -Wextra)
  endforeach()
endif()
