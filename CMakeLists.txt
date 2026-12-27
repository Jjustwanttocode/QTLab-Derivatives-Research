cmake_minimum_required(VERSION 3.16)
project(qtlab_options VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Reusable option-pricing library: European BSM (M1), American CRR lattice and
# Brent implied-volatility solver (M2A), continuous dividend yield.
add_library(qtlab_options STATIC
  cpp/src/bsm.cpp
  cpp/src/american.cpp
  cpp/src/implied_vol.cpp
  cpp/src/iv_diagnostics.cpp)
target_include_directories(qtlab_options PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(qtlab_options PUBLIC cxx_std_17)

# OE-20 independent finite-difference reference (log-S Crank-Nicolson + Rannacher + PSOR / Brennan-Schwartz).
# Deliberately a SEPARATE library: it shares no source or link dependency with qtlab_options (the CRR pricer it judges).
add_library(qtlab_fd_reference STATIC cpp/src/fd_reference.cpp)
target_include_directories(qtlab_fd_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(qtlab_fd_reference PUBLIC cxx_std_17)

# OE-50 opt-in event-aligned discrete cash-dividend FD solver (reuses qtlab_fd_reference read-only).
add_library(qtlab_discrete_div STATIC cpp/src/discrete_div_fd.cpp)
target_include_directories(qtlab_discrete_div PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_link_libraries(qtlab_discrete_div PUBLIC qtlab_fd_reference)
target_compile_features(qtlab_discrete_div PUBLIC cxx_std_17)

find_package(Threads REQUIRED)

# OE-51 opt-in deterministic Monte Carlo engine (European vanilla + discrete Asian; NO American MC).
add_library(qtlab_mc STATIC cpp/src/mc.cpp)
target_include_directories(qtlab_mc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(qtlab_mc PUBLIC cxx_std_17)
add_executable(oe51_mc_cli cpp/src/oe51_mc_cli.cpp)
target_link_libraries(oe51_mc_cli PRIVATE qtlab_mc Threads::Threads)

# Standalone JSON CLI (M1 legacy flags + M2A --mode/--exercise/--steps/--market-price/--batch-stdin).
add_executable(bsm_pricer_cli cpp/src/bsm_cli.cpp)
target_link_libraries(bsm_pricer_cli PRIVATE qtlab_options)

# Unit + CLI subprocess tests.
enable_testing()
set(QTLAB_OPTIONS_TEST_TARGETS test_bsm test_american test_iv test_cli_m2a test_oe10_diagnostics test_oe50_discrete_div test_oe51_mc)
foreach(tgt ${QTLAB_OPTIONS_TEST_TARGETS})
  add_executable(${tgt} cpp/tests/${tgt}.cpp)
  target_link_libraries(${tgt} PRIVATE qtlab_options)
  target_compile_definitions(${tgt} PRIVATE BSM_CLI_PATH="$<TARGET_FILE:bsm_pricer_cli>")
  add_dependencies(${tgt} bsm_pricer_cli)
  add_test(NAME ${tgt} COMMAND ${tgt})
endforeach()
# OE-10 stress grid evaluates thousands of points; the test fans out over std::thread.
target_link_libraries(test_oe10_diagnostics PRIVATE Threads::Threads)
set_tests_properties(test_oe10_diagnostics PROPERTIES TIMEOUT 3600)
# OE-20: independent FD reference test links ONLY qtlab_fd_reference + Threads (zero link dependency on qtlab_options).
add_executable(test_oe20_benchmark cpp/tests/test_oe20_benchmark.cpp)
target_link_libraries(test_oe20_benchmark PRIVATE qtlab_fd_reference Threads::Threads)
add_test(NAME test_oe20_benchmark COMMAND test_oe20_benchmark)
set_tests_properties(test_oe20_benchmark PROPERTIES TIMEOUT 3600)
target_link_libraries(test_oe50_discrete_div PRIVATE qtlab_discrete_div Threads::Threads)
set_tests_properties(test_oe50_discrete_div PROPERTIES TIMEOUT 3600)
target_link_libraries(test_oe51_mc PRIVATE qtlab_mc Threads::Threads)
set_tests_properties(test_oe51_mc PROPERTIES TIMEOUT 3600)

set(QTLAB_TEST_TARGETS ${QTLAB_OPTIONS_TEST_TARGETS} test_oe20_benchmark)

if(MSVC)
  foreach(tgt qtlab_options qtlab_fd_reference qtlab_discrete_div qtlab_mc bsm_pricer_cli oe51_mc_cli ${QTLAB_TEST_TARGETS})
    target_compile_options(${tgt} PRIVATE /W4 /fp:precise)
  endforeach()
else()
  foreach(tgt qtlab_options qtlab_fd_reference qtlab_discrete_div qtlab_mc bsm_pricer_cli oe51_mc_cli ${QTLAB_TEST_TARGETS})
    target_compile_options(${tgt} PRIVATE -Wall -Wextra)
  endforeach()
endif()
