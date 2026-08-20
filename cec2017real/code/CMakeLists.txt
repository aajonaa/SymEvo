cmake_minimum_required(VERSION 3.10)
project(cec17_test_func LANGUAGES C)

add_library(cec17_test_func SHARED cec17_test_func.c)

if(NOT WIN32)
  target_link_libraries(cec17_test_func PRIVATE m)
endif()
