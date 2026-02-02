cmake_minimum_required(VERSION 3.16)
project(my_asr_test_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

add_executable(my_asr_test src/main.cpp)

target_include_directories(my_asr_test PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/sherpa-onnx/include
)

target_link_directories(my_asr_test PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/sherpa-onnx/lib
)

target_link_libraries(my_asr_test PRIVATE
  sherpa-onnx-c-api
  onnxruntime
  ohaudio
  pthread
)
