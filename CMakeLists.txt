cmake_minimum_required(VERSION 3.18)

if(WIN32)
    set(CUDA_TOOLKIT_ROOT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9" CACHE PATH "CUDA Toolkit root directory")
    set(TENSORRT_ROOT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/TensorRT/TensorRT-10.12.0.36" CACHE PATH "TensorRT root directory")
else()
    set(TENSORRT_ROOT_DIR "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT root directory (optional on Linux if installed system-wide)")
endif()

project(miniAlphaZeroGomoku LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(CUDAToolkit REQUIRED)

option(MCTS_ENABLE_PROFILE "Enable in-code MCTS profiling counters and timers" OFF)
option(MCTS_ENABLE_NVTX "Enable NVTX ranges and CUDA profiler API capture" OFF)

# Set C++ standard
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set a default build type if none is specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Add compiler flags
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")
    set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -Wall")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /W3")
    set(CMAKE_CXX_FLAGS_DEBUG "/Zi /Od /W3")
    set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "/O2 /Zi /W3")
    set(CMAKE_EXE_LINKER_FLAGS_RELWITHDEBINFO "/DEBUG")
endif()

# Add include directory
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Find and configure TensorRT (supports both Windows TensorRT SDK and Linux system/tarball installs)
set(_TRT_INCLUDE_HINTS "")
set(_TRT_LIB_HINTS "")
if(TENSORRT_ROOT_DIR AND EXISTS "${TENSORRT_ROOT_DIR}")
    list(APPEND _TRT_INCLUDE_HINTS "${TENSORRT_ROOT_DIR}/include")
    list(APPEND _TRT_LIB_HINTS "${TENSORRT_ROOT_DIR}/lib" "${TENSORRT_ROOT_DIR}/lib64")
endif()
if(NOT WIN32)
    list(APPEND _TRT_INCLUDE_HINTS /usr/include/x86_64-linux-gnu /usr/local/include)
    list(APPEND _TRT_LIB_HINTS /usr/lib/x86_64-linux-gnu /usr/local/lib /usr/local/TensorRT/lib)
endif()

find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${_TRT_INCLUDE_HINTS})
find_library(TENSORRT_NVINFER NAMES nvinfer_10 nvinfer HINTS ${_TRT_LIB_HINTS})
find_library(TENSORRT_NVINFER_PLUGIN NAMES nvinfer_plugin_10 nvinfer_plugin HINTS ${_TRT_LIB_HINTS})
find_library(TENSORRT_NVONNXPARSER NAMES nvonnxparser_10 nvonnxparser HINTS ${_TRT_LIB_HINTS})
find_library(TENSORRT_NVPARSERS NAMES nvparsers_10 nvparsers HINTS ${_TRT_LIB_HINTS})

if(TENSORRT_INCLUDE_DIR AND TENSORRT_NVINFER)
    include_directories("${TENSORRT_INCLUDE_DIR}")
    message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
    message(STATUS "TensorRT nvinfer: ${TENSORRT_NVINFER}")
    set(TENSORRT_FOUND TRUE)
    set(TENSORRT_LIBRARIES ${TENSORRT_NVINFER})
    if(TENSORRT_NVINFER_PLUGIN)
        list(APPEND TENSORRT_LIBRARIES ${TENSORRT_NVINFER_PLUGIN})
    endif()
    if(TENSORRT_NVONNXPARSER)
        list(APPEND TENSORRT_LIBRARIES ${TENSORRT_NVONNXPARSER})
    endif()
    if(TENSORRT_NVPARSERS)
        list(APPEND TENSORRT_LIBRARIES ${TENSORRT_NVPARSERS})
    endif()
else()
    message(WARNING "TensorRT not found (TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR}, TENSORRT_NVINFER=${TENSORRT_NVINFER})")
    set(TENSORRT_FOUND FALSE)
endif()

# Add the main executable
add_executable(main
    src/main.cpp
    src/config.cpp
    src/network.cpp
    src/forbid.cpp
    src/mcts.cpp
    src/GameManager.cpp
)

add_executable(profile_mcts
    src/profile_mcts.cpp
    src/config.cpp
    src/network.cpp
    src/forbid.cpp
    src/mcts.cpp
)

# Find and link threading library
find_package(Threads REQUIRED)

foreach(target main profile_mcts)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_definitions(${target} PRIVATE DEBUG)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_definitions(${target} PRIVATE NDEBUG)
    endif()
    if(MCTS_ENABLE_PROFILE)
        target_compile_definitions(${target} PRIVATE MCTS_ENABLE_PROFILE)
    endif()
    if(MCTS_ENABLE_NVTX)
        target_compile_definitions(${target} PRIVATE MCTS_ENABLE_NVTX)
        if(TARGET CUDA::nvtx3)
            target_link_libraries(${target} PRIVATE CUDA::nvtx3)
        endif()
    endif()

    target_link_libraries(${target} PRIVATE Threads::Threads CUDA::cudart)
    if(TENSORRT_FOUND)
        target_link_libraries(${target} PRIVATE ${TENSORRT_LIBRARIES})
        target_compile_definitions(${target} PRIVATE TENSORRT_ENABLED)
    endif()
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
