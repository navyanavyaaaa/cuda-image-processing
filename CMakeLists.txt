cmake_minimum_required(VERSION 3.18)
project(cuda_image_processing LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(cuda_blur
    src/main.cu
    src/image_kernels.cu
)

set_target_properties(cuda_blur PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
