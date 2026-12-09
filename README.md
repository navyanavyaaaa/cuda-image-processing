# CUDA Image Processing

A small CUDA project that applies a box blur to a PPM image. Each CUDA thread processes one output pixel, allowing many pixels to be processed in parallel on the GPU.

## Features

- Reads and writes binary PPM (`P6`) images.
- Applies a configurable box blur using a CUDA kernel.
- Handles image boundaries by clamping sample coordinates.
- Provides a simple command-line interface.

## Requirements

- NVIDIA GPU with a compatible CUDA-capable driver
- CUDA Toolkit (`nvcc`)
- CMake 3.18 or newer

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

Alternatively, compile directly:

```bash
nvcc -std=c++17 -O2 src/main.cu src/image_kernels.cu -o cuda_blur
```

## Run

```bash
./build/cuda_blur input.ppm output.ppm [radius]
```

Example:

```bash
./build/cuda_blur input.ppm blurred.ppm 3
```

`radius` is optional and defaults to `2`. A radius of `2` uses a 5 × 5 neighborhood for each output pixel.

## Input format

The input must be a binary PPM image (`P6`) with 8-bit RGB channels. Convert an image to PPM with ImageMagick, for example:

```bash
magick photo.jpg -depth 8 input.ppm
```

## How it works

1. The host reads the PPM image into an RGB byte array.
2. The input pixels are copied from host memory to GPU memory.
3. A CUDA kernel assigns one thread to each output pixel. The thread averages the RGB values in the surrounding square neighborhood.
4. The output is copied back to host memory and written as a PPM image.

The implementation is intended as a clear starter project. Performance depends on image dimensions, GPU model, and blur radius. No speedup is claimed without measurements on the target machine.

## Repository structure

```text
.
├── CMakeLists.txt
├── README.md
├── .gitignore
└── src
    ├── image_kernels.cu
    ├── image_kernels.cuh
    └── main.cu
```

## Suggested extensions

- Add grayscale conversion or edge detection.
- Compare GPU execution time with a CPU implementation.
- Experiment with different block dimensions.
- Record results for several image sizes and blur radii.
