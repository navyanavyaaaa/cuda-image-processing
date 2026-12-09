# CUDA Image Processing – GPU-Accelerated Box Blur

## Overview

This project implements **box blur image processing using NVIDIA CUDA**. It applies a blur filter to PPM images by distributing pixel computations across GPU threads.

The project demonstrates how CUDA can be used to accelerate an image-processing task and process multiple images using a batch execution script.

## Features

- CUDA-based box blur implementation.
- Configurable blur radius through command-line arguments.
- Support for small and large PPM images.
- Dataset generation script that creates 200 test images.
- Batch processing script to process all generated images.
- CUDA event-based GPU execution timing.

## Project Structure

```text
cuda-image-processing/
├── README.md
├── CMakeLists.txt
├── .gitignore
├── src/
│   ├── main.cu
│   ├── image_kernels.cu
│   └── image_kernels.cuh
└── scripts/
    ├── generate_dataset.py
    └── run_batch.sh
```

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (including `nvcc`)
- C++17-compatible compiler
- Python 3

## Compilation

Compile the CUDA source files using:

```bash
nvcc -std=c++17 -O2 src/main.cu src/image_kernels.cu -o cuda_blur
```

## Running the Program

The program accepts three command-line arguments:

```bash
./cuda_blur <input_image> <output_image> <blur_radius>
```

For example:

```bash
./cuda_blur input.ppm output.ppm 2
```

This processes `input.ppm` using a box blur radius of 2 and saves the result as `output.ppm`.

Another example using a larger image:

```bash
./cuda_blur large_input.ppm large_output.ppm 3
```

The program reports the image dimensions, processing time, and output location.

## Dataset Generation

A Python script generates 200 test images, each with dimensions of 128 × 128 pixels.

Run:

```bash
python3 scripts/generate_dataset.py
```

The generated images are stored in:

```text
dataset/
└── input/
```

## Batch Processing

To process all generated images, run:

```bash
chmod +x scripts/run_batch.sh
./scripts/run_batch.sh
```

The script processes each input image using the CUDA executable and saves the corresponding blurred image in:

```text
dataset/
└── output/
```

The batch script invokes the CUDA program separately for each image.

## Implementation

The project uses CUDA to parallelize the box blur operation.

For each output pixel, the kernel:
1. Identifies the neighboring pixels within the specified blur radius.
2. Computes the average color values of the neighboring pixels.
3. Writes the averaged values to the corresponding output pixel.

The GPU executes pixel computations in parallel, allowing many pixels to be processed simultaneously.

## Testing

The implementation was tested on:

| Test case | Image dimensions | Blur radius |
|---|---:|---:|
| Small image | 256 × 256 | 2 |
| Large image | 2048 × 2048 | 3 |
| Generated dataset | 200 images of 128 × 128 | 2 |

The batch execution successfully processed all 200 generated images and produced 200 output images.

## Technologies Used

- **CUDA C++** – GPU programming and parallel computation
- **Python** – Test dataset generation
- **Bash** – Batch execution
- **PPM** – Input and output image format

## Author

Navya Gupta
