#include "image_kernels.cuh"

#include <algorithm>

namespace {

__global__ void BoxBlurKernel(const unsigned char* input,
                              unsigned char* output,
                              int width,
                              int height,
                              int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int channel_sums[3] = {0, 0, 0};
    int sample_count = 0;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int sample_y = max(0, min(height - 1, y + dy));
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sample_x = max(0, min(width - 1, x + dx));
            const int pixel_index = (sample_y * width + sample_x) * 3;

            channel_sums[0] += input[pixel_index];
            channel_sums[1] += input[pixel_index + 1];
            channel_sums[2] += input[pixel_index + 2];
            ++sample_count;
        }
    }

    const int output_index = (y * width + x) * 3;
    output[output_index] =
        static_cast<unsigned char>(channel_sums[0] / sample_count);
    output[output_index + 1] =
        static_cast<unsigned char>(channel_sums[1] / sample_count);
    output[output_index + 2] =
        static_cast<unsigned char>(channel_sums[2] / sample_count);
}

}  // namespace

void LaunchBoxBlur(const unsigned char* input,
                   unsigned char* output,
                   int width,
                   int height,
                   int radius,
                   cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);

    BoxBlurKernel<<<grid, block, 0, stream>>>(
        input, output, width, height, radius);
}
