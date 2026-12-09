#ifndef IMAGE_KERNELS_CUH_
#define IMAGE_KERNELS_CUH_

#include <cuda_runtime.h>

void LaunchBoxBlur(const unsigned char* input,
                   unsigned char* output,
                   int width,
                   int height,
                   int radius,
                   cudaStream_t stream = nullptr);

#endif  // IMAGE_KERNELS_CUH_
