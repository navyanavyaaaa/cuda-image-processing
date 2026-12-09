#include "image_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

std::string ReadToken(std::istream& input) {
    std::string token;
    while (input >> token) {
        if (!token.empty() && token[0] == '#') {
            std::string ignored;
            std::getline(input, ignored);
            continue;
        }
        return token;
    }
    throw std::runtime_error("Unexpected end of PPM header.");
}

struct Image {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
};

Image ReadPpm(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open input file: " + path);
    }

    const std::string magic = ReadToken(file);
    if (magic != "P6") {
        throw std::runtime_error("Input must be a binary PPM (P6) image.");
    }

    Image image;
    image.width = std::stoi(ReadToken(file));
    image.height = std::stoi(ReadToken(file));
    const int max_value = std::stoi(ReadToken(file));

    if (image.width <= 0 || image.height <= 0 || max_value != 255) {
        throw std::runtime_error(
            "Unsupported PPM dimensions or max value (expected 255).");
    }

    file.get();  // Consume the single whitespace character after the header.

    const std::size_t byte_count =
        static_cast<std::size_t>(image.width) * image.height * 3;
    image.pixels.resize(byte_count);
    file.read(reinterpret_cast<char*>(image.pixels.data()),
              static_cast<std::streamsize>(byte_count));

    if (file.gcount() != static_cast<std::streamsize>(byte_count)) {
        throw std::runtime_error("PPM pixel data is incomplete.");
    }
    return image;
}

void WritePpm(const std::string& path, const Image& image) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open output file: " + path);
    }

    file << "P6\n" << image.width << " " << image.height << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.pixels.data()),
               static_cast<std::streamsize>(image.pixels.size()));

    if (!file) {
        throw std::runtime_error("Failed while writing output image.");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0]
                  << " input.ppm output.ppm [radius]\n";
        return EXIT_FAILURE;
    }

    try {
        const int radius = (argc == 4) ? std::stoi(argv[3]) : 2;
        if (radius < 0 || radius > 100) {
            throw std::runtime_error("Radius must be between 0 and 100.");
        }

        Image image = ReadPpm(argv[1]);
        const std::size_t byte_count = image.pixels.size();
        std::vector<unsigned char> output(byte_count);

        unsigned char* device_input = nullptr;
        unsigned char* device_output = nullptr;

        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&device_input), byte_count),"cudaMalloc input");
        try {
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&device_output), byte_count),"cudaMalloc output");
            CheckCuda(cudaMemcpy(device_input, image.pixels.data(), byte_count,
                                 cudaMemcpyHostToDevice),
                      "Copy input to GPU");

            cudaEvent_t start_event;
            cudaEvent_t stop_event;

            CheckCuda(cudaEventCreate(&start_event), "Create start event");
            CheckCuda(cudaEventCreate(&stop_event), "Create stop event");

            CheckCuda(cudaEventRecord(start_event), "Record start event");

            LaunchBoxBlur(device_input, device_output, image.width,
                        image.height, radius);

            CheckCuda(cudaGetLastError(), "Launch box blur kernel");

            CheckCuda(cudaEventRecord(stop_event), "Record stop event");
            CheckCuda(cudaEventSynchronize(stop_event), "Wait for kernel");

            float kernel_time_ms = 0.0f;

            CheckCuda(cudaEventElapsedTime(&kernel_time_ms,
                                        start_event, stop_event),
                    "Calculate kernel time");

            CheckCuda(cudaEventDestroy(start_event), "Destroy start event");
            CheckCuda(cudaEventDestroy(stop_event), "Destroy stop event");

            std::cout << "GPU kernel execution time: "
                    << kernel_time_ms << " ms\\n";

            CheckCuda(cudaDeviceSynchronize(), "Wait for GPU");
            CheckCuda(cudaMemcpy(output.data(), device_output, byte_count,
                                 cudaMemcpyDeviceToHost),
                      "Copy output from GPU");
        } catch (...) {
            cudaFree(device_output);
            cudaFree(device_input);
            throw;
        }

        CheckCuda(cudaFree(device_output), "Free output buffer");
        CheckCuda(cudaFree(device_input), "Free input buffer");

        image.pixels = std::move(output);
        WritePpm(argv[2], image);

        std::cout << "Processed " << image.width << "x" << image.height
                  << " image with box-blur radius " << radius << ".\n"
                  << "Saved result to " << argv[2] << "\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
