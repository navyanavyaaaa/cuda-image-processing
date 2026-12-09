#!/bin/bash

set -e

INPUT_DIR="dataset/input"
OUTPUT_DIR="dataset/output"
RADIUS=2

mkdir -p "$OUTPUT_DIR"

COUNT=0

echo "Starting CUDA batch image processing..."

for input in "$INPUT_DIR"/*.ppm
do
    filename=$(basename "$input")

    ./cuda_blur "$input" "$OUTPUT_DIR/$filename" "$RADIUS"

    COUNT=$((COUNT + 1))
done

echo "--------------------------------"
echo "Batch processing completed!"
echo "Images processed: $COUNT"
echo "Output directory: $OUTPUT_DIR"
echo "--------------------------------"
