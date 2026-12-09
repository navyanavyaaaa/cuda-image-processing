import os

INPUT_DIR = "dataset/input"
NUM_IMAGES = 200
WIDTH = 128
HEIGHT = 128

os.makedirs(INPUT_DIR, exist_ok=True)

for image_id in range(NUM_IMAGES):
    filename = os.path.join(INPUT_DIR, f"image_{image_id:03d}.ppm")

    with open(filename, "wb") as f:
        f.write(f"P6\n{WIDTH} {HEIGHT}\n255\n".encode())

        for y in range(HEIGHT):
            for x in range(WIDTH):
                r = (x + image_id * 13) % 256
                g = (y + image_id * 7) % 256
                b = (x + y + image_id * 17) % 256

                f.write(bytes([r, g, b]))

print(f"Generated {NUM_IMAGES} images of size {WIDTH}x{HEIGHT}.")
