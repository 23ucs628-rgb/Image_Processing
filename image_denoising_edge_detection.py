"""
Image Denoising, Edge Detection and Thresholding
------------------------------------------------
Run:
    python image_denoising_edge_detection.py --input sample_images/input.jpg --output-dir results

Requires: opencv-python, numpy, matplotlib
"""
from pathlib import Path
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_color_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def add_salt_and_pepper_noise(
    image: np.ndarray, amount: float = 0.30, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add salt-and-pepper noise to a grayscale image."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be between 0 and 1")
    rng = rng or np.random.default_rng()
    noisy = image.copy()
    total_pixels = image.size
    number_of_noisy_pixels = int(total_pixels * amount)
    coordinates = (
        rng.integers(0, image.shape[0], number_of_noisy_pixels),
        rng.integers(0, image.shape[1], number_of_noisy_pixels),
    )
    salt_count = number_of_noisy_pixels // 2
    noisy[coordinates[0][:salt_count], coordinates[1][:salt_count]] = 255
    noisy[coordinates[0][salt_count:], coordinates[1][salt_count:]] = 0
    return noisy


def iterative_median_filter(image: np.ndarray, max_kernel_size: int = 7) -> np.ndarray:
    """
    Apply successive median filters (3x3, 5x5, 7x7).
    Note: this is an iterative median-filter sequence, not the
    adaptive median filtering algorithm.
    """
    if max_kernel_size < 3 or max_kernel_size % 2 == 0:
        raise ValueError("max_kernel_size must be an odd integer >= 3")
    filtered = image.copy()
    for kernel_size in range(3, max_kernel_size + 1, 2):
        filtered = cv2.medianBlur(filtered, kernel_size)
    return filtered


def save_comparison(images: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, (title, image) in zip(axes.flat, images.items()):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    for axis in axes.flat[len(images):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Denoise an image and detect its edges.")
    parser.add_argument("--input", required=True, help="Path to the input image")
    parser.add_argument("--output-dir", default="results", help="Directory for generated outputs")
    parser.add_argument("--noise-amount", type=float, default=0.30, help="Noise proportion (0 to 1)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    color_image = load_color_image(args.input)
    grayscale = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    noisy = add_salt_and_pepper_noise(grayscale, amount=args.noise_amount)
    denoised = iterative_median_filter(noisy, max_kernel_size=7)
    edges = cv2.Canny(denoised, threshold1=100, threshold2=200)
    otsu_threshold, binary = cv2.threshold(
        edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    results = {
        "Grayscale": grayscale,
        "Salt-and-pepper noise": noisy,
        "Iterative median filter": denoised,
        "Canny edges": edges,
        "Otsu threshold": binary,
    }

    for name, image in results.items():
        filename = name.lower().replace(" ", "_").replace("-", "_")
        cv2.imwrite(str(output_dir / f"{filename}.png"), image)

    save_comparison(results, output_dir / "denoising_edge_detection_comparison.png")
    print(f"Otsu threshold value: {otsu_threshold}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
