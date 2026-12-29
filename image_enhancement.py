"""
Image Enhancement using Intensity Transformations
------------------------------------------------
Run:
    python image_enhancement.py --input sample_images/input.jpg --output-dir results

Requires: opencv-python, numpy, matplotlib
"""
from pathlib import Path
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_grayscale_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip an image to the valid 8-bit range and convert its data type."""
    return np.clip(image, 0, 255).astype(np.uint8)


def negative_transformation(image: np.ndarray) -> np.ndarray:
    return 255 - image


def logarithmic_transformation(image: np.ndarray) -> np.ndarray:
    image_float = image.astype(np.float32)
    scale = 255.0 / np.log1p(image_float.max()) if image_float.max() > 0 else 1.0
    return to_uint8(scale * np.log1p(image_float))


def reciprocal_based_transformation(image: np.ndarray) -> np.ndarray:
    """
    Reproduces the reciprocal-style intensity formula explored in the
    original coursework, with clipping for a valid 8-bit output.
    """
    image_float = image.astype(np.float32)
    transformed = 255.0 - (255.0 / np.maximum(image_float, 1e-10))
    return to_uint8(transformed)


def power_law_transformation(image: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    return to_uint8(np.power(normalized, gamma) * 255.0)


def root_transformation(image: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    return to_uint8(np.power(normalized, 1.0 / gamma) * 255.0)


def save_image_grid(images: dict, output_path: Path) -> None:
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
    parser = argparse.ArgumentParser(description="Apply intensity transformations to a grayscale image.")
    parser.add_argument("--input", required=True, help="Path to the input image")
    parser.add_argument("--output-dir", default="results", help="Directory for generated outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = load_grayscale_image(args.input)

    results = {
        "Original": image,
        "Negative": negative_transformation(image),
        "Logarithmic": logarithmic_transformation(image),
        "Reciprocal-based": reciprocal_based_transformation(image),
        "Power law (gamma=2)": power_law_transformation(image, gamma=2.0),
        "Root (gamma=2)": root_transformation(image, gamma=2.0),
    }

    for name, transformed in results.items():
        filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        cv2.imwrite(str(output_dir / f"{filename}.png"), transformed)

    save_image_grid(results, output_dir / "enhancement_comparison.png")
    print(f"Saved {len(results)} images and comparison figure to: {output_dir}")


if __name__ == "__main__":
    main()
