# Digital Image Processing: Enhancement, Denoising & Edge Detection

A Python coursework project demonstrating fundamental digital image processing techniques using OpenCV, NumPy and Matplotlib.

## Project modules

### 1. Image enhancement (`image_enhancement.py`)
Loads an image in grayscale and applies:
- Negative intensity transformation
- Logarithmic transformation
- Reciprocal-based intensity transformation (as explored in the original coursework)
- Power-law transformation
- Root transformation

### 2. Denoising and edge detection (`image_denoising_edge_detection.py`)
- Converts an RGB image to grayscale
- Adds salt-and-pepper noise (30% by default)
- Applies successive median filters (3×3, 5×5 and 7×7)
- Detects edges using the Canny operator
- Applies Otsu's thresholding to the edge image

> **Implementation note:** The original coursework function was named `adaptive_median_filter`, but it applies successive standard median-blur operations. This repository calls it `iterative_median_filter` to describe what the code actually does. It is not the adaptive median filtering algorithm.

## Technologies
- Python
- OpenCV
- NumPy
- Matplotlib

## Setup

Python 3.9 or later is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/digital-image-processing.git
cd digital-image-processing

python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Add an input image

Place an image file in the `sample_images/` folder. For example:

```text
sample_images/input.jpg
```

The sample image is not included in this repository; use an image you have permission to share.

## Run the scripts

Image enhancement:

```bash
python image_enhancement.py --input sample_images/input.jpg --output-dir results
```

Denoising and edge detection:

```bash
python image_denoising_edge_detection.py --input sample_images/input.jpg --output-dir results
```

Generated images and comparison figures are saved in the `results/` folder.

## Repository structure

```text
digital-image-processing/
├── image_enhancement.py
├── image_denoising_edge_detection.py
├── sample_images/
│   └── .gitkeep
├── results/
│   └── .gitkeep
├── requirements.txt
├── .gitignore
└── README.md
```

## Scope and limitations
This is an academic implementation of classical image-processing operations. It does not implement a trained machine-learning or deep-learning model. The filtering sequence is iterative median filtering, not adaptive median filtering. Results depend on the selected input image and noise level.
