# ClassNMSW: Real-Time Classification of Non-Recycled Municipal Solid Waste Using Hyperspectral Imaging

This repository contains the official Python implementation for ClassNMSW, a comprehensive framework for the fine-grained subclassification of 22 non-recycled municipal solid waste (NMSW) subclasses under tight industrial constraints.

## Key Features
* **Automated Background Removal:** Unsupervised computer vision pipeline using OpenCV to isolate material blobs without manual thresholding.
* **Variance-Controlled Spectral Selection:** Minimizes computational overhead while retaining critical chemical absorption features (True Spectra).
* **High Performance:** Achieves 98.70% object-wise weighted accuracy (single-sensor) and 100% under NIR17/NIR22 sensor fusion.
* **Industrial Latency:** Optimized rolling-window strategy maintaining end-to-end latency below < 2.0 seconds to fit high-speed conveyor belt operations.

---

## Repository Structure
* `src/`: Core Python modules for preprocessing, feature transformation (SNV + 1st derivative), and MLP network execution.
* `requirements.txt`: List of required Python dependencies.

---

## Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required libraries:
```bash
pip install -r requirements.txt