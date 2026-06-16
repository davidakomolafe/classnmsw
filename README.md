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

@article{akomolafe2026classnmsw,
  author    = {Akomolafe, David and Klinger, Jordan and Saha, Nepu and Kuns, Miranda and Linck, Martin and El Zahab, Zach and Bhattacharyya, Debangsu},
  title     = {ClassNMSW- a real-time classification approach for non-recycled municipal solid waste using hyperspectral imaging},
  journal   = {Computers \& Chemical Engineering},
  volume    = {213},
  pages     = {109742},
  year      = {2026},
  doi       = {10.1016/j.compchemeng.2026.109742},
  url       = {[https://doi.org/10.1016/j.compchemeng.2026.109742](https://doi.org/10.1016/j.compchemeng.2026.109742)}
}
