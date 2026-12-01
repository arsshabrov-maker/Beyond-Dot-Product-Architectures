# Beyond Dot-Product Layers: 9 Novel PyTorch Architectures vs. Standard MLP and ResNet Across 5 ML Challenges
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24719551.svg)](https://doi.org/10.5281/zenodo.24719551)
**Author:** Arsenii Shabrov  
**Framework:** PyTorch | **Evaluation Protocol:** Equal Parameter Budget × 5 Random Seeds (`42, 100, 777, 2024, 9999`)  

Can physics-inspired, topological, and combinatorial neural layers outperform parameter-matched **Standard MLPs** and **ResNet-MLPs** on core failure modes of modern deep learning?

In this repository, **9 original PyTorch architectures** are benchmarked under strict parameter parity against **Standard MLP** and **ResNet-MLP** baselines across **5 real-world and stress-test challenges** (reported as `mean ± std` over 5 seeds):

![Grand Benchmark Results]<img width="4174" height="1654" alt="grand_benchmark_results" src="https://github.com/user-attachments/assets/685571ac-ea09-4181-9460-fbac57bd8f68" />

---

## 📊 Final Grand Leaderboard (5 Challenges × 5 Random Seeds)

Four original architectures outperformed both **Standard MLP** (`78.78% ± 0.72%`) and **ResNet-MLP** (`78.30% ± 1.08%`) in overall grand mean accuracy:

| Rank | Architecture | Avg. Params | Grand Mean (`mean ± std`) ↑ | Key Strength & #1 Challenge Victory |
| :---: | :--- | :---: | :---: | :--- |
| **#1** | **`Selective8SubgroupNet (NO Act)`** | `7,061` | **`79.26% ± 1.32%`** | **#1 on Split-Digits Continual (`29.16% ± 3.98%` vs. `16.53%` MLP)** with **zero activation functions** |
| **#2** | **`PerimeterTopologyNet`** | `6,621` | **`78.98% ± 0.85%`** | **#1 on Real Digits 8×8 Vision (`96.93% ± 0.26%`)** with low seed variance |
| **#3** | **`SuperfluidHeliumNet`** | `6,716` | **`78.88% ± 0.76%`** | Lowest variance (`±0.76%`) across all non-baseline architectures |
| **#4** | **`HybridTailNet`** | `6,630` | **`78.85% ± 1.51%`** | **`100.00% ± 0.00%`** on Nested Circles & #3 on Micro-Signal in 4× Noise (`97.28%`) |
| #5 | `Standard MLP (Baseline)` | `6,581` | `78.78% ± 0.72%` | #1 on Micro-Signal in 4× Noise (`97.64%`), collapses on Continual Learning (`16.53%`) |
| #6 | `ResNet-MLP (Skip Baseline)` | `6,821` | `78.30% ± 1.08%` | Outperformed by 4 novel architectures in grand mean and by `+10.76%` on OOD + Outliers |
| #7 | **`ElasticConservationNet`** | `6,366` | `78.16% ± 1.34%` | **#1 on Real Digits 8×8 Vision (`96.93% ± 0.62%`)** with fewer parameters |
| #8 | **`MultiScaleScannerNet`** | `6,577` | `78.16% ± 1.53%` | **#2 on Medical OOD Shift + 25% Outliers (`84.33%`)** & #2 on Micro-Signal (`97.32%`) |
| #9 | **`AutopoieticMetabolismNet`** | `6,584` | `78.06% ± 0.87%` | **#1 on Medical OOD Shift + 25% Outliers (`85.26% ± 0.68%`)** & **`100.00% ± 0.00%`** on Circles |
| #10 | **`Selective8SubgroupNet (+ GELU)`** | `7,061` | `77.91% ± 1.50%` | `99.93% ± 0.13%` on Nonlinear Nested Circles |
| #11 | **`CellAndEdgeNeuronNet`** | `1,714` | `75.92% ± 1.52%` | **`100.00% ± 0.00%`** on Nested Circles using **3.8× fewer parameters (`1,714`)** |

---

## 🔬 Per-Challenge Breakdown (`mean ± std`, 5 Seeds)

1. **Split-Digits Continual Learning (5 Sequential Tasks, No Replay):**
   * **#1 `Selective8SubgroupNet (NO Act)`:** **`29.16% ± 3.98%`** vs. `ResNet-MLP` (`23.20% ± 2.73%`) and `Standard MLP` (`16.53% ± 2.05%`). Value-conditioned stopping gates (`≈, <, >, ∞`) without pointwise activations naturally isolate task pathways and reduce catastrophic forgetting by **+12.63%** over standard MLPs.
2. **Real Digits 8×8 (10-Class Spatial Vision):**
   * **#1 `PerimeterTopologyNet` (`96.93% ± 0.26%`) & `ElasticConservationNet` (`96.93% ± 0.62%`)** vs. `ResNet-MLP` (`96.84%`) and `Standard MLP` (`96.04%`).
3. **Medical OOD Covariate Shift + 25% Extreme Outliers (*Breast Cancer*):**
   * **#1 `AutopoieticMetabolismNet` (`85.26% ± 0.68%`)** vs. `Standard MLP` (`83.74% ± 0.68%`) and `ResNet-MLP` (`74.50% ± 1.64%`) — a **+10.76% resilience gain** over residual networks.
4. **Nonlinear Nested Circles Manifold:**
   * **#1 `AutopoieticMetabolismNet`, `HybridTailNet`, and `CellAndEdgeNeuronNet`:** **`100.00% ± 0.00%`** across all 5 seeds (with `CellAndEdgeNeuronNet` achieving `100%` using only `1,514` parameters).
5. **Subtle Micro-Signal (`0.25×`) Buried in `4×` Loud Noise:**
   * `Standard MLP` (`97.64% ± 0.32%`), `MultiScaleScannerNet` (`97.32% ± 0.59%`), `HybridTailNet` (`97.28% ± 0.27%`).

---

## 🔗 Individual Architecture Repositories & Preprints
* [`AutopoieticMetabolismNet`]([https://github.com](https://github.com/arsshabrov-maker/AutopoieticMetabolismNet)) — 6-Agent Hierarchical Structural Metabolism (`DOI: 10.5281/zenodo.24623831`)
* [`ElasticConservationNet`]([https://github.com](https://github.com/arsshabrov-maker/ElasticConservationNet)) — Amplitude-Driven Edge-Budget Conservation (`α + (1 - α) = 1`)
* [`ConstructiveMultiFloorNet`]([https://github.com](https://github.com/arsshabrov-maker/ConstructiveMultiFloorNet-v1.0.0-Initial-Release-Preprint)) — Beam-Search Floor Growth & Raw Passthrough
* [`PerimeterTopologyNet`]([https://github.com](https://github.com/arsshabrov-maker/PerimeterTopologyNet)) — Closed-Contour Triangle Neuron Bases (`DOI: 10.5281/zenodo.24419342`)
* [`MultiScaleScannerNet`]([https://github.com](https://github.com/arsshabrov-maker/MultiScaleScannerNet)) — 5-Stream Hierarchical Observers (`DOI: 10.5281/zenodo.24348936`)
* [`HybridTailNet`]([https://github.com](https://github.com/arsshabrov-maker/HybridTailNet)) — Dynamic Topological Metadata Tails (`DOI: 10.5281/zenodo.24243847`)

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python run_5seed_benchmark.py
```
---

## 📜 Citation

If you use **Beyond-Dot-Product-Architectures** in your research, please cite this benchmark preprint:

```bibtex
@software{beyond_dot_product_architectures_2026,
  author       = {Shabrov, Arsenii},
  title        = {Beyond-Dot-Product-Architectures v1.0.0: 5-Seed Comparative Benchmark \& Preprint},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24719551},
  url          = {https://doi.org/10.5281/zenodo.24719551}
}
```
