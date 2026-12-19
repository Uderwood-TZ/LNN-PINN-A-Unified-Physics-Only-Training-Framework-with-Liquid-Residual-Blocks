<div align="center">

<img src="assets/lnn-pinn-hero.svg" alt="LNN-PINN — A Unified Physics-Only Training Framework with Liquid Residual Blocks" width="100%" />

<h1>LNN-PINN</h1>
<p><strong>A Unified Physics-Only Training Framework with Liquid Residual Blocks</strong></p>

[![Paper](https://img.shields.io/badge/Computer%20Physics%20Communications-326%20(2026)-145A8D?style=flat-square)](https://doi.org/10.1016/j.cpc.2026.110237)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.cpc.2026.110237-0C8290?style=flat-square)](https://doi.org/10.1016/j.cpc.2026.110237)
![PyTorch](https://img.shields.io/badge/PyTorch-physics--only%20training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Benchmarks](https://img.shields.io/badge/Benchmarks-6%20PDE%20systems-6859BC?style=flat-square)
[![GitHub stars](https://img.shields.io/github/stars/Uderwood-TZ/LNN-PINN-A-Unified-Physics-Only-Training-Framework-with-Liquid-Residual-Blocks?style=flat-square)](https://github.com/Uderwood-TZ/LNN-PINN-A-Unified-Physics-Only-Training-Framework-with-Liquid-Residual-Blocks/stargazers)

**Ze Tao · Hanxuan Wang · Fujun Liu**

📄 **Published in *Computer Physics Communications*, 326 (2026), 110237.**

[Journal Paper](https://doi.org/10.1016/j.cpc.2026.110237) · [Method](#method) · [Benchmarks](#benchmarks) · [Results](#results) · [Quick Start](#quick-start) · [Citation](#citation)

</div>

---

## ✨ Overview

**LNN-PINN** is a physics-informed neural solver that introduces trainable liquid residual blocks into the hidden-state propagation of a PINN. It targets the internal representation used to reconstruct physical fields and their derivatives. The physics-based loss, collocation protocol, optimizer, training horizon and shared MLP backbone are preserved in the controlled comparison with the plain PINN.

The published study evaluates six forward PDE benchmarks spanning transport, elliptic reconstruction, heat conduction, higher-order anisotropic operators and coupled relativistic viscous-fluid systems. The reported fixed-grid errors show substantial improvements in the scalar problems and field-dependent gains in the strongly coupled problems.

<div align="center">
<table>
<tr>
<td align="center"><strong>6</strong><br/>PDE benchmarks</td>
<td align="center"><strong>4</strong><br/>Methods in Tables 1–6</td>
<td align="center"><strong>8</strong><br/>Fields in each fluid case</td>
<td align="center"><strong>4th</strong><br/>Maximum derivative order</td>
</tr>
</table>
</div>

<a name="method"></a>

## 🚀 Method highlights

| Component | Scientific role |
| --- | --- |
| **Liquid residual blocks** | Refine the hidden feature representation with trainable channel-wise modulation. |
| **Width-preserving propagation** | Maintain the shared MLP hidden width and stage count in the matched PINN comparison. |
| **Physics-only optimization** | Optimize the backbone and liquid parameters jointly through PDE, boundary and initial-condition residuals. |
| **Controlled evaluation** | Use matched training controls and fixed-grid analytical or numerical references to evaluate reconstruction accuracy. |
| **Multi-field capability** | Apply the unified formulation to scalar PDEs and eight-field relativistic viscous-fluid benchmarks. |

The liquid residual transformation (Eq. 18 of the paper) is

$$\mathcal{L}_l(h)=h+\operatorname{Diag}(\alpha_l)\tanh(A_lh+c_l).$$

Here $\alpha_l$ is a trainable channel-wise modulation vector. The matrices $A_l$ and biases $c_l$ are additional method-specific parameters, while the common feedforward backbone has the same dimensions as the matched plain PINN. All parameters are learned using the existing physics-only objective.

<details>
<summary>View the original framework figure (Fig. 1)</summary>

<div align="center">
<img width="920" alt="Figure 1 — LNN-PINN framework from the published study" src="https://github.com/user-attachments/assets/b0061024-0d0f-43b5-a87e-651e7914cb1c" />
<br/><sub>Figure 1. LNN-PINN framework. <a href="Figs/F1.png">Repository figure</a> · <a href="https://doi.org/10.1016/j.cpc.2026.110237">Journal paper</a></sub>
</div>

</details>

<a name="benchmarks"></a>

## 📊 Benchmark gallery

Figures 2–7 compare training-loss histories, reference fields, predicted fields and absolute-error distributions for LNN-PINN, PINN, RA-PINN and XPINN.

<table>
<tr>
<td align="center" width="50%"><a href="Figs/F2.pdf"><img src="assets/figure-2-preview.webp" width="100%" alt="Figure 2 — Advection-reaction reconstruction and errors" /></a><br/><strong>01 · 1D advection–reaction</strong><br/><sub>Scalar transport · Drift–decay</sub></td>
<td align="center" width="50%"><a href="Figs/F3.pdf"><img src="assets/figure-3-preview.webp" width="100%" alt="Figure 3 — Mixed-boundary Laplace reconstruction and errors" /></a><br/><strong>02 · 2D Laplace equation</strong><br/><sub>Mixed Dirichlet–Neumann boundaries</sub></td>
</tr>
<tr>
<td align="center" width="50%"><a href="Figs/F4.png"><img src="assets/figure-4-preview.webp" width="100%" alt="Figure 4 — Circular silicon plate temperature reconstruction and errors" /></a><br/><strong>03 · Steady silicon-plate heating</strong><br/><sub>Circular domain · Convective boundary</sub></td>
<td align="center" width="50%"><a href="Figs/F5.pdf"><img src="assets/figure-5-preview.webp" width="100%" alt="Figure 5 — Anisotropic Poisson-beam reconstruction and errors" /></a><br/><strong>04 · Anisotropic Poisson–beam equation</strong><br/><sub>Fourth-order automatic differentiation</sub></td>
</tr>
<tr>
<td align="center" width="50%"><a href="Figs/F6.pdf"><img src="assets/figure-6-preview.webp" width="100%" alt="Figure 6 — Relativistic viscous-fluid benchmark I" /></a><br/><strong>05 · Relativistic viscous fluid I</strong><br/><sub>Eight coupled physical fields</sub></td>
<td align="center" width="50%"><a href="Figs/F7.pdf"><img src="assets/figure-7-preview.webp" width="100%" alt="Figure 7 — Relativistic viscous-fluid benchmark II" /></a><br/><strong>06 · Relativistic viscous fluid II</strong><br/><sub>Alternative analytical state</sub></td>
</tr>
</table>

<sub>Click any panel to open the original repository figure. Reference solutions are analytical for five benchmarks and obtained from MATLAB for the silicon-plate heating problem.</sub>

<a name="results"></a>

## 📈 Quantitative results

### Scalar reconstruction

The following values are the fixed-grid RMSE results reported in Tables 1–4 of the published article. Reduction is measured relative to the plain PINN.

| Benchmark | Plain PINN | LNN-PINN | RMSE reduction |
| --- | ---: | ---: | ---: |
| 1D advection–reaction | 1.077 × 10⁻² | **1.156 × 10⁻³** | **89.3%** |
| 2D Laplace | 1.367 × 10⁻² | **2.058 × 10⁻³** | **84.9%** |
| Circular silicon-plate heating | 7.0219 × 10⁻⁴ | **1.9785 × 10⁻⁴** | **71.8%** |
| Anisotropic Poisson–beam | 9.643 × 10⁻⁴ | **5.529 × 10⁻⁴** | **42.7%** |

### Coupled relativistic viscous fluids

Both systems reconstruct $v_x$, $v_y$, $\epsilon$, $n$, $\Pi$, $\pi_{xx}$, $\pi_{xy}$ and $\pi_{yy}$. In benchmark I, LNN-PINN has the lowest reported error for all eight fields on all five metrics (Table 5). In benchmark II, its RMSE improves in six of eight fields relative to the plain PINN, which retains lower RMSE for $\Pi$ and $\pi_{xy}$ (Table 6).

The paper reports RMSE, MSE, MAE, relative $L^2$ error and maximum absolute error, alongside runtime. Table 7 also reports parameter counts, evaluation times and peak GPU memory. The observed accuracy gains and computational costs vary with the benchmark.

<a name="quick-start"></a>

## ⚡ Quick start

### 1. Download the code and stored outputs

Install Git LFS to retrieve the training scripts, figures and numerical records stored through large-file tracking.

```bash
git lfs install
git clone https://github.com/Uderwood-TZ/LNN-PINN-A-Unified-Physics-Only-Training-Framework-with-Liquid-Residual-Blocks.git
cd LNN-PINN-A-Unified-Physics-Only-Training-Framework-with-Liquid-Residual-Blocks
git lfs pull
```

### 2. Prepare the Python environment

The training scripts use PyTorch, NumPy and Matplotlib. The aggregate plotting utilities additionally import pandas and Pillow.

```bash
python -m pip install torch numpy matplotlib pandas pillow
```

The benchmark training scripts select CUDA when available and fall back to CPU. For GPU training, install the PyTorch build appropriate for your system.

### 3. Run the mixed-boundary Laplace benchmark

```bash
cd "Laplace2D_UnitSquare_DirTopBot_NeuLeftRight/LNN-PINN/1e-3"
python LNN-PINN1e-3.py
```

The script uses learning rate `1e-3` and 8,000 training epochs. It evaluates the harmonic field against the analytical reference and saves the predicted field, loss histories, error maps and computational-cost records. The training run can take substantial time depending on hardware.

### 4. Explore all six training cases

| Benchmark | LNN-PINN training entry point |
| --- | --- |
| Advection–reaction | [`LNN-PINN1e-3.py`](%EF%BC%88Drift%E2%80%93Decay%EF%BC%89/LNN-PINN/1e-3/LNN-PINN1e-3.py) |
| Laplace | [`LNN-PINN1e-3.py`](Laplace2D_UnitSquare_DirTopBot_NeuLeftRight/LNN-PINN/1e-3/LNN-PINN1e-3.py) |
| Silicon-plate heating | [`lnn_circle_heat_full_outputs.py`](Si/LNN-PINN/1e-3/lnn_circle_heat_full_outputs.py) |
| Anisotropic Poisson–beam | [`lnn_pinn_with_full_outputs.py`](Anisotropic%20Poisson%E2%80%93Beam%20Equation%20%28APBE%29/LNN-PINN/3e-4/lnn_pinn_with_full_outputs.py) |
| Relativistic viscous fluid I | [`lnn_pinn_relativistic2d_steady_caseB.py`](Appendix/RF1/LNN-PINN/1e-3/lnn_pinn_relativistic2d_steady_caseB.py) |
| Relativistic viscous fluid II | [`lnn_pinn_relativistic2d_steady_caseC.py`](Appendix/RF2/LNN-PINN/1e-3/lnn_pinn_relativistic2d_steady_caseC.py) |

## 📂 Reproducibility resources

| Resource | Contents |
| --- | --- |
| [`Appendix/`](Appendix) | Six learning-rate sweep series and their implementation settings. |
| [`Figs/`](Figs) | Original figures from the paper. |
| [`_F2_style_summary_outputs_v18/`](_F2_style_summary_outputs_v18) | Integrated comparison plots for the benchmark suite. |
| [`lr_sweep_plots/`](lr_sweep_plots) | Learning-rate sensitivity plots. |
| [`plot_all_cases_like_F2_v21_fix_extend_smoketested.py`](plot_all_cases_like_F2_v21_fix_extend_smoketested.py) | Aggregate benchmark visualization utility. |

The published Appendices D–I give the case-specific architecture, parameter counts, sampling settings, optimization horizons, evaluation grids and learning-rate sensitivity analyses.

<a name="citation"></a>

## 📖 Citation

If you use LNN-PINN in your research, please cite the published article.

**Ze Tao, Hanxuan Wang, Fujun Liu.** LNN-PINN: A unified physics-only training framework with liquid residual blocks. *Computer Physics Communications*, 326 (2026), 110237. [DOI](https://doi.org/10.1016/j.cpc.2026.110237).

```bibtex
@article{tao2026lnn,
  title   = {LNN-PINN: A unified physics-only training framework with liquid residual blocks},
  author  = {Tao, Ze and Wang, Hanxuan and Liu, Fujun},
  journal = {Computer Physics Communications},
  volume  = {326},
  pages   = {110237},
  year    = {2026},
  doi     = {10.1016/j.cpc.2026.110237},
  publisher = {Elsevier}
}
```

---

<div align="center">
  <sub>Computational physics · Scientific machine learning · Physics-informed neural networks</sub>
</div>
