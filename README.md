<div align="center">

# 🌌 Inflation Explorer

### An interactive, single-file console for single-field inflation — from the potential to CMB observables, primordial black holes and gravitational waves

[![HTML](https://img.shields.io/badge/single%20file-HTML%20%2B%20JS-E34F26?logo=html5&logoColor=white)](#-quick-start)
[![Plotly](https://img.shields.io/badge/plots-Plotly.js-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![No install](https://img.shields.io/badge/install-none-2CA02C)](#-quick-start)
[![Physics](https://img.shields.io/badge/physics-Mukhanov–Sasaki%20·%20PBH%20·%20SIGW-9467BD)](#-physics-in-one-page)
[![Validated](https://img.shields.io/badge/validated-vs%20independent%20Python%20solver-1F77B4)](#-validation)

<img src="assets/hero.png" width="100%" alt="Inflation Explorer dashboard"/>

<sub>Pick a potential, move a slider, and every panel updates live: slow-roll parameters, e-folds, n<sub>s</sub>–r against Planck, the exact Mukhanov–Sasaki spectrum, the PBH abundance and the induced GW background.</sub>

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🎛️ **11 built-in potentials** | φ², φ⁴, Starobinsky/R², natural, hilltop, small-field, double-well, axion monodromy, power-law plateau, Higgs-like, and a **PBH-forming plateau + Gaussian bump**. Or type your own `V(φ)`. |
| 📐 **Slow-roll engine** | ε(φ), η(φ), N(φ), field-space phase portrait and CMB-normalised spectra, with pivots at N★ = 50 / 55 / 60. |
| 🔬 **Exact Mukhanov–Sasaki solver** | Exact background (no slow-roll), exact pump field, scalar **and** tensor modes for up to ~300 k-modes in a couple of seconds, right in the browser. |
| 🎯 **n<sub>s</sub>–r plane** | Digitised **Planck 2018** 68 % / 95 % contours (Planck, +BK14, +BK14+BAO) with toggles, the **BICEP/Keck 2018** bound r < 0.036, reference models, and your model (slow-roll and exact MS). |
| 🕳️ **Primordial black holes** | Press–Schechter f<sub>PBH</sub>(M) from the MS spectrum, plotted against current limits (EGγ, femtolensing, WD, HSC, EROS, LVK, CMB, …). |
| 〰️ **Induced gravitational waves** | Second-order scalar-induced Ω<sub>GW</sub>h²(f) in radiation domination, against LISA, DECIGO, BBO, ET, CE, LVK, SKA, THEIA, μAres and NANOGrav. |
| 🎨 **Built for teaching** | Dark / light / print-friendly themes, tooltips on every quantity, enlarge-any-plot modal, CSV / PNG / PDF export. |

---

## 🚀 Quick start

No build, no server, no dependencies to install.

```text
1. Download inflation_explorer.html
2. Open it in any modern browser (Chrome, Firefox, Safari, Edge)
```

The page loads Plotly and html2pdf from cdnjs, so the first load needs an internet connection.

**Try this first:** choose **Plateau + Gaussian Bump (PBH)** → tick **Enable MS integration**. Within ~2 s you get an ultra-slow-roll peak in 𝒫<sub>ℛ</sub>, PBHs making up all of the dark matter, and a GW signal in the LISA band.

---

## 🖼️ Gallery

<table>
<tr>
<td width="50%"><img src="assets/nsr.png" alt="n_s–r plane"/><br/><sub><b>n<sub>s</sub>–r plane</b>: Planck 2018 contours, BK18 bound, reference models and your model.</sub></td>
<td width="50%"><img src="assets/ms.png" alt="Mukhanov–Sasaki spectrum"/><br/><sub><b>Exact MS spectrum</b>: scalar and tensor, compared with the slow-roll power law.</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/pbh.png" alt="PBH abundance"/><br/><sub><b>PBHs</b>: 𝒫<sub>ℛ</sub>(k) and f<sub>PBH</sub>(M) against existing limits.</sub></td>
<td width="50%"><img src="assets/gw.png" alt="Induced GWs"/><br/><sub><b>Induced GWs</b>: Ω<sub>GW</sub>h²(f) against current and future detectors.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="assets/nsr_light.png" width="70%" alt="Light theme"/><br/><sub>Every plot follows the selected theme. Shown here: light theme.</sub></td>
</tr>
</table>

---

## 📖 Physics in one page

Reduced Planck units, M<sub>pl</sub> = 1.

**Slow roll.**
$\epsilon_V=\tfrac12(V'/V)^2,\quad \eta_V=V''/V,\quad N(\phi)=\int V/V'\,d\phi,\quad n_s\simeq1-6\epsilon_V+2\eta_V,\quad r\simeq16\epsilon_V$

**Exact background** (time = e-folds N):
$\phi''=-(3-\tfrac12\phi'^2)\,(\phi'+V_\phi/V),\qquad H^2=V/(3-\epsilon_1),\qquad \epsilon_1=\tfrac12\phi'^2,\ \ \epsilon_2=2\phi''/\phi'$

**Mukhanov–Sasaki**, $u_k''+(k^2-z''/z)\,u_k=0$ with $z=a\phi'$, solved for $\mathcal R_k=u_k/z$ with no slow-roll expansion of $z''/z$:
$\mathcal R_k''+(3+\epsilon_2-\epsilon_1)\,\mathcal R_k'+(k/aH)^2\mathcal R_k=0,\qquad \mathcal P_\mathcal R(k)=\frac{k^3}{2\pi^2}|\mathcal R_k|^2_{\rm end}$
Tensors obey $h_k''+(3-\epsilon_1)h_k'+(k/aH)^2h_k=0$. Modes start in the Bunch–Davies vacuum at $k/aH=x_0$ and run to the end of inflation, which ultra-slow-roll models need.

**PBH abundance** (Press–Schechter):
$\sigma=\tfrac49\sqrt{\mathcal P_\mathcal R},\quad \beta=\mathrm{erfc}\!\big(\delta_c/\sqrt2\sigma\big),\quad f_{\rm PBH}(M)\propto\beta\,(M_\odot/M)^{1/2},\qquad \delta_c=0.414,\ \gamma=0.2$

**Induced GWs:** Kohri–Terada radiation-era kernel, $\Omega_{\rm GW}h^2=1.6\times10^{-5}\,\Omega_{\rm GW}(\eta_c)$, $f=1.546\times10^{-15}\,{\rm Hz}\,(k/{\rm Mpc}^{-1})$.

---

## 🕳️ Benchmark: PBHs as all of the dark matter

The **Plateau + Gaussian Bump** preset is Starobinsky inflation times a tiny Gaussian bump,

$$V(\phi)=V_0\left(1-e^{-\sqrt{2/3}\,\phi}\right)^2\left[1+A\,e^{-(\phi-\phi_0)^2/2\sigma^2}\right],\qquad \phi_0=4.10,\ \sigma=0.0159,$$

with $A=1.6076\times10^{-3}$ fine-tuned to 1.5 × 10⁻⁴ below the value that traps the field. N★ = 55.

| Quantity | Value |
|---|---|
| CMB tilt n<sub>s</sub> (exact MS) | 0.9611 |
| Tensor-to-scalar ratio r | 4.3 × 10⁻³ |
| Peak 𝒫<sub>ℛ</sub> | 1.42 × 10⁻² at k = 2.1 × 10¹² Mpc⁻¹ |
| f<sub>PBH</sub><sup>tot</sup> | **1.02**, peaked at M ≈ 1.1 × 10²¹ g (open asteroid-mass window) |
| Peak Ω<sub>GW</sub>h² | 1.6 × 10⁻⁹ at ≈ 4 mHz, inside the LISA band |

<p align="center"><img src="assets/fig2_pbh_gw.png" width="92%" alt="Background, power spectrum, PBH abundance and induced GWs"/></p>
<sub><b>(a)</b> The bump drives a short ultra-slow-roll phase. <b>(b)</b> The exact MS spectrum peaks at 1.4 × 10⁻²; the slow-roll formula misses the peak's shape and position. <b>(c)</b> f<sub>PBH</sub>(M) sits between the white-dwarf and HSC limits. <b>(d)</b> The induced GW signal falls in the LISA, DECIGO and BBO bands.</sub>

> ⚠️ f<sub>PBH</sub> depends exponentially on the peak amplitude: a 1 % change in 𝒫<sub>ℛ,peak</sub> changes f<sub>PBH</sub> by orders of magnitude. The preset sets N★ = 55 automatically. The slow-roll panels are **not** reliable for this model; trust the MS results.

---

## ✅ Validation

The in-browser MS solver was checked against an independent Python solver (SciPy DOP853 background, RK4 modes, converged to 10⁻⁴).

| Model (N★ = 60) | n<sub>s</sub> exact MS | n<sub>s</sub> slow roll | r exact MS |
|---|---|---|---|
| ½ m²φ² | 0.96644 | 0.96696 | 0.1322 |
| Starobinsky | 0.96775 | 0.96789 | 0.00301 |
| λφ⁴ | 0.94950 | 0.95086 | 0.2621 |

- P<sub>ℛ</sub> from the browser and from Python agree to about 0.1 %. For the bump benchmark, f<sub>PBH</sub><sup>tot</sup> agrees to 0.1 % (1.022 vs 1.023).
- Nine of the eleven presets run with their default parameters. The **double-well** and **small-field** defaults give fewer than N★ e-folds, and the page says so: widen the φ range or change the parameters.

<p align="center"><img src="assets/fig1_ms_validation.png" width="85%" alt="Validation of the MS solver"/></p>
<sub>The original MS solver produced an unphysical sawtooth and n<sub>s</sub> > 1. The rewritten solver reproduces the slow-roll n<sub>s</sub> for standard models.</sub>

---

## 🧭 Using the console

1. **Model.** Choose a preset or type `V(φ)`, using `phi`, `**`, `sqrt`, `exp`, `log`, `sin`, `cos`, …. Free symbols become sliders automatically.
2. **Domain and pivot.** Set φ<sub>min</sub>/φ<sub>max</sub> and pick N★ = 50, 55 or 60.
3. **Slow roll.** Read n<sub>s</sub>, r, ε★ and η★ from the observable cards. Green means inside Planck / BK18; red means outside.
4. **Exact spectrum.** Tick **Enable MS integration** and set the number of modes, the sub-horizon start x₀ and the k range. The PBH and GW panels appear automatically once 𝒫<sub>ℛ</sub> has a peak.
5. **n<sub>s</sub>–r.** Toggle the Planck datasets with the chips and switch to **log r** for plateau models.
6. **Export.** Use **⬇ Download** for CSV data, PNG/JPG graphs or a PDF report; **⤢** enlarges any plot.

---

## 📚 Data sources

| Data | Source |
|---|---|
| n<sub>s</sub>–r contours (68 % / 95 %) | Planck 2018 results X, Fig. 8, digitised in [kdemirel/Planck-constraints-r-vs-ns-plot](https://github.com/kdemirel/Planck-constraints-r-vs-ns-plot). The CSV's 68/95 labels are swapped; here they are assigned by nesting. |
| 𝒫<sub>ℛ</sub>, f<sub>PBH</sub> and GW limits and sensitivities | [ouseph444/multimodal-pbh-gamma](https://github.com/ouseph444/multimodal-pbh-gamma) (`fig1/data`, `fig1/Powerspectra`) |
| Tensor bound | BICEP/Keck 2018: r<sub>0.05</sub> < 0.036 (95 % CL) |
| CMB amplitude | A<sub>s</sub> = 2.1 × 10⁻⁹ at k★ = 0.05 Mpc⁻¹ |

---

## ⚙️ Under the hood

- **One file**, about 170 kB of HTML, CSS and vanilla JS. Plotly.js does the plotting; html2pdf does the PDF export.
- **Background:** adaptive Dormand–Prince 5(4) pre-pass (rtol 10⁻¹⁰) to locate the start, then fixed-step RK4 (h = 2 × 10⁻³) on a uniform e-fold grid.
- **Modes:** all k advanced together with RK4 (h ≤ 0.1/x₀). Extra modes are added automatically around sharp peaks.
- **GW kernel:** Gauss–Legendre in s = u − v and a log grid in t = u + v − 1.
- **Typical run:** 120–200 modes in 2–5 s on a laptop.

---

## 📄 Citation

If you use Inflation Explorer in teaching or research, please cite it and the data sources above:

```bibtex
@misc{ouseph_inflation_explorer,
  author       = {Ouseph, C. J.},
  title        = {Inflation Explorer: an interactive console for slow-roll,
                  Mukhanov--Sasaki, PBH and induced-GW calculations},
  howpublished = {\url{https://github.com/ouseph444}},
  year         = {2026}
}
```

<div align="center">

Made by **C. J. Ouseph** · [ouseph444.github.io](https://ouseph444.github.io) · [GitHub @ouseph444](https://github.com/ouseph444)

</div>
