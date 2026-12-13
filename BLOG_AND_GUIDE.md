# How We Built a Thermal-Aware Silicon Photonic Neural Processor From Scratch (A-to-Z Guide)

> **Authors**: **Akshay Kumar Hudedmani** (CSE — Photonic Compiler, PyTorch HAT/TCAT, ITD) & **Taniya Sana** (ECE — Ansys Lumerical FDE, Directional Coupler, INTERCONNECT, 2D Heat PDE)  
> **Live Interactive Workbench**: [https://akshaykumarhudedmani.github.io/photonic-neural-network/](https://akshaykumarhudedmani.github.io/photonic-neural-network/)

If you have ever wondered how an **AI neural network can run on beams of laser light instead of electricity**—and how a Computer Science (CSE) student and an Electronics & Communication (ECE) student actually build one together from Day 1—this guide walks through every single step in plain English.

No PhD jargon left unexplained. Every physics term, every CSE algorithm, and every Python library is broken down so a beginner can understand it and rebuild the whole project from scratch.

---

## 1. The Problem We Are Solving (And Why It Matters)

### Why GPUs Hit a Wall
Modern AI models spend most of their time doing one math operation over and over: **matrix-vector multiplication** ($y = W \cdot x$). On electronic chips (CPUs/GPUs):
1. **The Memory Bottleneck (von Neumann Bottleneck)**: Moving numbers back and forth between memory and compute cores across copper wires burns **$>80\%$ of total inference energy** and creates **RC interconnect delays** (wires charging and discharging like tiny capacitors).
2. **Heat & Speed Limits**: Pushing electricity faster through nanoscale copper wires creates resistive heat.

### Why Computing with Light Is Radical
Instead of pushing electrons through copper, **Silicon Photonics** sends **infrared laser light ($\lambda = 1550\text{ nm}$)** through microscopic silicon pipes called **waveguides** on a standard silicon chip (**SOI — Silicon-on-Insulator**).
- As light passes through a grid of optical switches (**MZIs — Mach-Zehnder Interferometers**), waves interfere with each other—physically performing matrix multiplication **at the speed of light ($7.0\text{ ps}$ time-of-flight)** with **$<0.85\text{ fJ/MAC}$** (femtojoules per multiply-accumulate).

### The Hidden Villain: Lateral Thermal Crosstalk
To program an AI weight matrix onto a photonic chip, each MZI needs tiny titanium micro-heaters to slightly warm the silicon waveguide (changing its refractive index via the **thermo-optic effect**).
- **The catch**: Heat doesn't stay in one spot! Just like a frying pan warms the air around it, heat from MZI #1 bleeds sideways into MZI #2, #3, and #4 (**lateral thermal crosstalk**).
- On a tiny $4\times 4$ chip (6 MZIs), this is annoying. On a larger $16\times 16$ chip (**120 MZIs**), the accumulated heat bleed scrambles the optical phase shifts so badly that **10-class MNIST accuracy collapses from $71.0\%$ down to $17.3\%$** (barely better than a $10\%$ random coin flip!).

**Our Goal**: Solve thermal crosstalk across *both* hardware physics (ECE) and AI training/compilation (CSE) so large photonic neural processors stay accurate at scale.

---

## 2. Plain-English Glossary (ECE, Physics & CSE Terms)

| Term | Plain-English Meaning |
| :--- | :--- |
| **SOI ($220\text{ nm}$)** | *Silicon-on-Insulator*: A wafer sandwich with a $220\text{ nm}$-thick silicon top layer on top of insulating glass ($\text{SiO}_2$). Light stays trapped inside the silicon core because silicon has a much higher refractive index ($\sim 3.48$) than glass ($\sim 1.44$). |
| **FDE (Finite-Difference Eigenmode)** | A numerical solver that slices a waveguide cross-section into a grid and solves Maxwell's equations to find what shape the light beam takes inside it and how fast it travels. |
| **$n_{\text{eff}}$ & $n_g$** | **Effective index ($n_{\text{eff}}$)** tells you how much slower light's phase travels in the waveguide vs. vacuum ($n_{\text{eff}} = 2.3505$). **Group index ($n_g$)** tells you how fast a *pulse* of light travels ($n_g = 4.2107$), which determines chip latency. |
| **Directional Coupler ($L_{3\text{dB}}$)** | Two waveguides placed very close together ($200\text{ nm}$ gap). Light "leaks" evanescently from one to the other. At exact length $L_{3\text{dB}} = 34.73\ \mu\text{m}$, $50\%$ of the light jumps over and $50\%$ stays—a perfect $50:50$ optical beam splitter. |
| **MZI (Mach-Zehnder Interferometer)** | The fundamental "neuron/weight" cell: two $50:50$ couplers with two phase-shifting arms ($\theta$ and $\phi$) in between. Heating an arm shifts the phase, controlling how much light exits port 1 vs. port 2. |
| **SVD ($W = U \Sigma V^\dagger$)** | *Singular Value Decomposition*: A linear algebra trick that splits *any* AI weight matrix $W$ into two pure rotation/unitary matrices ($U, V^\dagger$) and one diagonal scaling list ($\Sigma$). |
| **Clements Decomposition** | A 2016 algorithm that converts any unitary matrix ($U$ or $V^\dagger$) into a neat rectangular grid of $2\times 2$ MZI phase angles $(\theta, \phi)$. |
| **Touchstone (`.s4p`) & S-Parameters** | Industry-standard file format storing how much light enters Port $j$ and exits Port $i$ ($S_{ij}$) across a range of wavelengths ($1500\text{–}1600\text{ nm}$). |
| **2D Poisson-Helmholtz PDE** | The differential equation describing how heat spreads sideways from a micro-heater and leaks down into the silicon substrate: $\nabla \cdot (k_{\text{eff}} \nabla T) - g_{\text{sink}}(T - T_0) = -Q(x,y)$. |
| **Gershgorin Circle Theorem & $\kappa(\mathbf{H})$** | A matrix theorem proving that because heat decays exponentially with distance ($L_{\text{th}} = 41.5\ \mu\text{m}$), the thermal matrix $\mathbf{H}$ stays strictly diagonally dominant with condition number $\kappa(\mathbf{H}) \le 1.43$—meaning $\mathbf{H}^{-1}$ never blows up noise! |
| **ITD (Inverse Thermal Decoupling)** | Pre-multiplying target phases by $\mathbf{H}^{-1}$ ($\mathbf{P}_{\text{drive}} = \mathbf{H}^{-1}\boldsymbol{\theta}_{\text{target}}$) so that when heat bleeds on chip ($\mathbf{H} \cdot \mathbf{P}_{\text{drive}}$), the bleed cancels itself out! |
| **TCAT (Thermal Crosstalk-Aware Training)** | Training the neural network in PyTorch *through* the thermal matrix $\mathbf{H}$ so backpropagation ($\mathbf{H}^T$) finds weights that naturally resist heat bleed and random jitter. |

---

## 3. Python Libraries & Tools Cheat Sheet

- **`lumapi` (Ansys Lumerical Python API)**: Lets Python remotely open Lumerical MODE and INTERCONNECT, run electromagnetic sweeps, and extract raw field matrices.
- **`numpy`**: Fast multi-dimensional arrays, complex numbers, and `np.linalg.svd` for matrix decomposition.
- **`scipy` (`scipy.sparse`, `scipy.sparse.linalg.spsolve`, `scipy.special.k0`)**: Builds the 38,801-node 2D heat PDE matrix and solves $\mathbf{A}\vec{T}=\vec{b}$ in milliseconds; `k0` computes the modified Bessel function for the analytical thermal Green's function.
- **`torch` & `torchvision` (PyTorch)**: Builds our differentiable complex-valued optical neural network so `loss.backward()` automatically optimizes MZI angles $(\theta, \phi)$. Also downloads MNIST.
- **`scikit-learn` (`PCA`)**: Compresses $28\times 28 = 784$-pixel MNIST images down to $4$ or $16$ optical waveguide channels.
- **`matplotlib`**: Generates the 300-DPI publication figures in `figures/`.

---

## 4. The Chronological ECE ↔ CSE Build Story (Step-by-Step)

### Step 1 (ECE — Taniya): Designing the Silicon Waveguide & 3 dB Coupler
*Files*: [lumerical/single_waveguide_500x220.lms](file:///c:/CSE/quantum/lumerical/single_waveguide_500x220.lms), [lumerical/directional_coupler_50_50.lms](file:///c:/CSE/quantum/lumerical/directional_coupler_50_50.lms), [src/step1_hardware_sweeps.py](file:///c:/CSE/quantum/src/step1_hardware_sweeps.py)

1. **Open Ansys Lumerical MODE** and draw a $500\text{ nm} \times 220\text{ nm}$ silicon strip core surrounded by $\text{SiO}_2$ cladding.
2. **Run FDE Solver** at $\lambda = 1550\text{ nm}$: extracts fundamental TE mode $n_{\text{eff}} = 2.3505$ and group index $n_g = 4.2107$.
3. **Sweep Wavelength ($1500\text{–}1600\text{ nm}$)** and **Coupler Gap ($160\text{–}240\text{ nm}$)**: At a $200\text{ nm}$ gap, the even and odd supermodes have $\Delta n = n_{\text{even}} - n_{\text{odd}} = 0.01116$, giving an exact $50:50$ split length of:
   $$L_{3\text{dB}} = \frac{\lambda}{4\Delta n} = 34.73\ \mu\text{m}$$
4. **Handoff to CSE**: Exports all calibrated constants into [data/hardware_database.json](file:///c:/CSE/quantum/data/hardware_database.json), [data/coupler_gap_sweep.csv](file:///c:/CSE/quantum/data/coupler_gap_sweep.csv), and raw 51×51 field tensors (`*.npz`).

---

### Step 2 (CSE — Akshay): Compiling AI Weights into Heater Voltages
*File*: [src/step2_clements_compiler.py](file:///c:/CSE/quantum/src/step2_clements_compiler.py)

1. **Read `hardware_database.json`** to get $\Delta T_\pi = 41.7\text{ K}$, heater resistance $R = 100\ \Omega$, and tuning efficiency $20\text{ mW}/\pi$.
2. **Take any $4\times 4$ AI weight matrix $W$** and run SVD: $W = U \Sigma V^\dagger$.
3. **Run Clements Decomposition** on $U$ and $V^\dagger$ to get 6 MZIs per mesh with exact angles $(\theta, \phi)$.
4. **Convert radians to real electrical controls**:
   - Temperature rise: $\Delta T = (\theta / \pi) \cdot \Delta T_\pi$
   - Heater power: $P = (\theta / \pi) \cdot 20\text{ mW}$
   - Drive voltage: $V = \sqrt{P \cdot R}$
5. **Handoff to ECE**: Saves the complete chip voltage plan to [data/compiled_optical_layer.json](file:///c:/CSE/quantum/data/compiled_optical_layer.json).

---

### Step 3 (CSE — Akshay): Building the Differentiable Optical Neural Network
*File*: [src/step3_photonic_neural_network.py](file:///c:/CSE/quantum/src/step3_photonic_neural_network.py)

1. Wrap the $2\times 2$ physical MZI matrix in a PyTorch `nn.Module` (`PhotonicMZI`) with trainable `theta` and `phi`.
2. **Hardware-Aware Training (HAT)**: During training, inject realistic thermal phase noise ($\sigma = 0.035\text{ rad}$), fabrication coupler imbalance ($\pm 2\%$), and nearest-neighbor crosstalk so the optimizer learns noise-tolerant optical states.
3. Saves training curves to [data/training_results.json](file:///c:/CSE/quantum/data/training_results.json) (plotted by [src/step4_generate_visualizations.py](file:///c:/CSE/quantum/src/step4_generate_visualizations.py)).

---

### Step 4 (ECE — Taniya): Full Circuit Synthesis & Touchstone S-Parameters
*Files*: [src/step5_interconnect_circuit.py](file:///c:/CSE/quantum/src/step5_interconnect_circuit.py), [lumerical/build_interconnect_mesh.lsf](file:///c:/CSE/quantum/lumerical/build_interconnect_mesh.lsf), [src/export_touchstone.py](file:///c:/CSE/quantum/src/export_touchstone.py)

1. **Reads `compiled_optical_layer.json`** and auto-generates the Lumerical INTERCONNECT script (`build_interconnect_mesh.lsf`) to wire all 6 MZIs in `clements_mesh_4x4.icp`.
2. **Broadband Sweep ($1500\text{–}1600\text{ nm}$, 300 points)**: Simulates waveguide dispersion $n_{\text{eff}}(\lambda)$ and directional coupler wavelength drift.
3. **Result**: Achieves **$100\%$ fidelity at $1550\text{ nm}$** and **$99.93\%$ mean fidelity across the C-band ($1530\text{–}1570\text{ nm}$)**, exported to [data/clements_mesh_4x4.s4p](file:///c:/CSE/quantum/data/clements_mesh_4x4.s4p).

---

### Step 5 (CSE — Akshay): Pure Optical MNIST Benchmark
*File*: [src/step6_mnist_photonic_benchmark.py](file:///c:/CSE/quantum/src/step6_mnist_photonic_benchmark.py)

1. Loads MNIST digits (`0, 1, 2, 3`), reduces $784$ pixels to $4$ optical waveguide amplitudes via PCA, and normalizes optical power.
2. Trains the all-optical $U \to \Sigma \to V^\dagger \to |E_{\text{out}}|^2$ classifier.
3. **Result**: **$73.95\%$** HAT accuracy (cutting hardware variance from $\pm 1.18\%$ down to $\pm 0.74\%$), **$7.0\text{ ps}$** latency, and **$<0.85\text{ fJ/MAC}$**.

---

### Step 6 (ECE + CSE Joint Breakthrough): 2D Heat PDE, $N=16$ Scaling & ITD/TCAT
*File*: [src/step7_thermal_crosstalk_mitigation.py](file:///c:/CSE/quantum/src/step7_thermal_crosstalk_mitigation.py)

1. **ECE (2D PDE Solver)**: Discretizes the $600\ \mu\text{m} \times 400\ \mu\text{m}$ SOI die at $2.5\ \mu\text{m}$ resolution ($38,801$ nodes) and solves $\mathbf{A}\vec{T}=\vec{b}$ using `scipy.sparse.linalg.spsolve`.
   - **Experimental Validation**: Matches published silicon measurements (*Milanizadeh et al., IEEE JSTQE 2019*) with **$R^2 = 0.9905$**.
2. **CSE (Scaling & Gershgorin Proof)**: Scales the Clements mesh to $N=4$ (6 MZIs), $N=8$ (28 MZIs), and **$N=16$ (120 MZIs)** on a $1500\ \mu\text{m} \times 700\ \mu\text{m}$ die.
   - Proves $\kappa(\mathbf{H}) = 1.19 \to 1.36 \to 1.43$ ($O(1)$ stability).
3. **The Big Benchmark (10-Class MNIST, 120 MZIs)**:
   - **Ideal Software**: $71.0\%$
   - **Unaware Deployed (Thermal Bleed)**: **$17.3\%$** (catastrophic collapse!)
   - **ITD ($\mathbf{P}=\mathbf{H}^{-1}\boldsymbol{\theta}$)**: **$70.1\%$** ($+52.8\%$ recovery without retraining!)
   - **TCAT (Backprop through $\mathbf{H}^T$)**: **$62.2\%$** (robust under continuous thermal coupling; **$75.2\%$** on $4\times 4$ 4-class).

---

### Step 7 (Interactive Web Workbench): From Lab Scripts to Browser Simulator
*Files*: [src/build_web_bundle.py](file:///c:/CSE/quantum/src/build_web_bundle.py), [docs/index.html](file:///c:/CSE/quantum/docs/index.html)

To make the project immediately testable without installing Lumerical or PyTorch, `build_web_bundle.py` exports compact JSON bundles into `docs/assets/data/`, and our pure-JS physics engines (`clements.js`, `thermal.js`, `optics_inference.js`) run live SVD compilation, 2D thermal heatmaps, and optical MNIST inference right in the browser.

---

## 5. How a Beginner Can Rebuild & Run Everything Today

```bash
# 1. Clone and install Python dependencies
git clone https://github.com/akshaykumarhudedmani/photonic-neural-network.git
cd photonic-neural-network
pip install -r requirements.txt

# 2. Compile a 4x4 AI matrix to physical heater voltages
python src/step2_clements_compiler.py

# 3. Export Touchstone .s4p S-parameters
python src/export_touchstone.py

# 4. Run the 4-class optical MNIST benchmark
python src/step6_mnist_photonic_benchmark.py

# 5. Run the 2D PDE thermal solver + N=16 (120 MZI) ITD/TCAT benchmark
python src/step7_thermal_crosstalk_mitigation.py

# 6. Launch the interactive web workbench locally
python -m http.server -d docs 8000
```
*(Note: `src/step1_hardware_sweeps.py` and live `lumapi` calls in `src/step5_interconnect_circuit.py` require an Ansys Lumerical license; all other steps run 100% license-free using the exported hardware datasets in `data/`.)*
