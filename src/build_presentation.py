"""
Build Beginner-to-Advanced Master Presentation (.pptx)
======================================================
Generates Photonic_Neural_Network_Master_Deck.pptx (18 slides, 16:9 widescreen)
covering the problem, plain-English glossary, chronological ECE <-> CSE build
workflow, Python library cheat sheet, and real embedded publication figures.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

try:
    from src.paths import FIGURES_DIR, ROOT_DIR
except ImportError:
    from paths import FIGURES_DIR, ROOT_DIR

# Design System Colors (matching docs/styles/main.css)
BG_CANVAS = RGBColor(0x09, 0x0D, 0x16)
BG_CARD = RGBColor(0x0F, 0x17, 0x2A)
BORDER_SUBTLE = RGBColor(0x33, 0x41, 0x55)
TEXT_PRIMARY = RGBColor(0xF1, 0xF5, 0xF9)
TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)
CYAN = RGBColor(0x38, 0xBD, 0xF8)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
EMERALD = RGBColor(0x10, 0xB9, 0x81)
CORAL = RGBColor(0xEF, 0x44, 0x44)


def new_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_blank_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_CANVAS
    return slide


def add_header(slide, eyebrow, title, eyebrow_color=CYAN):
    tb_eye = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(11.9), Inches(0.35))
    p_eye = tb_eye.text_frame.paragraphs[0]
    p_eye.text = eyebrow.upper()
    p_eye.font.name = "Consolas"
    p_eye.font.size = Pt(11)
    p_eye.font.bold = True
    p_eye.font.color.rgb = eyebrow_color

    tb_t = slide.shapes.add_textbox(Inches(0.7), Inches(0.72), Inches(11.9), Inches(0.65))
    p_t = tb_t.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.name = "Calibri"
    p_t.font.size = Pt(28)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT_PRIMARY


def add_footer(slide, page_num, total=18):
    tb = slide.shapes.add_textbox(Inches(0.7), Inches(7.05), Inches(11.9), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"SOI-220nm Photonic Neural Processor Co-Design  |  Akshay Kumar Hudedmani (CSE) & Taniya Sana (ECE)  |  Slide {page_num}/{total}"
    p.font.name = "Consolas"
    p.font.size = Pt(9.5)
    p.font.color.rgb = TEXT_MUTED


def add_card(slide, left, top, width, height, title, bullets, accent=CYAN):
    shape = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = BG_CARD
    shape.line.color.rgb = BORDER_SUBTLE
    shape.line.width = Pt(1)

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Calibri"
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(13.5)
        p.font.color.rgb = TEXT_PRIMARY
        p.space_after = Pt(6)


def add_figure_slide(prs, page_num, eyebrow, title, fig_name, takeaways, accent=CYAN):
    slide = add_blank_slide(prs)
    add_header(slide, eyebrow, title, accent)
    fig_path = FIGURES_DIR / fig_name
    if fig_path.exists():
        slide.shapes.add_picture(str(fig_path), Inches(0.7), Inches(1.5), width=Inches(7.7))
    add_card(slide, 8.65, 1.5, 4.0, 5.2, "Key Takeaways", takeaways, accent=accent)
    add_footer(slide, page_num)


def build_deck():
    prs = new_deck()

    # Slide 1: Title
    s1 = add_blank_slide(prs)
    add_header(s1, "Interdisciplinary CSE + ECE Hardware-Software Co-Design", "Thermal Crosstalk-Aware Silicon Photonic Neural Processors", CYAN)
    add_card(
        s1, 0.7, 1.75, 5.8, 2.3,
        "Akshay Kumar Hudedmani (CSE)",
        [
            "Clements SVD Photonic Compiler (step2)",
            "Differentiable PyTorch MZI Engine & HAT (step3, step6)",
            "Inverse Thermal Decoupling (ITD) & TCAT (step7)",
        ],
        accent=CYAN,
    )
    add_card(
        s1, 6.8, 1.75, 5.8, 2.3,
        "Taniya Sana (ECE)",
        [
            "SOI 500×220 nm Waveguide FDE Solving (step1)",
            "3 dB Directional Coupler Supermodes (L_3dB = 34.73 µm)",
            "INTERCONNECT Circuit Synthesis & 2D Heat PDE (step5, step7)",
        ],
        accent=AMBER,
    )
    add_card(
        s1, 0.7, 4.35, 11.9, 2.2,
        "Headline Results at a Glance",
        [
            "2D PDE Heat Solver validated against Milanizadeh et al. (IEEE JSTQE 2019) with R² = 0.9905",
            "10-Class MNIST on 16×16 Mesh (120 MZIs): Unaware thermal bleed crashes to 17.3% → ITD restores to 70.1%",
            "7.0 ps optical time-of-flight latency, <0.85 fJ/MAC energy, >99.8% C-band fidelity (1530–1570 nm)",
        ],
        accent=EMERALD,
    )
    add_footer(s1, 1)

    # Slide 2: The Problem (Electronic Bottleneck)
    s2 = add_blank_slide(prs)
    add_header(s2, "01 · Motivation", "The Problem: Why Electronic AI Chips Hit a Wall", CORAL)
    add_card(
        s2, 0.7, 1.6, 5.8, 4.9,
        "Electronic GPUs & CPUs",
        [
            "AI spends >80% of energy moving weights between memory and ALUs (von Neumann bottleneck).",
            "Copper interconnects suffer RC charging delays and resistive Joule heating.",
            "Clock speeds plateaued around ~3–5 GHz due to thermal dissipation limits.",
            "Every matrix multiply y = W · x requires millions of sequential transistor switches.",
        ],
        accent=CORAL,
    )
    add_card(
        s2, 6.8, 1.6, 5.8, 4.9,
        "Coherent Silicon Photonics (Computing with Light)",
        [
            "Send 1550 nm infrared laser light through microscopic silicon pipes (waveguides).",
            "Wave interference inside Mach-Zehnder Interferometers (MZIs) computes W · x physically.",
            "Time-of-flight latency: 7.0 ps (picoseconds) — 1,000× faster than electronic clock cycles.",
            "Passive propagation energy: <0.85 fJ/MAC once phase shifters are tuned.",
        ],
        accent=CYAN,
    )
    add_footer(s2, 2)

    # Slide 3: The Hidden Villain (Thermal Crosstalk)
    s3 = add_blank_slide(prs)
    add_header(s3, "02 · The Physical Challenge", "The Hidden Villain: Lateral Thermal Crosstalk", AMBER)
    add_card(
        s3, 0.7, 1.6, 11.9, 2.3,
        "How Photonic Weights Work (Thermo-Optic Effect)",
        [
            "To set an AI weight, a tiny Titanium micro-heater warms the silicon waveguide (dn/dT ≈ 1.86×10⁻⁴ K⁻¹).",
            "Warming silicon by ΔT_π = 41.7 K shifts light's phase by π radians (180°), switching the MZI output.",
        ],
        accent=AMBER,
    )
    add_card(
        s3, 0.7, 4.15, 11.9, 2.5,
        "Why Large Chips Crash Without Compensation",
        [
            "Heat spreads sideways through the silicon chip (characteristic diffusion length L_th = 41.5 µm).",
            "At 50 µm spacing, 20.4%–23.4% of heater #1's heat leaks into neighbor #2, scrambling its phase!",
            "Result: On a 16×16 mesh (120 MZIs), 10-class MNIST accuracy collapses from 71.0% to 17.3% (near random guessing).",
        ],
        accent=CORAL,
    )
    add_footer(s3, 3)

    # Slide 4: End-to-End Co-Design Blueprint
    s4 = add_blank_slide(prs)
    add_header(s4, "03 · Architecture", "Our Solution: 4-Layer ECE ↔ CSE Co-Design Stack", CYAN)
    add_card(s4, 0.7, 1.6, 2.8, 4.9, "Layer 1 (ECE)\nDevice Physics", ["Lumerical MODE FDE", "500×220 nm SOI core", "3 dB coupler L=34.73 µm", "Outputs hardware_db.json"], AMBER)
    add_card(s4, 3.7, 1.6, 2.8, 4.9, "Layer 2 (CSE↔ECE)\nClements Compiler", ["SVD: W = U Σ V†", "Clements MZI angles", "Heater V & ΔT mapping", "INTERCONNECT .s4p"], CYAN)
    add_card(s4, 6.7, 1.6, 2.8, 4.9, "Layer 3 (ECE)\n2D Heat PDE", ["38,801-node Sparse LU", "R²=0.9905 vs silicon", "Helmholtz K0 kernel", "Condition κ(H) ≤ 1.43"], AMBER)
    add_card(s4, 9.7, 1.6, 2.9, 4.9, "Layer 4 (CSE)\nITD & TCAT ML", ["ITD: P = H⁻¹ θ", "TCAT: backprop via Hᵀ", "16×16 MNIST 120 MZIs", "70.1% ITD recovery"], EMERALD)
    add_footer(s4, 4)

    # Slide 5: Plain-English Glossary
    s5 = add_blank_slide(prs)
    add_header(s5, "04 · Beginner's Glossary", "Plain-English Guide to Every Technical Term", CYAN)
    add_card(
        s5, 0.7, 1.6, 5.8, 5.0,
        "ECE & Physics Terms",
        [
            "SOI (220 nm): Silicon pipe on glass that traps laser light inside.",
            "FDE: Simulates the exact shape & speed of light in the pipe.",
            "n_eff / n_g: Phase speed (2.3505) & pulse speed (4.2107) in silicon.",
            "Directional Coupler: Two close pipes that split light 50:50.",
            "MZI: Two 50:50 couplers + heaters = programmable optical switch.",
            "S-Parameters (.s4p): Port-to-port light transmission across λ.",
        ],
        accent=AMBER,
    )
    add_card(
        s5, 6.8, 1.6, 5.8, 5.0,
        "CSE & Math Terms",
        [
            "SVD (W = U Σ V†): Splits any matrix into two rotations + scaling.",
            "Clements Mesh: Rectangular grid of MZIs implementing U or V†.",
            "PCA: Compresses 784 MNIST pixels down to 4 or 16 light channels.",
            "2D Heat PDE: Equation predicting where micro-heater heat spreads.",
            "Gershgorin Bound: Proof that H⁻¹ stays stable (κ ≤ 1.43) at scale.",
            "ITD / TCAT: Pre-inverting heat (H⁻¹) or training through it (Hᵀ).",
        ],
        accent=CYAN,
    )
    add_footer(s5, 5)

    # Slide 6: Step 1 (ECE) Waveguide FDE + Fig 01
    add_figure_slide(
        prs, 6,
        "Step 1 (ECE · Taniya) · Ansys Lumerical MODE",
        "Designing the 500×220 nm SOI Waveguide & Solving FDE",
        "01_waveguide_fde_mode_profile.png",
        [
            "Opened single_waveguide_500x220.lms in Lumerical MODE.",
            "Solved Maxwell's FDE eigenmodes at λ = 1550 nm.",
            "Obtained n_eff = 2.3505 and group index n_g = 4.2107.",
            "Swept 1500–1600 nm via step1_hardware_sweeps.py.",
            "Exported hardware_database.json for CSE.",
        ],
        accent=AMBER,
    )

    # Slide 7: Step 1 (ECE) Coupler Supermodes + Fig 02
    add_figure_slide(
        prs, 7,
        "Step 1 (ECE · Taniya) · Supermode Analysis",
        "Splitting Light 50:50 with a Directional Coupler",
        "02_directional_coupler_supermodes.png",
        [
            "Modeled two parallel cores separated by 200 nm gap.",
            "Even supermode n_even = 2.37120 (in-phase).",
            "Odd supermode n_odd = 2.36004 (out-of-phase null).",
            "Exact 50:50 split length: L_3dB = λ / (4Δn) = 34.73 µm.",
            "Saved gap sweep table to coupler_gap_sweep.csv.",
        ],
        accent=AMBER,
    )

    # Slide 8: Step 2 (CSE) Clements SVD Compiler
    s8 = add_blank_slide(prs)
    add_header(s8, "Step 2 (CSE · Akshay) · src/step2_clements_compiler.py", "Compiling AI Weight Matrices into Heater Voltages", CYAN)
    add_card(
        s8, 0.7, 1.6, 5.8, 5.0,
        "How the Compiler Works",
        [
            "Loads hardware_database.json from ECE.",
            "Runs np.linalg.svd(W) → U, Σ, V†.",
            "Applies Clements elimination to compute (θ, φ) for each MZI.",
            "Maps phase shifts to ΔT = (θ/π)·41.7°C and V = √(P·R).",
            "Saves compiled_optical_layer.json for INTERCONNECT.",
        ],
        accent=CYAN,
    )
    add_card(
        s8, 6.8, 1.6, 5.8, 5.0,
        "Example Compiled 4×4 Layer Output",
        [
            "Singular values Σ: [1.5386, 1.1677, 0.8664, 0.2588].",
            "Mesh U: 6 MZIs across 3 layers; Mesh V†: 6 MZIs.",
            "MZI #1 (Ch 2–3): θ = 2.053 rad → 1.14 V (+27.2°C).",
            "MZI #2 (Ch 1–2): θ = 1.653 rad → 1.03 V (+21.9°C).",
            "Zero manual tuning needed — 100% automated pipeline.",
        ],
        accent=EMERALD,
    )
    add_footer(s8, 8)

    # Slide 9: Step 3 (CSE) Differentiable PyTorch Engine
    s9 = add_blank_slide(prs)
    add_header(s9, "Step 3 (CSE · Akshay) · src/step3_photonic_neural_network.py", "Teaching PyTorch to Speak Photonics (HAT)", CYAN)
    add_card(
        s9, 0.7, 1.6, 11.9, 2.35,
        "Differentiable Complex-Valued PhotonicMZI Module",
        [
            "Implements the exact 2×2 physical MZI transfer matrix in PyTorch using torch.complex64 tensors.",
            "Each MZI owns trainable nn.Parameter angles (θ, φ); loss.backward() updates optical phases directly!",
        ],
        accent=CYAN,
    )
    add_card(
        s9, 0.7, 4.2, 11.9, 2.45,
        "Hardware-Aware Training (HAT)",
        [
            "During training, injects real Lumerical noise: σ_φ = 0.035 rad thermal jitter + ±2% coupler split error.",
            "Forces gradient descent to find flat, noise-tolerant optical phase states before chip fabrication.",
        ],
        accent=EMERALD,
    )
    add_footer(s9, 9)

    # Slide 10: Step 4 (ECE) INTERCONNECT Schematic + Fig 03
    add_figure_slide(
        prs, 10,
        "Step 4 (ECE · Taniya) · Ansys Lumerical INTERCONNECT",
        "Synthesizing the 4×4 Clements Optical Circuit",
        "03_interconnect_circuit_schematic.png",
        [
            "step5_interconnect_circuit.py reads compiled_optical_layer.json.",
            "Auto-generates build_interconnect_mesh.lsf for Lumerical.",
            "Wires 6 MZIs, TiN micro-heaters, and output VOA attenuators.",
            "Creates native clements_mesh_4x4.icp circuit project.",
        ],
        accent=AMBER,
    )

    # Slide 11: Step 4 (ECE) Broadband S-Parameters + Fig 04
    add_figure_slide(
        prs, 11,
        "Step 4 (ECE · Taniya) · Touchstone .s4p Verification",
        "Broadband C-Band Matrix Fidelity (>99.8%)",
        "04_interconnect_transmission_spectra.png",
        [
            "Simulated 300 wavelengths from 1500 nm to 1600 nm.",
            "Includes waveguide dispersion & coupler λ-dependence.",
            "100.00% fidelity at 1550 nm; 99.93% mean across C-band.",
            "Exported industry-standard clements_mesh_4x4.s4p.",
        ],
        accent=AMBER,
    )

    # Slide 12: Step 5 (CSE) Pure Optical MNIST + Fig 05
    add_figure_slide(
        prs, 12,
        "Step 5 (CSE · Akshay) · src/step6_mnist_photonic_benchmark.py",
        "Pure Optical MNIST Digit Classification Benchmark",
        "05_mnist_photonic_neural_network_benchmarks.png",
        [
            "4,000 train / 1,000 test MNIST digits (classes 0, 1, 2, 3).",
            "PCA compresses 784 pixels → 4 optical carrier amplitudes.",
            "Photodetectors measure |E_out|² for classification.",
            "HAT reaches 73.95% and cuts variance ±1.18% → ±0.74%.",
            "Latency: 7.0 ps  |  Energy: <0.85 fJ/MAC.",
        ],
        accent=CYAN,
    )

    # Slide 13: Step 6 (ECE) 2D PDE Solver & Milanizadeh Validation
    s13 = add_blank_slide(prs)
    add_header(s13, "Step 6 (ECE · Taniya) · src/step7_thermal_crosstalk_mitigation.py", "2D Finite-Element Heat PDE & Silicon Validation", AMBER)
    add_card(
        s13, 0.7, 1.6, 5.8, 5.0,
        "Solving the Continuous 2D Heat Equation",
        [
            "PDE: ∇·(k_eff ∇T) - g_sink(T - T₀) = -Q(x, y).",
            "Discretized 600×400 µm SOI die at 2.5 µm grid (38,801 nodes).",
            "Solved sparse linear system A·T = b via scipy.sparse.linalg.spsolve.",
            "Calibrated thermal diffusion length L_th = 41.5 µm.",
        ],
        accent=AMBER,
    )
    add_card(
        s13, 6.8, 1.6, 5.8, 5.0,
        "Experimental Validation (Milanizadeh et al., IEEE JSTQE 2019)",
        [
            "25 µm pitch: Exp 48.5% vs. PDE 47.50%.",
            "50 µm pitch: Exp 20.4% vs. PDE 23.38%.",
            "75 µm pitch: Exp 10.2% vs. PDE 11.72%.",
            "100 µm pitch: Exp 4.8% vs. PDE 5.96%.",
            "Global Pearson Correlation: R² = 0.9905 (99.05% fit!).",
        ],
        accent=EMERALD,
    )
    add_footer(s13, 13)

    # Slide 14: Step 6 (CSE) Scaling to 120 MZIs & Gershgorin Proof
    s14 = add_blank_slide(prs)
    add_header(s14, "Step 6 (CSE · Akshay) · Mathematical Stability at Scale", "Scaling to N=16 (120 MZIs) & Gershgorin Proof", CYAN)
    add_card(
        s14, 0.7, 1.6, 5.8, 5.0,
        "Die Footprint & Matrix Condition Number",
        [
            "N = 4 (6 MZIs, 300×100 µm): κ(H) = 1.19, error = 2.23e-7.",
            "N = 8 (28 MZIs, 700×300 µm): κ(H) = 1.36, error = 2.54e-7.",
            "N = 16 (120 MZIs, 1500×700 µm): κ(H) = 1.43, error = 7.46e-7.",
            "Condition number stays O(1) even as MZI count grows 20×!",
        ],
        accent=CYAN,
    )
    add_card(
        s14, 6.8, 1.6, 5.8, 5.0,
        "Why Gershgorin's Theorem Guarantees Stability",
        [
            "2D Helmholtz kernel K₀(r/L_th) decays exponentially with distance.",
            "Off-diagonal row sums stay strictly < 0.45 < H_ii = 1.0.",
            "Matrix H is strictly diagonally dominant for any mesh size N.",
            "Therefore, inverting H⁻¹ never amplifies thermal noise!",
        ],
        accent=EMERALD,
    )
    add_footer(s14, 14)

    # Slide 15: Step 6 (Joint) ITD & TCAT Results + Fig 06
    add_figure_slide(
        prs, 15,
        "Step 6 (ECE + CSE) · Mitigation Breakthrough",
        "Restoring 10-Class MNIST Accuracy: ITD & TCAT",
        "06_thermal_crosstalk_mitigation.png",
        [
            "16×16 Ideal Baseline: 71.0% accuracy.",
            "Unaware Thermal Bleed: crashes to 17.3%!",
            "ITD (P = H⁻¹θ): restores to 70.1% (+52.8% gain).",
            "TCAT (backprop via Hᵀ): 62.2% on 16×16, 75.2% on 4×4.",
        ],
        accent=EMERALD,
    )

    # Slide 16: Python Libraries Cheat Sheet
    s16 = add_blank_slide(prs)
    add_header(s16, "05 · Developer Toolkit", "Python Libraries Used (Explained Simply)", CYAN)
    add_card(s16, 0.7, 1.6, 3.8, 5.0, "Physics & Numerics", ["lumapi: Controls Ansys Lumerical from Python.", "numpy: Complex matrices & SVD.", "scipy.sparse: Solves 38,801-node 2D PDE fast.", "scipy.special.k0: Bessel heat kernel."], AMBER)
    add_card(s16, 4.75, 1.6, 3.8, 5.0, "AI & Machine Learning", ["torch (PyTorch): Differentiable complex MZI mesh.", "torchvision: Official MNIST digit dataset.", "scikit-learn (PCA): Compresses 784px → 4/16 channels."], CYAN)
    add_card(s16, 8.8, 1.6, 3.8, 5.0, "Visualization & Web", ["matplotlib & PIL: 300-DPI publication plots.", "python-pptx: Automated slide generation.", "ES6 Canvas/SVG (docs/): Zero-build live simulator."], EMERALD)
    add_footer(s16, 16)

    # Slide 17: Build-It-Yourself Roadmap
    s17 = add_blank_slide(prs)
    add_header(s17, "06 · Reproducibility", "How Any Beginner Can Rebuild This From Scratch", EMERALD)
    add_card(
        s17, 0.7, 1.6, 11.9, 5.0,
        "7-Step Execution Recipe (No Lumerical License Needed for Steps 2–7)",
        [
            "1. git clone https://github.com/akshaykumarhudedmani/photonic-neural-network.git && pip install -r requirements.txt",
            "2. (Optional ECE) python src/step1_hardware_sweeps.py — extracts waveguide & coupler specs from Lumerical.",
            "3. python src/step2_clements_compiler.py — compiles a 4×4 weight matrix into voltages & °C.",
            "4. python src/export_touchstone.py — generates broadband clements_mesh_4x4.s4p.",
            "5. python src/step6_mnist_photonic_benchmark.py — runs 4-class optical MNIST + HAT.",
            "6. python src/step7_thermal_crosstalk_mitigation.py — solves 2D PDE + benchmarks 120-MZI ITD/TCAT.",
            "7. python -m http.server -d docs 8000 — launches the interactive browser workbench!",
        ],
        accent=EMERALD,
    )
    add_footer(s17, 17)

    # Slide 18: Live Web Workbench & Pitch Summary
    s18 = add_blank_slide(prs)
    add_header(s18, "07 · Interactive Showcase", "Live Web Workbench & Internship Pitch Summary", CYAN)
    add_card(
        s18, 0.7, 1.6, 5.8, 5.0,
        "What's Live in docs/ (GitHub Pages)",
        [
            "Interactive 51×51 Lumerical FDE field & slice probe.",
            "Live in-browser 4×4 SVD + Clements mesh compiler.",
            "Interactive 120-MZI thermal die & κ(H) simulator.",
            "Live 28×28 optical MNIST digit drawpad & 4-mode inference.",
        ],
        accent=CYAN,
    )
    add_card(
        s18, 6.8, 1.6, 5.8, 5.0,
        "Why This Project Stands Out",
        [
            "True full-stack: Maxwell PDEs → Circuit S-params → Heat PDE → PyTorch.",
            "Mathematically grounded: Gershgorin proof + R² = 0.9905 silicon validation.",
            "Clean open-source repo + live zero-install interactive demo.",
            "Live URL: akshaykumarhudedmani.github.io/photonic-neural-network",
        ],
        accent=EMERALD,
    )
    add_footer(s18, 18)

    out_path = ROOT_DIR / "Photonic_Neural_Network_Master_Deck.pptx"
    prs.save(str(out_path))
    print(f"[OK] Presentation saved to: {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
