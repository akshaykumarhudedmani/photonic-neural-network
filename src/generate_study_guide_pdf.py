"""
Generate Complete A-to-Z Learning Blog & Study Guide PDF
=======================================================
Creates docs/Photonic_Neural_Network_A_to_Z_Guide.pdf using ReportLab,
explaining the entire CSE + ECE Silicon Photonic Neural Network project
from scratch (0 to 100) in plain English with embedded figures.
"""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

try:
    from src.paths import FIGURES_DIR, ROOT_DIR
except ImportError:
    from paths import FIGURES_DIR, ROOT_DIR

OUT_PDF = ROOT_DIR / "docs" / "Photonic_Neural_Network_A_to_Z_Guide.pdf"


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSub",
            fontName="Helvetica",
            fontSize=12.5,
            leading=18,
            textColor=colors.HexColor("#334155"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="PartHeader",
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=22,
            textColor=colors.HexColor("#0369a1"),
            spaceBefore=14,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SecHeader",
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=12,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            fontName="Helvetica",
            fontSize=10.2,
            leading=15.2,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            leftIndent=16,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CalloutText",
            fontName="Helvetica",
            fontSize=9.6,
            leading=14,
            textColor=colors.HexColor("#0f172a"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeMono",
            fontName="Courier",
            fontSize=8.6,
            leading=12,
            textColor=colors.HexColor("#0f172a"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            fontName="Helvetica-Oblique",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor("#475569"),
            alignment=1,
            spaceAfter=10,
        )
    )
    return styles


def callout(title, body, bg="#f0f9ff", border="#0284c7", styles=None):
    p = Paragraph(f"<b>{title}</b><br/>{body}", styles["CalloutText"])
    t = Table([[p]], colWidths=[6.7 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor(border)),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return t


def code_box(text, styles):
    p = Paragraph(text.replace("\n", "<br/>"), styles["CodeMono"])
    t = Table([[p]], colWidths=[6.7 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return t


def add_figure(story, filename, caption, styles, width=6.5 * inch):
    path = FIGURES_DIR / filename
    if not path.exists():
        return
    img = Image(str(path))
    aspect = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width
    img.drawHeight = width * aspect
    story.append(Spacer(1, 6))
    story.append(img)
    story.append(Paragraph(caption, styles["Caption"]))


def add_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(
        0.85 * inch,
        0.5 * inch,
        "Silicon Photonic Neural Processor · Complete 0-to-100 Engineering Guide",
    )
    canvas.drawRightString(
        LETTER[0] - 0.85 * inch, 0.5 * inch, f"Page {doc.page}"
    )
    canvas.restoreState()


def build_pdf():
    styles = build_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.75 * inch,
        title="Silicon Photonic Neural Processor: 0-to-100 Guide",
        author="Akshay Kumar Hudedmani & Taniya Sana",
    )

    story = []

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 0.7 * inch))
    story.append(
        Paragraph(
            "FROM LIGHT TO DEEP LEARNING:<br/>A Complete 0-to-100 Guide to Building a Thermal Crosstalk-Aware Silicon Photonic Neural Processor",
            styles["CoverTitle"],
        )
    )
    story.append(
        Paragraph(
            "An end-to-end, plain-English engineering blog & study guide covering every concept, library, physics simulation, compiler step, and AI benchmark — structured as a step-by-step ECE + CSE co-design relay race.",
            styles["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))

    meta_table = Table(
        [
            ["CSE Co-Author", "Akshay Kumar Hudedmani (Compiler, PyTorch, ITD, TCAT, Web Workbench)"],
            ["ECE Co-Author", "Taniya Sana (Ansys Lumerical FDE, Couplers, INTERCONNECT, 2D Heat PDE)"],
            ["Hardware Platform", "220 nm Silicon-on-Insulator (SOI) Nanophotonics @ 1550 nm C-Band"],
            ["Core Stack", "Ansys Lumerical (MODE & INTERCONNECT), Python, NumPy, SciPy, PyTorch"],
            ["Headline Results", "R² = 0.9905 vs. Milanizadeh 2019 | 17.3% -> 70.1% MNIST Recovery | 7.0 ps"],
        ],
        colWidths=[1.6 * inch, 5.1 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.2),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.35 * inch))

    story.append(
        callout(
            "How to Read This Guide",
            "You do NOT need a PhD in optics or machine learning to follow this guide. Every single technical term — from 'waveguide' and 'MZI' to 'SVD', 'Touchstone .s4p', 'PyTorch autograd', and '2D Poisson-Helmholtz PDE' — is explained in plain English first, followed by the exact code and numbers from our repository.",
            styles=styles,
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PART 1: THE PROBLEM & WHY IT MATTERS
    # =========================================================================
    story.append(Paragraph("Part 1: The Problem We Are Solving (And Why It Matters)", styles["PartHeader"]))

    story.append(Paragraph("1.1 Why Electronic AI Chips (GPUs & TPUs) Are Hitting a Wall", styles["SecHeader"]))
    story.append(
        Paragraph(
            "Every neural network — from a simple digit classifier to a large language model — spends 90%+ of its compute time doing one basic math operation: <b>Matrix-Vector Multiplication (MVM)</b>, i.e., multiplying a list of input numbers by a big grid of learned weights.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "On traditional electronic chips (CPUs, GPUs, TPUs), numbers travel as electrical voltage pulses through tiny copper wires. Moving electrons along copper wires creates resistance and capacitance (called <b>RC delay</b>), which generates heat and wastes huge amounts of energy. In fact, on modern AI accelerators, <b>more than 80% of total energy is spent just moving data</b> between memory and arithmetic units — not even doing the math!",
            styles["Body"],
        )
    )

    story.append(Paragraph("1.2 The Photonic Idea: Computing With Light Instead of Electricity", styles["SecHeader"]))
    story.append(
        Paragraph(
            "What if we replaced copper wires and transistors with microscopic silicon tunnels that carry <b>laser light</b>? In silicon photonics, light travels through silicon waveguides at ~70,000 km/s (speed of light divided by silicon's refractive index). When two beams of light cross inside an optical splitter, they <b>interfere</b> — their amplitudes add and subtract naturally according to Maxwell's equations, with almost zero energy loss and zero RC delay.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "This means an entire matrix multiplication happens <b>passively as light flies from the left side of the chip to the right side</b> — taking only <b>7.0 picoseconds</b> (7 trillionths of a second) and consuming <b>&lt; 0.85 femtojoules per MAC</b> (multiply-accumulate).",
            styles["Body"],
        )
    )

    story.append(Paragraph("1.3 The Hidden Villain: Lateral Thermal Crosstalk", styles["SecHeader"]))
    story.append(
        Paragraph(
            "If photonic chips are so fast and efficient, why isn't every AI data center using them today? Because of <b>reprogrammability and heat</b>. To program different AI weights onto a photonic chip, we place tiny titanium micro-heaters next to the silicon waveguides. Heating silicon slightly changes its refractive index (the <b>thermo-optic effect</b>), which steers the light.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Here is the catch: each micro-heater burns <b>15–25 mW</b> of power. When you pack dozens or hundreds of heaters onto a millimeter-sized silicon die, <b>heat leaks sideways</b> into neighboring waveguides — just like sitting too close to a campfire warms up the person next to you. That unintended heat bleed scrambles the neighbor's phase shift! In our experiments, a 16×16 optical neural network (120 heaters) that gets <b>71.0%</b> accuracy in ideal software <b>crashes to 17.3%</b> (barely better than random guessing at 10%) when deployed on a real chip without thermal compensation.",
            styles["Body"],
        )
    )
    story.append(
        callout(
            "Our Co-Design Solution in One Sentence",
            "We combined <b>ECE nanophotonic physics</b> (Ansys Lumerical FDE + INTERCONNECT + a 2D heat diffusion PDE solver validated at R² = 0.9905 against published silicon measurements) with <b>CSE differentiable compilers &amp; ML</b> (Clements SVD + Inverse Thermal Decoupling + Thermal Crosstalk-Aware Training) to recover 16×16 optical MNIST accuracy from <b>17.3% back to 70.1%</b>.",
            bg="#ecfdf5",
            border="#10b981",
            styles=styles,
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PART 2: BEGINNER'S DICTIONARY (ALL TERMS & LIBRARIES SIMPLIFIED)
    # =========================================================================
    story.append(Paragraph("Part 2: Plain-English Dictionary of Every Term &amp; Library", styles["PartHeader"]))
    story.append(
        Paragraph(
            "Before we walk through the build step-by-step, here is a zero-jargon cheat sheet of every ECE term, CSE term, math concept, and Python library used in the project.",
            styles["Body"],
        )
    )

    glossary_sections = [
        (
            "2.1 ECE &amp; Nanophotonics Terms",
            [
                ("Silicon-on-Insulator (SOI 220 nm)", "A standard microchip wafer where a ultra-thin 220 nm layer of pure silicon sits on top of glass (SiO2). Because silicon has a much higher refractive index (3.48) than glass (1.44), light stays trapped inside the silicon like water in a pipe."),
                ("Waveguide (500 × 220 nm)", "A microscopic silicon 'wire' (500 nanometers wide, 220 nanometers tall) that guides 1550 nm infrared laser light across the chip."),
                ("FDE (Finite-Difference Eigenmode)", "A physics solver (inside Ansys Lumerical MODE) that slices a waveguide cross-section into a fine grid and solves Maxwell's equations to find the exact shape of the light wave ('mode') that can travel through it."),
                ("Effective Index (n_eff) &amp; Group Index (n_g)", "n_eff (2.3505) tells you how much slower the phase of light ripples in the waveguide compared to vacuum. n_g (4.2107) tells you how fast an actual pulse of data/energy travels — this directly sets our 7.0 ps chip latency."),
                ("Directional Coupler &amp; Supermodes", "Two silicon waveguides placed just 200 nm apart. Their light fields overlap and form two combined waves: an Even (in-phase) and Odd (out-of-phase) supermode. Because they travel at slightly different speeds, light hops cleanly from one waveguide to the other. At length L_3dB = 34.73 µm, it splits light 50:50."),
                ("MZI (Mach-Zehnder Interferometer)", "The fundamental building block of optical AI! An MZI takes 2 light inputs, passes them through a 50:50 coupler, applies two controllable phase shifts (θ inside, φ outside) using micro-heaters, and combines them in a second 50:50 coupler. By tuning θ and φ, one MZI can perform any 2×2 unitary rotation."),
                ("Thermo-Optic Phase Shifter", "A tiny 100 µm titanium nitride resistor placed over a waveguide. Passing voltage V creates heat ΔT, changing silicon's refractive index (dn/dT = 1.86×10^-4 /K) and delaying the light wave by phase θ."),
                ("Touchstone (.s4p) &amp; S-Parameters", "An industry-standard text file format from RF/photonic engineering. For a 4-port chip, S_ij tells you how much light entering port j exits at port i (and at what phase) across 1500–1600 nm wavelengths."),
            ],
        ),
        (
            "2.2 CSE, Math &amp; Machine Learning Terms",
            [
                ("Clements Mesh", "A rectangular grid arrangement of N(N-1)/2 MZIs (invented by Clements et al., Optica 2016). For N=4 channels, you need 6 MZIs; for N=16, you need 120 MZIs. Any N×N unitary matrix can be programmed onto it."),
                ("SVD (Singular Value Decomposition)", "A classic linear algebra factorization: any AI weight matrix W = U · Σ · V†, where U and V† are unitary (energy-preserving) matrices implemented by Clements MZI meshes, and Σ is a diagonal scaling implemented by optical attenuators (VOAs)."),
                ("PCA (Principal Component Analysis)", "MNIST digit images have 784 pixels (28×28), which is too big for a 4-channel or 16-channel chip. PCA compresses each image down to its 4 or 16 most informative numbers so it fits onto 4 or 16 laser waveguides."),
                ("2D Poisson-Helmholtz PDE", "The partial differential equation governing steady-state heat spread on the chip: ∇·(k_eff ∇T) - g_sink(T - T0) = -Q(x,y). Solving it on 38,801 grid points gives the exact temperature map T(x,y)."),
                ("Thermal Coupling Matrix (H)", "An M×M table where entry H_ij tells you what fraction of heater j's heat leaks into MZI i. Diagonal H_ii = 1.0 (self-heating), and nearest-neighbor H_ij ≈ 0.234 (23.4% bleed at 50 µm pitch)."),
                ("Condition Number κ(H) &amp; Gershgorin Theorem", "κ(H) measures whether inverting matrix H will blow up noise. Using Gershgorin's Circle Theorem, because thermal bleed decays exponentially (L_th = 41.5 µm), κ(H) stays ≤ 1.43 even at 120 MZIs — proving inversion is rock-solid stable!"),
                ("ITD (Inverse Thermal Decoupling)", "Pre-distorting the heater drive commands using P_drive = H^-1 · θ_target. When heat leaks on the real chip (H · P_drive), the H and H^-1 cancel out, giving the exact target phases!"),
                ("TCAT (Thermal Crosstalk-Aware Training)", "Instead of fixing heat after training, PyTorch simulates the thermal bleed H · θ during training and backpropagates gradients through H^T, forcing the neural network to learn heat-immune weights."),
            ],
        ),
        (
            "2.3 Python Libraries &amp; Software Tools Used",
            [
                ("Ansys Lumerical MODE &amp; INTERCONNECT", "Commercial photonics CAD software. MODE solves waveguide physics (FDE); INTERCONNECT simulates full multi-port optical circuits."),
                ("lumapi", "Ansys Lumerical's Python bridge — lets a Python script open Lumerical, run sweeps, and pull out raw E/H fields automatically."),
                ("NumPy &amp; SciPy (scipy.sparse.linalg)", "NumPy handles fast matrix math and SVD. SciPy's sparse LU solver (spsolve) solves our 38,801-node 2D heat PDE in ~1 second, and scipy.special.k0 provides the Bessel thermal kernel."),
                ("PyTorch (torch &amp; torchvision)", "Deep learning framework. We built custom differentiable PhotonicMZI and ClementsMeshGeneric layers in PyTorch so autograd can train light phases with backpropagation. torchvision downloads/loads MNIST."),
                ("scikit-learn &amp; Matplotlib", "scikit-learn provides PCA for compressing MNIST digits; Matplotlib renders all 6 publication-grade dark-mode figures."),
            ],
        ),
    ]

    for sec_title, items in glossary_sections:
        story.append(Paragraph(sec_title, styles["SecHeader"]))
        for term, desc in items:
            story.append(Paragraph(f"• <b>{term}:</b> {desc}", styles["BulletItem"]))

    story.append(PageBreak())

    # =========================================================================
    # PART 3: THE A-TO-Z RELAY RACE (ECE <-> CSE FROM SCRATCH)
    # =========================================================================
    story.append(Paragraph("Part 3: The Full A-to-Z Relay Race (How ECE &amp; CSE Built It)", styles["PartHeader"]))
    story.append(
        Paragraph(
            "This project was built as a true <b>hardware-software co-design relay race</b>: ECE physics feeds into the CSE compiler, which feeds back into ECE circuit verification, which feeds into CSE AI training, and finally both teams solve thermal crosstalk together.",
            styles["Body"],
        )
    )

    # STAGE 1: ECE
    story.append(Paragraph("Stage 1 [ECE — Taniya]: Drawing Silicon &amp; Extracting Physics in Lumerical", styles["SecHeader"]))
    story.append(
        Paragraph(
            "<b>What happens first:</b> Before writing a single line of AI code, we need to know how real silicon behaves. Taniya opens <b>Ansys Lumerical MODE</b> and creates two CAD models in <i>lumerical/</i>:",
            styles["Body"],
        )
    )
    story.append(Paragraph("• <b>lumerical/single_waveguide_500x220.lms:</b> A 500 nm × 220 nm silicon strip on SiO2.", styles["BulletItem"]))
    story.append(Paragraph("• <b>lumerical/directional_coupler_50_50.lms:</b> Two parallel waveguides separated by a 200 nm air/oxide gap.", styles["BulletItem"]))
    story.append(
        Paragraph(
            "Next, she runs <b>src/step1_hardware_sweeps.py</b> using <i>lumapi</i>. The script sweeps laser wavelength from 1500 nm to 1600 nm and coupler gap from 160 nm to 240 nm, saving the raw 51×51 electromagnetic fields (<i>raw_fde_waveguide_fields.npz</i>, <i>raw_coupler_supermode_fields.npz</i>) and packaging the calibrated foundry constants into <b>data/hardware_database.json</b> (n_eff = 2.3505, n_g = 4.2107, L_3dB = 34.73 µm, ΔT_π = 41.7 K, 20 mW/π).",
            styles["Body"],
        )
    )
    add_figure(story, "01_waveguide_fde_mode_profile.png", "Figure 1: Lumerical CAD cross-section, fundamental TE mode |E|², and dispersion curve (n_eff = 2.3505, n_g = 4.2107).", styles)
    add_figure(story, "02_directional_coupler_supermodes.png", "Figure 2: Symmetric (even) and anti-symmetric (odd) supermodes solving L_3dB = 34.73 µm at 200 nm gap.", styles)
    story.append(PageBreak())

    # STAGE 2: CSE
    story.append(Paragraph("Stage 2 [CSE — Akshay]: Compiling AI Weights to Heater Voltages", styles["SecHeader"]))
    story.append(
        Paragraph(
            "<b>The Handoff (ECE → CSE):</b> Akshay takes <i>data/hardware_database.json</i> and writes <b>src/step2_clements_compiler.py</b>. Suppose we have a 4×4 neural network weight matrix W. You cannot directly put negative or arbitrary numbers onto a passive optical chip — light only obeys unitary (energy-conserving) rotations!",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "So the compiler performs two mathematical steps: (1) <b>SVD</b> splits W = U · Σ · V† into two unitary matrices (U, V†) and four singular values (Σ). (2) <b>Clements decomposition</b> factors each 4×4 unitary matrix into 6 MZIs (θ, φ angles) using Givens-style optical eliminations. Finally, using Taniya's ΔT_π = 41.7 K and R = 100 Ω heater constants, it computes the exact <b>voltage (V)</b> and <b>temperature rise (°C)</b> for every micro-heater and saves <b>data/compiled_optical_layer.json</b>.",
            styles["Body"],
        )
    )
    story.append(
        code_box(
            "# Core physics-to-voltage mapping in src/step2_clements_compiler.py\n"
            "heater_delta_T = (theta_rad / pi) * delta_T_pi_K\n"
            "power_watts    = (theta_rad / pi) * (20.0 * 1e-3)\n"
            "voltage_V      = sqrt(power_watts * R_heater_ohms)",
            styles,
        )
    )
    story.append(
        Paragraph(
            "Next, <b>src/step3_photonic_neural_network.py</b> builds a differentiable PyTorch twin (<i>PhotonicMZI</i>) and introduces <b>Hardware-Aware Training (HAT)</b>: injecting realistic thermal phase noise (σ = 0.035 rad) and coupler fabrication error (±2%) during PyTorch training so the weights learn to tolerate hardware imperfections, visualized in <b>src/step4_generate_visualizations.py</b>.",
            styles["Body"],
        )
    )

    # STAGE 3: ECE
    story.append(Paragraph("Stage 3 [ECE — Taniya]: Full Circuit Synthesis &amp; Touchstone .s4p", styles["SecHeader"]))
    story.append(
        Paragraph(
            "<b>The Handoff (CSE → ECE):</b> Taniya takes <i>data/compiled_optical_layer.json</i> and runs <b>src/step5_interconnect_circuit.py</b>. This generates <i>lumerical/build_interconnect_mesh.lsf</i> and builds the full 4-channel optical circuit in <b>Ansys INTERCONNECT</b> (<i>lumerical/clements_mesh_4x4.icp</i>) using waveguide dispersion and coupler wavelength dependence.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Sweeping 300 wavelength points across 1500–1600 nm proves the chip maintains <b>99.93% mean unitary fidelity across the telecom C-band</b> (minimum 99.80%). Running <b>src/export_touchstone.py</b> exports <i>data/clements_mesh_4x4.s4p</i> so any RF/photonic EDA tool (Keysight ADS, Cadence) can inspect the chip without a Lumerical license.",
            styles["Body"],
        )
    )
    add_figure(story, "03_interconnect_circuit_schematic.png", "Figure 3: Synthesized 4-channel Clements optical mesh with calibrated heater voltages and VOA attenuators.", styles)
    add_figure(story, "04_interconnect_transmission_spectra.png", "Figure 4: Broadband transmission spectra |S_ij(λ)|² and >99.8% C-band unitary matrix fidelity.", styles)
    story.append(PageBreak())

    # STAGE 4: CSE
    story.append(Paragraph("Stage 4 [CSE — Akshay]: Pure Optical MNIST Classification Benchmark", styles["SecHeader"]))
    story.append(
        Paragraph(
            "Now we test our calibrated optical architecture on a real machine learning dataset: <b>MNIST handwritten digits</b> (4-class: 0, 1, 2, 3) in <b>src/step6_mnist_photonic_benchmark.py</b>. Each 28×28 digit is compressed via PCA into 4 normalized optical carrier amplitudes E_in, passed through Mesh U → VOA Σ → Mesh V†, and read by quadratic photodetectors |E_out|².",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Results saved in <i>data/mnist_benchmark_results.json</i>: Ideal software achieves <b>76.3%</b>; uncalibrated noisy hardware drops to <b>73.39% ± 1.18%</b>; and Hardware-Aware Training (HAT) restores accuracy to <b>73.95%</b> while cutting variance down to <b>± 0.74%</b> — all at <b>7.0 ps</b> optical latency and <b>&lt; 0.85 fJ/MAC</b>.",
            styles["Body"],
        )
    )
    add_figure(story, "05_mnist_photonic_neural_network_benchmarks.png", "Figure 5: Pure optical MNIST benchmark showing PCA encoding, HAT convergence, variance reduction, and energy/latency.", styles)
    story.append(PageBreak())

    # STAGE 5: ECE + CSE TOGETHER (THERMAL CROSSTALK)
    story.append(Paragraph("Stage 5 [ECE + CSE Together]: Scaling to 120 MZIs &amp; Solving Thermal Crosstalk", styles["SecHeader"]))
    story.append(
        Paragraph(
            "When we scale up from a toy 4×4 mesh (6 MZIs) to a full 10-class <b>16×16 mesh (120 MZIs)</b> in <b>src/step7_thermal_crosstalk_mitigation.py</b>, we hit a dramatic physical wall: lateral heat bleed causes the 16×16 optical classifier to <b>collapse from 71.0% down to 17.3%</b>!",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>ECE Thermal PDE Modeling:</b> Taniya discretizes the 2D steady-state Poisson-Helmholtz heat equation on a 241×161 grid (<b>38,801 nodes</b>, 2.5 µm resolution) and solves it with SciPy's sparse LU solver. Comparing against real silicon measurements from <i>Milanizadeh et al. (IEEE JSTQE 2019)</i> across 25–150 µm pitch achieves <b>R² = 0.9905</b> (47.5% vs 48.5% at 25 µm; 23.4% vs 20.4% at 50 µm).",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>CSE Gershgorin Proof, ITD &amp; TCAT:</b> Akshay constructs the 120×120 thermal coupling matrix H using the calibrated modified Bessel Green's function K0(r / L_th) with L_th = 41.5 µm. Because heat decays exponentially, Gershgorin's Circle Theorem guarantees H is strictly diagonally dominant with condition number <b>κ(H) = 1.43</b> (O(1) stability). Applying <b>ITD (P = H^-1 · θ)</b> recovers 16×16 MNIST accuracy from <b>17.3% → 70.1% (+52.8%)</b>, and <b>TCAT</b> (backpropagating through H^T) recovers to <b>62.2%</b> at 16×16 and <b>75.2%</b> at 4×4!",
            styles["Body"],
        )
    )
    add_figure(story, "06_thermal_crosstalk_mitigation.png", "Figure 6: 2D PDE temperature field, Milanizadeh 2019 validation (R² = 0.9905), κ(H) ≤ 1.43 scaling, and N=16 ITD/TCAT recovery.", styles)

    # STAGE 6: WEB WORKBENCH
    story.append(Paragraph("Stage 6 [Full-Stack Showcase]: The Interactive Browser Workbench (docs/)", styles["SecHeader"]))
    story.append(
        Paragraph(
            "To make this research immediately testable by internship recruiters and engineers without installing Lumerical or PyTorch, <b>src/build_web_bundle.py</b> exports our real FDE tensors, Touchstone spectra, 2D PDE map, and trained MNIST PCA weights into <i>docs/assets/data/</i>. The static ES6 web app in <i>docs/</i> runs live Jacobi SVD, Clements compilation, K0 thermal die heatmaps, and optical MNIST digit inference directly in the browser.",
            styles["Body"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PART 4: BUILD-IT-YOURSELF & INTERVIEW PITCH CHEAT SHEET
    # =========================================================================
    story.append(Paragraph("Part 4: Reproduce From Scratch &amp; Internship Pitch Cheat Sheet", styles["PartHeader"]))

    story.append(Paragraph("4.1 Exact Commands to Run the Entire Pipeline", styles["SecHeader"]))
    story.append(
        code_box(
            "# 1. Install Python dependencies\n"
            "pip install -r requirements.txt\n\n"
            "# 2. Compile a 4x4 weight matrix to Clements MZI voltages\n"
            "python src/step2_clements_compiler.py\n\n"
            "# 3. Run broadband circuit simulation & export Touchstone .s4p\n"
            "python src/export_touchstone.py\n\n"
            "# 4. Run 2D PDE solver, Milanizadeh validation & N=4..16 MNIST ITD/TCAT benchmark\n"
            "python src/step7_thermal_crosstalk_mitigation.py\n\n"
            "# 5. Launch the interactive web workbench locally\n"
            "python -m http.server -d docs 8000",
            styles,
        )
    )

    story.append(Paragraph("4.2 How to Pitch This in an Internship Interview", styles["SecHeader"]))
    story.append(
        callout(
            "30-Second Elevator Pitch",
            "\"We co-designed a silicon photonic neural network compiler and simulator from first-principles Maxwell FDE modes in Lumerical up to 120-MZI PyTorch inference. When scaling to 16×16 meshes, lateral thermal crosstalk crashed MNIST accuracy from 71% to 17.3%. By validating a 38,801-node 2D heat diffusion PDE against published silicon data (R² = 0.9905) and proving O(1) condition stability (κ ≤ 1.43) via Gershgorin's Theorem, our Inverse Thermal Decoupling and TCAT training restored accuracy to 70.1% at 7 ps latency — and we built a live browser workbench so anyone can test it.\"",
            bg="#fffbeb",
            border="#d97706",
            styles=styles,
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>If asked about your CSE depth:</b> Walk through Clements O(N²) SVD decomposition, PyTorch autograd through complex 2×2 MZI matrices, and backpropagating through H^T in TCAT.", styles["BulletItem"]))
    story.append(Paragraph("• <b>If asked about your ECE/hardware depth:</b> Walk through 500×220 nm SOI waveguide confinement (n_eff = 2.3505), 3 dB coupler supermodes (L_3dB = 34.73 µm), C-band S-parameter fidelity (99.93%), and the 2D Poisson-Helmholtz PDE.", styles["BulletItem"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print(f"[OK] Generated A-to-Z PDF guide: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
