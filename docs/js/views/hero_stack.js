/**
 * Hero KPIs + Interactive 4-Layer Co-Design Stack Explorer
 */

const STACK_LAYERS = [
  {
    id: "fde",
    tag: "ECE · Physical Device",
    discipline: "ece",
    title: "01. Lumerical FDE Mode & Coupler",
    file: "src/step1_hardware_sweeps.py · lumerical/*.lms",
    summary:
      "Solves Maxwell's Finite-Difference Eigenmodes on 500×220 nm SOI strip waveguides (n_eff = 2.3505, n_g = 4.2107) and 200 nm-gap directional coupler supermodes (L_3dB = 34.73 µm).",
    target: "#nanophotonics",
    cta: "Inspect FDE Fields",
  },
  {
    id: "clements",
    tag: "CSE ↔ ECE · Compiler",
    discipline: "cse",
    title: "02. Clements SVD & INTERCONNECT",
    file: "src/step2_clements_compiler.py · src/step5_interconnect_circuit.py",
    summary:
      "Decomposes arbitrary weight matrices W = U Σ V† into rectangular MZI meshes, maps phases (θ, φ) to TiN heater voltages/temperatures, and verifies >99.8% C-band fidelity via Touchstone .s4p.",
    target: "#clements",
    cta: "Open Live Compiler",
  },
  {
    id: "thermal",
    tag: "ECE + CSE · Thermal Physics",
    discipline: "ece",
    title: "03. 2D Heat PDE & ITD Pre-Inversion",
    file: "src/step7_thermal_crosstalk_mitigation.py",
    summary:
      "Discretizes the steady-state Poisson-Helmholtz PDE on 38,801 nodes (R² = 0.9905 vs. Milanizadeh et al. 2019) and proves κ(H) ≤ 1.43 up to 120 MZIs via Gershgorin's Circle Theorem.",
    target: "#thermal",
    cta: "Simulate Thermal Die",
  },
  {
    id: "mnist",
    tag: "CSE · Differentiable ML",
    discipline: "cse",
    title: "04. PyTorch TCAT & Optical MNIST",
    file: "src/step6_mnist_photonic_benchmark.py · src/step7_thermal_crosstalk_mitigation.py",
    summary:
      "Backpropagates gradients directly through the thermal coupling operator H^T during training (TCAT), restoring 16×16 10-class MNIST accuracy from 17.3% collapse back to 70.1% (ITD) / 62.2% (TCAT).",
    target: "#mnist",
    cta: "Run Optical MNIST",
  },
];

export function initHeroStack(thermalData, sparamData) {
  if (thermalData?.pde_solver?.pearson_r2_score) {
    document.getElementById("kpi-r2").textContent =
      `R² = ${thermalData.pde_solver.pearson_r2_score.toFixed(4)}`;
  }
  if (thermalData?.robustness_benchmarks?.mesh_16x16_10class) {
    const m16 = thermalData.robustness_benchmarks.mesh_16x16_10class;
    document.getElementById("kpi-recovery").textContent =
      `${m16.unaware_crash_pct.toFixed(1)}% → ${m16.itd_restored_pct.toFixed(1)}%`;
  }
  if (sparamData?.mean_fidelity_c_band) {
    document.getElementById("kpi-fidelity").textContent =
      `${(sparamData.mean_fidelity_c_band * 100).toFixed(2)}%`;
  }
  if (thermalData?.scalability_analysis?.["16"]?.condition_number) {
    document.getElementById("kpi-kappa").textContent =
      `κ(H) = ${thermalData.scalability_analysis["16"].condition_number.toFixed(2)}`;
  }

  const cardsEl = document.getElementById("stack-cards");
  const detailEl = document.getElementById("stack-detail");
  const filterBtns = document.querySelectorAll("[data-stack-filter]");

  let activeId = "fde";
  let activeFilter = "all";

  function render() {
    cardsEl.innerHTML = STACK_LAYERS.map((layer) => {
      const isDim = activeFilter !== "all" && layer.discipline !== activeFilter;
      const isAct = layer.id === activeId;
      const tagColor = layer.discipline === "ece" ? "text-amber" : "text-cyan";
      return `
        <button class="stack-card ${isAct ? "active" : ""} ${isDim ? "dimmed" : ""}" data-layer="${layer.id}">
          <div class="stack-card__tag mono ${tagColor}">${layer.tag}</div>
          <div class="stack-card__title">${layer.title}</div>
          <div class="stack-card__file mono">${layer.file}</div>
        </button>
      `;
    }).join("");

    const sel = STACK_LAYERS.find((l) => l.id === activeId) || STACK_LAYERS[0];
    detailEl.innerHTML = `
      <div>
        <div class="mono text-cyan" style="font-size:0.78rem;margin-bottom:4px;">${sel.title}</div>
        <div style="font-size:0.86rem;color:var(--text-secondary);max-width:780px;">${sel.summary}</div>
      </div>
      <a class="btn btn--secondary btn--sm" href="${sel.target}">${sel.cta} →</a>
    `;

    cardsEl.querySelectorAll("[data-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeId = btn.dataset.layer;
        render();
      });
    });
  }

  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      filterBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.stackFilter;
      render();
    });
  });

  render();
}
