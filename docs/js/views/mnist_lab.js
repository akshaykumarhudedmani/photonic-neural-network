/**
 * Layer 04: Interactive Optical MNIST Inference Sandbox + Benchmarks & Figures
 */

import { projectPCA, runOpticalMnistInference } from "../math/optics_inference.js";

const FIGURE_ITEMS = [
  {
    src: "assets/figures/01_waveguide_fde_mode_profile.png",
    title: "01 · SOI Waveguide FDE Mode & Dispersion",
  },
  {
    src: "assets/figures/02_directional_coupler_supermodes.png",
    title: "02 · Directional Coupler Even/Odd Supermodes",
  },
  {
    src: "assets/figures/03_interconnect_circuit_schematic.png",
    title: "03 · Clements 4×4 Photonic Circuit Schematic",
  },
  {
    src: "assets/figures/04_interconnect_transmission_spectra.png",
    title: "04 · INTERCONNECT C-Band Transmission Spectra",
  },
  {
    src: "assets/figures/05_mnist_photonic_neural_network_benchmarks.png",
    title: "05 · Pure Optical MNIST Benchmark & HAT",
  },
  {
    src: "assets/figures/06_thermal_crosstalk_mitigation.png",
    title: "06 · 2D PDE Validation & N=16 ITD/TCAT Scaling",
  },
];

export function initMnistLab(mnistDemo, thermalBench, openLightbox) {
  const drawpad = document.getElementById("mnist-drawpad");
  const clearBtn = document.getElementById("clear-drawpad");
  const scaleSel = document.getElementById("mnist-scale-select");
  const noiseSlider = document.getElementById("mnist-noise-slider");
  const noiseValEl = document.getElementById("mnist-noise-val");
  const samplesEl = document.getElementById("mnist-samples");
  const resultsEl = document.getElementById("mnist-inference-results");
  const benchEl = document.getElementById("benchmark-bars");
  const figEl = document.getElementById("figures-gallery");

  // 28x28 backing grid in [0..1]
  let grid28 = new Float32Array(784);
  let activeSampleIdx = 0;
  let drawing = false;

  function renderDrawpad() {
    const ctx = drawpad.getContext("2d");
    const cell = drawpad.width / 28;
    ctx.fillStyle = "#04070e";
    ctx.fillRect(0, 0, drawpad.width, drawpad.height);
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = grid28[r * 28 + c];
        if (v > 0.02) {
          const b = Math.round(v * 255);
          ctx.fillStyle = `rgb(${Math.round(b * 0.45)}, ${Math.round(b * 0.85)}, ${b})`;
          ctx.fillRect(c * cell, r * cell, cell + 0.5, cell + 0.5);
        }
      }
    }
  }

  function paintAt(clientX, clientY) {
    const rect = drawpad.getBoundingClientRect();
    const cx = ((clientX - rect.left) / rect.width) * 28;
    const cy = ((clientY - rect.top) / rect.height) * 28;
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const d2 = (c + 0.5 - cx) ** 2 + (r + 0.5 - cy) ** 2;
        if (d2 < 3.4) {
          const add = Math.exp(-d2 / 1.35) * 0.75;
          grid28[r * 28 + c] = Math.min(1, grid28[r * 28 + c] + add);
        }
      }
    }
    renderDrawpad();
    runInference();
  }

  drawpad.addEventListener("pointerdown", (e) => {
    drawing = true;
    drawpad.setPointerCapture(e.pointerId);
    paintAt(e.clientX, e.clientY);
  });
  drawpad.addEventListener("pointermove", (e) => {
    if (drawing) paintAt(e.clientX, e.clientY);
  });
  drawpad.addEventListener("pointerup", () => {
    drawing = false;
  });

  clearBtn.addEventListener("click", () => {
    grid28.fill(0);
    renderDrawpad();
    runInference();
  });

  function loadSample(idx) {
    activeSampleIdx = idx;
    const sample = mnistDemo.samples[idx];
    grid28 = Float32Array.from(sample.pixels);
    renderDrawpad();
    samplesEl.querySelectorAll(".sample-btn").forEach((b, i) => {
      b.classList.toggle("active", i === idx);
    });
    runInference();
  }

  function buildSampleStrip() {
    // Show one sample per digit 0..9 (even indices)
    samplesEl.innerHTML = mnistDemo.samples
      .filter((_, i) => i % 2 === 0)
      .map(
        (s, k) =>
          `<button class="sample-btn ${k === 0 ? "active" : ""}" data-sidx="${k * 2}" title="Digit ${s.label}">${s.label}</button>`
      )
      .join("");
    samplesEl.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadSample(Number(btn.dataset.sidx)));
    });
  }

  function runInference() {
    const N = Number(scaleSel.value);
    const numClasses = N === 4 ? 4 : 10;
    const noiseStd = Number(noiseSlider.value);
    noiseValEl.textContent = `${noiseStd.toFixed(3)} rad`;

    const pca = N === 4 ? mnistDemo.pca4 : mnistDemo.pca16;
    const wSet = N === 4 ? mnistDemo.weights_n4 : mnistDemo.weights_n16;

    const xOpt = projectPCA(grid28, pca);
    const res = runOpticalMnistInference(
      xOpt,
      N,
      numClasses,
      wSet.ideal,
      wSet.tcat,
      noiseStd,
      50.0
    );

    const cards = [
      { key: "ideal", title: "Ideal Software", color: "#38bdf8" },
      { key: "unaware", title: "Unaware Thermal Bleed", color: "#ef4444" },
      { key: "itd", title: "ITD Pre-Inverted (H⁻¹)", color: "#f59e0b" },
      { key: "tcat", title: "TCAT Co-Trained", color: "#10b981" },
    ];

    resultsEl.innerHTML = cards
      .map((c) => {
        const r = res[c.key];
        const bars = r.probs
          .map(
            (p, digit) => `
          <div class="inf-bar-row mono">
            <span>${digit}</span>
            <div class="inf-bar-track">
              <div class="inf-bar-fill" style="width:${(p * 100).toFixed(1)}%;background:${digit === r.pred ? c.color : "rgba(148,163,184,0.35)"};"></div>
            </div>
            <span>${(p * 100).toFixed(0)}%</span>
          </div>
        `
          )
          .join("");
        return `
          <div class="inf-card">
            <div class="inf-card__head mono">
              <span>${c.title}</span>
              <span style="color:${c.color};font-weight:600;">Pred: ${r.pred} (${(r.probs[r.pred] * 100).toFixed(0)}%)</span>
            </div>
            <div class="inf-bars">${bars}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderBenchmarksAndFigures() {
    const m4 = thermalBench.robustness_benchmarks.mesh_4x4_4class;
    const m16 = thermalBench.robustness_benchmarks.mesh_16x16_10class;

    const renderGroup = (title, obj) => {
      const rows = [
        ["Ideal Baseline", obj.ideal_pct, "#38bdf8"],
        ["Unaware Bleed", obj.unaware_crash_pct, "#ef4444"],
        ["ITD Restored", obj.itd_restored_pct, "#f59e0b"],
        ["TCAT Co-Trained", obj.tcat_optimal_pct, "#10b981"],
      ];
      return `
        <div class="bench-group">
          <div class="mono" style="font-size:0.82rem;font-weight:600;margin-bottom:6px;">${title}</div>
          ${rows
            .map(
              ([lbl, val, col]) => `
            <div class="bench-row mono">
              <span style="color:var(--text-secondary)">${lbl}</span>
              <div class="inf-bar-track">
                <div class="inf-bar-fill" style="width:${val}%;background:${col};"></div>
              </div>
              <span style="text-align:right;color:${col}">${val.toFixed(1)}%</span>
            </div>
          `
            )
            .join("")}
        </div>
      `;
    };

    benchEl.innerHTML =
      renderGroup("4×4 Clements Mesh (6 MZIs · 4-Class MNIST)", m4) +
      renderGroup("16×16 Clements Mesh (120 MZIs · 10-Class MNIST)", m16);

    figEl.innerHTML = FIGURE_ITEMS.map(
      (fig, i) => `
      <button class="figure-card" data-fig="${i}">
        <img src="${fig.src}" alt="${fig.title}" loading="lazy" />
        <div class="figure-card__title mono">${fig.title}</div>
      </button>
    `
    ).join("");

    figEl.querySelectorAll(".figure-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const f = FIGURE_ITEMS[Number(btn.dataset.fig)];
        openLightbox(f.src, f.title);
      });
    });
  }

  scaleSel.addEventListener("change", runInference);
  noiseSlider.addEventListener("input", runInference);

  buildSampleStrip();
  renderBenchmarksAndFigures();
  loadSample(0);
}
