/**
 * Layer 03: Validated 2D Scipy PDE Field + Live Multi-Scale Thermal Die Simulator
 */

import {
  generateClementsLayout,
  computeThermalMatrix,
  invertMatrix,
  estimateConditionNumber,
  matVecMul,
  evaluateDieTemperatureGrid,
} from "../math/thermal.js";
import { infernoColor, drawHeatmapGrid } from "./canvas_utils.js";

export function initThermalLab(pdeData) {
  const pdeCanvas = document.getElementById("pde-map-canvas");
  const milCanvas = document.getElementById("milanizadeh-canvas");
  const nSel = document.getElementById("thermal-n-select");
  const modeSel = document.getElementById("thermal-mode-select");
  const pitchSlider = document.getElementById("pitch-slider");
  const lthSlider = document.getElementById("lth-slider");
  const pitchValEl = document.getElementById("pitch-val");
  const lthValEl = document.getElementById("lth-val");

  const liveDieCanvas = document.getElementById("live-die-canvas");
  const hMatCanvas = document.getElementById("h-matrix-canvas");

  if (pdeData?.r2_score) {
    document.getElementById("pde-r2-badge").textContent =
      `R² = ${pdeData.r2_score.toFixed(4)}`;
  }

  function renderValidatedPde() {
    drawHeatmapGrid(pdeCanvas, pdeData.T_norm, infernoColor);
    const ctx = pdeCanvas.getContext("2d");
    // Draw 100 um Ti micro-heater bar at center (x in [-50, 50], y = 0)
    const w = pdeCanvas.width,
      h = pdeCanvas.height;
    const heaterW = (100 / 600) * w;
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2;
    ctx.strokeRect((w - heaterW) / 2, h / 2 - 4, heaterW, 8);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText("100 µm Ti Micro-Heater", (w - heaterW) / 2 - 22, h / 2 - 12);

    // Milanizadeh 2019 comparison chart
    const mctx = milCanvas.getContext("2d");
    const mw = milCanvas.width,
      mh = milCanvas.height;
    mctx.clearRect(0, 0, mw, mh);
    const padL = 46,
      padR = 16,
      padT = 18,
      padB = 26;
    const pw = mw - padL - padR,
      ph = mh - padT - padB;
    const toX = (p) => padL + ((p - 20) / 140) * pw;
    const toY = (pct) => padT + ph - (pct / 55) * ph;

    mctx.strokeStyle = "rgba(148,163,184,0.16)";
    for (let g = 0; g <= 4; g++) {
      const yy = padT + (g / 4) * ph;
      mctx.beginPath();
      mctx.moveTo(padL, yy);
      mctx.lineTo(mw - padR, yy);
      mctx.stroke();
    }

    const pts = pdeData.validation;
    // PDE curve
    mctx.strokeStyle = "#38bdf8";
    mctx.lineWidth = 2.2;
    mctx.beginPath();
    pts.forEach((pt, i) => {
      const x = toX(pt.pitch_um),
        y = toY(pt.pde_pct);
      if (i === 0) mctx.moveTo(x, y);
      else mctx.lineTo(x, y);
    });
    mctx.stroke();

    // Experimental points
    pts.forEach((pt) => {
      const x = toX(pt.pitch_um),
        y = toY(pt.exp_pct);
      mctx.fillStyle = "#10b981";
      mctx.beginPath();
      mctx.arc(x, y, 5, 0, Math.PI * 2);
      mctx.fill();
    });

    mctx.fillStyle = "#94a3b8";
    mctx.font = "11px JetBrains Mono, monospace";
    mctx.fillText("Exp Silicon (Milanizadeh 2019, green) vs. 2D PDE (cyan)", padL, 12);
    mctx.fillText("25µm", toX(25) - 10, mh - 6);
    mctx.fillText("50µm", toX(50) - 10, mh - 6);
    mctx.fillText("100µm", toX(100) - 12, mh - 6);
    mctx.fillText("150µm", toX(150) - 16, mh - 6);
  }

  let cachedThermalKey = "";
  let cachedThermal = null;

  function renderLiveDie() {
    const N = Number(nSel.value);
    const mode = modeSel.value;
    const pitchY = Number(pitchSlider.value);
    const L_th = Number(lthSlider.value);

    pitchValEl.textContent = `${pitchY} µm`;
    lthValEl.textContent = `${L_th.toFixed(1)} µm`;

    const key = `${N}:${pitchY}:${L_th}`;
    if (key !== cachedThermalKey) {
      const layout = generateClementsLayout(N, pitchY, 100.0);
      const { H, maxOffDiagSum } = computeThermalMatrix(layout, L_th);
      const H_inv = invertMatrix(H);
      const cond = estimateConditionNumber(H, H_inv);
      cachedThermal = { layout, H, H_inv, maxOffDiagSum, cond };
      cachedThermalKey = key;
    }
    const { layout, H, H_inv, maxOffDiagSum, cond } = cachedThermal;
    const M = layout.length;

    // Deterministic target phase profile in [0.4, 2.8] rad
    const targetThetas = Float64Array.from(
      { length: M },
      (_, i) => 0.8 + 1.6 * (0.5 + 0.5 * Math.sin(i * 1.17 + 0.3))
    );

    let drivePowers;
    let effectiveThetas;
    if (mode === "ideal") {
      drivePowers = targetThetas;
      effectiveThetas = targetThetas;
    } else if (mode === "unaware") {
      drivePowers = targetThetas;
      effectiveThetas = matVecMul(H, drivePowers);
    } else {
      drivePowers = matVecMul(H_inv, targetThetas);
      effectiveThetas = matVecMul(H, drivePowers);
    }

    let mse = 0;
    for (let i = 0; i < M; i++) {
      const d = effectiveThetas[i] - targetThetas[i];
      mse += d * d;
    }
    const rmse = Math.sqrt(mse / M);

    document.getElementById("th-mzi-count").textContent = String(M);
    document.getElementById("th-cond").textContent = cond.toFixed(2);
    document.getElementById("th-gershgorin").textContent =
      maxOffDiagSum.toFixed(3);
    document.getElementById("th-phase-err").textContent = rmse.toFixed(4);

    // Evaluate live 2D die temperature grid
    const { grid, maxT } = evaluateDieTemperatureGrid(layout, drivePowers, L_th, 90, 52);
    const normGrid = grid.map((row) =>
      Array.from(row, (v) => v / (maxT + 1e-6))
    );
    drawHeatmapGrid(liveDieCanvas, normGrid, infernoColor);

    // Draw H matrix heatmap
    const normH = H.map((row) => Array.from(row, (v) => Math.min(1, Math.max(0, v))));
    drawHeatmapGrid(hMatCanvas, normH, infernoColor);
  }

  [nSel, modeSel, pitchSlider, lthSlider].forEach((el) =>
    el.addEventListener("input", renderLiveDie)
  );

  renderValidatedPde();
  renderLiveDie();
}
