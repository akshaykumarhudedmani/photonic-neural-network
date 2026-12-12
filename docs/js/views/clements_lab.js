/**
 * Layer 02: Live 4x4 Clements SVD Compiler, Interactive Mesh Schematic,
 * and Touchstone .s4p Broadband S-Parameter Analyzer
 */

import { compileWeightMatrix, propagateClementsMesh } from "../math/clements.js";

const PRESETS = {
  trained: [
    [0.65, -0.42, 0.18, 0.88],
    [0.12, 0.95, -0.31, 0.05],
    [-0.78, 0.22, 0.64, -0.19],
    [0.33, -0.15, 0.82, 0.47],
  ],
  hadamard: [
    [0.5, 0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5, -0.5],
    [0.5, 0.5, -0.5, -0.5],
    [0.5, -0.5, -0.5, 0.5],
  ],
  rotation: [
    [0.866, -0.5, 0.0, 0.0],
    [0.5, 0.866, 0.0, 0.0],
    [0.0, 0.0, 0.707, -0.707],
    [0.0, 0.0, 0.707, 0.707],
  ],
};

export function initClementsLab(hardwareDb, sparamSpectrum) {
  const matrixGrid = document.getElementById("weight-matrix-grid");
  const presetSel = document.getElementById("matrix-preset");
  const chSlidersEl = document.getElementById("input-channel-sliders");
  const svdSummaryEl = document.getElementById("svd-summary");
  const reconErrEl = document.getElementById("compiler-recon-err");
  const svgEl = document.getElementById("clements-svg");
  const inspectorEl = document.getElementById("mzi-inspector");
  const tableBody = document.querySelector("#mzi-table tbody");

  const spSlider = document.getElementById("sparam-wl-slider");
  const spWlVal = document.getElementById("sparam-wl-val");
  const spMatWl = document.getElementById("sparam-matrix-wl");
  const fidelityCanvas = document.getElementById("fidelity-canvas");
  const spGridEl = document.getElementById("sparam-heatmap-grid");

  let W = PRESETS.trained.map((r) => r.slice());
  let inputVec = [1.0, 0.4, 0.2, 0.0];
  let selectedMziIdx = 0;

  function buildMatrixInputs() {
    matrixGrid.innerHTML = "";
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.step = "0.05";
        inp.value = W[i][j].toFixed(2);
        inp.setAttribute("aria-label", `Weight W[${i}][${j}]`);
        inp.addEventListener("input", () => {
          const val = parseFloat(inp.value);
          W[i][j] = Number.isFinite(val) ? val : 0;
          compileAndRender();
        });
        matrixGrid.appendChild(inp);
      }
    }
  }

  function buildChannelSliders() {
    chSlidersEl.innerHTML = inputVec
      .map(
        (v, idx) => `
      <div class="ch-slider mono">
        <label>Ch ${idx}: <strong id="ch-val-${idx}">${v.toFixed(2)}</strong></label>
        <input type="range" min="0" max="1" step="0.05" value="${v}" data-ch="${idx}" />
      </div>
    `
      )
      .join("");
    chSlidersEl.querySelectorAll("input").forEach((sl) => {
      sl.addEventListener("input", () => {
        const idx = Number(sl.dataset.ch);
        inputVec[idx] = Number(sl.value);
        document.getElementById(`ch-val-${idx}`).textContent =
          inputVec[idx].toFixed(2);
        compileAndRender();
      });
    });
  }

  function compileAndRender() {
    const compiled = compileWeightMatrix(W, hardwareDb);
    reconErrEl.textContent = `SVD RMSE: ${compiled.reconstruction_rmse.toExponential(2)}`;

    svdSummaryEl.innerHTML = compiled.singular_values_sigma
      .map(
        (s, i) => `
      <div class="svd-pill">
        <div class="text-cyan">σ_${i}: ${s.toFixed(3)}</div>
        <div style="color:var(--text-muted)">${compiled.optical_attenuations_dB[i]} dB</div>
      </div>
    `
      )
      .join("");

    const prop = propagateClementsMesh(inputVec, compiled.mzi_mesh_U, 1550);
    renderSchematic(compiled.mzi_mesh_U, prop.stages);
    renderMziTable(compiled.mzi_mesh_U);
    renderInspector(compiled.mzi_mesh_U[selectedMziIdx], selectedMziIdx);
  }

  function renderSchematic(mziList, stages) {
    const yPos = [45, 105, 165, 225];
    const xStart = 55;
    const xLayer = { 1: 185, 2: 375, 3: 565 };
    const xEnd = 705;

    let html = "";
    // Waveguide horizontal tracks
    for (let ch = 0; ch < 4; ch++) {
      const pOut = stages[stages.length - 1][ch];
      const normIn = inputVec[ch] ** 2;
      html += `<line x1="${xStart}" y1="${yPos[ch]}" x2="${xEnd}" y2="${yPos[ch]}" stroke="rgba(56,189,248,0.28)" stroke-width="3" />`;
      html += `<text x="16" y="${yPos[ch] + 4}" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">In ${ch} (${normIn.toFixed(2)})</text>`;
      html += `<text x="${xEnd + 8}" y="${yPos[ch] + 4}" fill="#10b981" font-size="11" font-family="JetBrains Mono, monospace">${pOut.toFixed(2)}</text>`;
    }

    // MZI nodes
    mziList.forEach((m, idx) => {
      const cx =
        xLayer[m.layer] + (m.layer === 2 ? (m.channel_m === 1 ? -35 : 35) : m.layer === 3 ? (m.channel_m === 0 ? -50 : m.channel_m === 1 ? 0 : 50) : 0);
      const y1 = yPos[m.channel_m];
      const y2 = yPos[m.channel_n];
      const ym = (y1 + y2) / 2;
      const isSel = idx === selectedMziIdx;
      const stroke = isSel ? "#38bdf8" : "#f59e0b";
      const fill = isSel ? "rgba(56,189,248,0.2)" : "rgba(15,23,42,0.95)";

      html += `
        <g class="mzi-node" data-mzi="${idx}" style="cursor:pointer;">
          <line x1="${cx}" y1="${y1}" x2="${cx}" y2="${y2}" stroke="${stroke}" stroke-width="2" />
          <rect x="${cx - 28}" y="${ym - 16}" width="56" height="32" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="${isSel ? 2.2 : 1.4}" />
          <text x="${cx}" y="${ym - 2}" text-anchor="middle" fill="#f1f5f9" font-size="10" font-family="JetBrains Mono, monospace">MZI ${idx + 1}</text>
          <text x="${cx}" y="${ym + 10}" text-anchor="middle" fill="#94a3b8" font-size="9" font-family="JetBrains Mono, monospace">${m.heater_theta_voltage_V}V</text>
        </g>
      `;
    });

    svgEl.innerHTML = html;
    svgEl.querySelectorAll(".mzi-node").forEach((node) => {
      node.addEventListener("click", () => {
        selectedMziIdx = Number(node.dataset.mzi);
        compileAndRender();
      });
    });
  }

  function renderMziTable(mziList) {
    tableBody.innerHTML = mziList
      .map(
        (m, idx) => `
      <tr class="${idx === selectedMziIdx ? "selected" : ""}" data-row="${idx}" style="cursor:pointer;">
        <td>#${idx + 1}</td>
        <td>L${m.layer}</td>
        <td>${m.channel_m}–${m.channel_n}</td>
        <td>${m.theta_rad.toFixed(3)}</td>
        <td>${m.phi_rad.toFixed(3)}</td>
        <td class="text-amber">${m.heater_theta_voltage_V.toFixed(3)}</td>
        <td>+${m.heater_theta_delta_T_C.toFixed(1)}</td>
        <td>${m.power_mW.toFixed(1)}</td>
      </tr>
    `
      )
      .join("");
    tableBody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        selectedMziIdx = Number(tr.dataset.row);
        compileAndRender();
      });
    });
  }

  function renderInspector(m, idx) {
    if (!m) return;
    inspectorEl.innerHTML = `
      <div class="mono" style="display:flex;gap:18px;flex-wrap:wrap;align-items:center;">
        <span class="text-cyan"><strong>MZI #${idx + 1}</strong> (Ch ${m.channel_m}–${m.channel_n}, Layer ${m.layer})</span>
        <span>θ = ${m.theta_rad.toFixed(4)} rad (<strong>${m.heater_theta_voltage_V} V</strong>, +${m.heater_theta_delta_T_C}°C)</span>
        <span>φ = ${m.phi_rad.toFixed(4)} rad (<strong>${m.heater_phi_voltage_V} V</strong>, +${m.heater_phi_delta_T_C}°C)</span>
        <span class="text-amber">Total Heater Power: ${m.power_mW} mW</span>
      </div>
    `;
  }

  presetSel.addEventListener("change", () => {
    const key = presetSel.value;
    if (key === "random") {
      W = Array.from({ length: 4 }, () =>
        Array.from({ length: 4 }, () => Number((Math.random() * 1.8 - 0.9).toFixed(2)))
      );
    } else {
      W = PRESETS[key].map((r) => r.slice());
    }
    buildMatrixInputs();
    compileAndRender();
  });

  // Broadband S-parameter analyzer
  function renderSparamView() {
    const pts = sparamSpectrum.points;
    const idx = Math.min(pts.length - 1, Math.max(0, Number(spSlider.value)));
    const pt = pts[idx];
    spWlVal.textContent = `${pt.wavelength_nm.toFixed(1)} nm`;
    spMatWl.textContent = `${pt.wavelength_nm.toFixed(1)} nm`;

    // Render 4x4 power heatmap
    spGridEl.innerHTML = pt.power_4x4
      .flat()
      .map((val, k) => {
        const i = Math.floor(k / 4) + 1;
        const j = (k % 4) + 1;
        const alpha = Math.min(0.85, 0.1 + val * 0.9);
        return `
          <div class="sparam-cell" style="background:rgba(56,189,248,${alpha.toFixed(2)});color:${val > 0.45 ? "#04111f" : "#f1f5f9"};">
            <div style="font-size:0.65rem;opacity:0.75;">S${i}${j}</div>
            <div><strong>${val.toFixed(3)}</strong></div>
          </div>
        `;
      })
      .join("");

    // Render fidelity spectrum
    const ctx = fidelityCanvas.getContext("2d");
    const w = fidelityCanvas.width,
      h = fidelityCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const padL = 46,
      padR = 16,
      padT = 18,
      padB = 26;
    const pw = w - padL - padR,
      ph = h - padT - padB;

    const toX = (wl) => padL + ((wl - 1500) / 100) * pw;
    const toY = (fid) => padT + ph - ((fid - 0.99) / 0.011) * ph;

    // C-band shaded region (1530-1570 nm)
    ctx.fillStyle = "rgba(16, 185, 129, 0.09)";
    ctx.fillRect(toX(1530), padT, toX(1570) - toX(1530), ph);

    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.beginPath();
    ctx.moveTo(padL, toY(0.998));
    ctx.lineTo(w - padR, toY(0.998));
    ctx.stroke();

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = toX(p.wavelength_nm);
      const y = Math.min(padT + ph, Math.max(padT, toY(p.fidelity)));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Probe line
    const px = toX(pt.wavelength_nm);
    const py = toY(pt.fidelity);
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText(`F = ${(pt.fidelity * 100).toFixed(2)}%`, padL + 8, padT + 14);
    ctx.fillText("C-Band (1530–1570 nm)", toX(1532), padT + ph - 8);
    ctx.fillText("1500nm", padL, h - 6);
    ctx.fillText("1600nm", w - 52, h - 6);
  }

  spSlider.addEventListener("input", renderSparamView);

  buildMatrixInputs();
  buildChannelSliders();
  compileAndRender();
  renderSparamView();
}
