/**
 * Layer 01: Interactive Lumerical FDE Mode Explorer & Parametric Sweep Lab
 */

import { infernoColor, divergingColor, drawHeatmapGrid } from "./canvas_utils.js";

export function initFdeExplorer(fdeData, hardwareDb) {
  const canvas = document.getElementById("fde-canvas");
  const sliceCanvas = document.getElementById("fde-slice-canvas");
  const modeSelect = document.getElementById("fde-mode-select");
  const coreToggle = document.getElementById("fde-core-overlay");
  const metaEl = document.getElementById("fde-meta-readout");
  const probeEl = document.getElementById("fde-probe-readout");

  const wlSlider = document.getElementById("wl-slider");
  const wlReadout = document.getElementById("wl-readout");
  const dispCanvas = document.getElementById("dispersion-canvas");
  const gapCanvas = document.getElementById("coupler-gap-canvas");

  let probeRow = 25;
  let probeCol = 25;

  function getActiveField() {
    const val = modeSelect.value;
    if (val === "wg_IE") {
      return {
        grid: fdeData.waveguide.I_E,
        y: fdeData.waveguide.y_um,
        z: fdeData.waveguide.z_um,
        colorFn: infernoColor,
        meta: `n_eff = ${fdeData.waveguide.neff} · 500 × 220 nm SOI Strip (TE0 |E|²)`,
        isCoupler: false,
      };
    }
    if (val === "wg_IH") {
      return {
        grid: fdeData.waveguide.I_H,
        y: fdeData.waveguide.y_um,
        z: fdeData.waveguide.z_um,
        colorFn: infernoColor,
        meta: `n_eff = ${fdeData.waveguide.neff} · Magnetic Field Intensity |H|²`,
        isCoupler: false,
      };
    }
    if (val === "wg_Ey") {
      return {
        grid: fdeData.waveguide.Ey_real,
        y: fdeData.waveguide.y_um,
        z: fdeData.waveguide.z_um,
        colorFn: divergingColor,
        meta: `n_eff = ${fdeData.waveguide.neff} · Transverse Electric Field Re(Ey)`,
        isCoupler: false,
      };
    }
    if (val === "cp_even") {
      return {
        grid: fdeData.coupler.I_even,
        y: fdeData.coupler.y_um,
        z: fdeData.coupler.z_um,
        colorFn: infernoColor,
        meta: `n_even = ${fdeData.coupler.neff_even} · Symmetric Coupler Supermode (Gap = 200 nm)`,
        isCoupler: true,
      };
    }
    return {
      grid: fdeData.coupler.I_odd,
      y: fdeData.coupler.y_um,
      z: fdeData.coupler.z_um,
      colorFn: infernoColor,
      meta: `n_odd = ${fdeData.coupler.neff_odd} · Anti-Symmetric Coupler Supermode (Gap = 200 nm)`,
      isCoupler: true,
    };
  }

  function renderFde() {
    const field = getActiveField();
    metaEl.textContent = field.meta;
    drawHeatmapGrid(canvas, field.grid, field.colorFn);

    const ctx = canvas.getContext("2d");
    const yMin = field.y[0],
      yMax = field.y[field.y.length - 1];
    const zMin = field.z[0],
      zMax = field.z[field.z.length - 1];
    const toPxX = (yUm) => ((yUm - yMin) / (yMax - yMin)) * canvas.width;
    const toPxY = (zUm) =>
      canvas.height - ((zUm - zMin) / (zMax - zMin)) * canvas.height;

    if (coreToggle.checked) {
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      if (!field.isCoupler) {
        const x0 = toPxX(-0.25),
          x1 = toPxX(0.25);
        const y0 = toPxY(0.22),
          y1 = toPxY(0.0);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      } else {
        // Two 500 nm cores separated by 200 nm gap
        const cores = [
          [-0.6, -0.1],
          [0.1, 0.6],
        ];
        for (const [yl, yr] of cores) {
          const x0 = toPxX(yl),
            x1 = toPxX(yr);
          const y0 = toPxY(0.11),
            y1 = toPxY(-0.11);
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        }
      }
      ctx.restore();
    }

    // Draw probe crosshair
    const px = (probeCol / (field.grid[0].length - 1)) * canvas.width;
    const py =
      canvas.height - (probeRow / (field.grid.length - 1)) * canvas.height;
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, canvas.height);
    ctx.moveTo(0, py);
    ctx.lineTo(canvas.width, py);
    ctx.stroke();
    ctx.restore();

    const val = field.grid[probeRow][probeCol];
    probeEl.textContent = `Probe (y = ${field.y[probeCol].toFixed(2)} µm, z = ${field.z[probeRow].toFixed(2)} µm) → Amplitude = ${val.toFixed(4)}`;

    renderSlice(field);
  }

  function renderSlice(field) {
    const ctx = sliceCanvas.getContext("2d");
    const w = sliceCanvas.width,
      h = sliceCanvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    const row = field.grid[probeRow];
    const isDiverging = modeSelect.value === "wg_Ey";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < row.length; i++) {
      const x = (i / (row.length - 1)) * w;
      const normY = isDiverging ? (row[i] + 1) / 2 : row[i];
      const y = h - 10 - normY * (h - 20);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  let rafPending = false;
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = 1 - (e.clientY - rect.top) / rect.height;
    const field = getActiveField();
    probeCol = Math.max(0, Math.min(field.grid[0].length - 1, Math.round(rx * (field.grid[0].length - 1))));
    probeRow = Math.max(0, Math.min(field.grid.length - 1, Math.round(ry * (field.grid.length - 1))));
    if (!rafPending) {
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        renderFde();
      });
    }
  });

  modeSelect.addEventListener("change", renderFde);
  coreToggle.addEventListener("change", renderFde);

  function renderSweeps() {
    const wl = Number(wlSlider.value);
    wlReadout.textContent = `${wl} nm`;

    const sweep = hardwareDb.waveguide_nominal.dispersion_sweep;
    // Interpolate neff & ng
    const wlUm = wl / 1000;
    let p0 = sweep[0],
      p1 = sweep[sweep.length - 1];
    for (let i = 0; i < sweep.length - 1; i++) {
      if (wlUm >= sweep[i].wavelength_um && wlUm <= sweep[i + 1].wavelength_um) {
        p0 = sweep[i];
        p1 = sweep[i + 1];
        break;
      }
    }
    const t = p1.wavelength_um === p0.wavelength_um ? 0 : (wlUm - p0.wavelength_um) / (p1.wavelength_um - p0.wavelength_um);
    const neff = p0.neff + (p1.neff - p0.neff) * t;
    const ng = p0.group_index + (p1.group_index - p0.group_index) * t;
    // 500 um effective optical path -> latency in ps
    const latencyPs = ((500e-6 * ng) / 2.99792458e8) * 1e12;

    document.getElementById("m-neff").textContent = neff.toFixed(4);
    document.getElementById("m-ng").textContent = ng.toFixed(4);
    document.getElementById("m-latency").textContent = `${latencyPs.toFixed(2)} ps`;
    document.getElementById("m-l3db").textContent = `${hardwareDb.directional_coupler.nominal_L_3dB_um} µm`;

    // Draw dispersion plot
    const ctx = dispCanvas.getContext("2d");
    const w = dispCanvas.width,
      h = dispCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const padL = 46,
      padR = 16,
      padT = 14,
      padB = 26;
    const pw = w - padL - padR,
      ph = h - padT - padB;

    const minN = 2.28,
      maxN = 2.42;
    const toX = (wNm) => padL + ((wNm - 1500) / 100) * pw;
    const toY = (n) => padT + ph - ((n - minN) / (maxN - minN)) * ph;

    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const yy = padT + (g / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(w - padR, yy);
      ctx.stroke();
    }

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    sweep.forEach((pt, idx) => {
      const x = toX(pt.wavelength_nm ? pt.wavelength_nm : pt.wavelength_um * 1000);
      const y = toY(pt.neff);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Probe marker
    const mx = toX(wl),
      my = toY(neff);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, padT);
    ctx.lineTo(mx, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText("2.42", 6, padT + 8);
    ctx.fillText("2.28", 6, padT + ph);
    ctx.fillText("1500nm", padL, h - 6);
    ctx.fillText("1550nm", toX(1550) - 20, h - 6);
    ctx.fillText("1600nm", w - 52, h - 6);
  }

  function renderCouplerGap() {
    const rows = fdeData.coupler_gap_csv;
    const ctx = gapCanvas.getContext("2d");
    const w = gapCanvas.width,
      h = gapCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const padL = 46,
      padR = 16,
      padT = 16,
      padB = 26;
    const pw = w - padL - padR,
      ph = h - padT - padB;

    const toX = (g) => padL + ((g - 160) / 80) * pw;
    const toY = (l) => padT + ph - ((l - 20) / 70) * ph;

    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const yy = padT + (g / 3) * ph;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(w - padR, yy);
      ctx.stroke();
    }

    const drawSeries = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      rows.forEach((r, i) => {
        const x = toX(r.gap_nm),
          y = toY(r[key]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      rows.forEach((r) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(toX(r.gap_nm), toY(r[key]), 3.5, 0, Math.PI * 2);
        ctx.fill();
      });
    };

    drawSeries("L_3dB_um", "#38bdf8");
    drawSeries("L_pi_um", "#f59e0b");

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText("L_3dB (cyan) · L_pi (amber)", padL, 12);
    ctx.fillText("160nm", padL, h - 6);
    ctx.fillText("200nm", toX(200) - 16, h - 6);
    ctx.fillText("240nm", w - 46, h - 6);
  }

  wlSlider.addEventListener("input", renderSweeps);
  renderFde();
  renderSweeps();
  renderCouplerGap();
}
