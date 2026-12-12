/**
 * Shared scientific colormaps (Inferno-like & Diverging Cyan-Amber)
 * and crisp 2D canvas drawing helpers.
 */

export function infernoColor(t) {
  const x = Math.max(0, Math.min(1, t));
  // Smooth 5-stop scientific thermal/optical colormap
  const stops = [
    [9, 13, 22],      // 0.00: deep obsidian
    [30, 58, 138],    // 0.25: deep cobalt
    [14, 165, 233],   // 0.50: 1550nm cyan
    [245, 158, 11],   // 0.75: heater amber
    [254, 243, 199],  // 1.00: hot white-gold
  ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

export function divergingColor(t) {
  // t in [-1, 1] -> coral (-1) -> slate (0) -> cyan (+1)
  const x = Math.max(-1, Math.min(1, t));
  if (x >= 0) {
    return [
      Math.round(15 + (56 - 15) * x),
      Math.round(23 + (189 - 23) * x),
      Math.round(42 + (248 - 42) * x),
    ];
  }
  const n = -x;
  return [
    Math.round(15 + (239 - 15) * n),
    Math.round(23 + (68 - 23) * n),
    Math.round(42 + (68 - 42) * n),
  ];
}

export function drawHeatmapGrid(canvas, grid, colorFn = infernoColor) {
  const ctx = canvas.getContext("2d");
  const rows = grid.length;
  const cols = grid[0].length;
  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  const octx = off.getContext("2d");
  const img = octx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    // Flip vertically so row 0 (bottom z/y) renders at bottom
    const srcRow = grid[rows - 1 - r];
    for (let c = 0; c < cols; c++) {
      const [R, G, B] = colorFn(srcRow[c]);
      const p = (r * cols + c) * 4;
      img.data[p] = R;
      img.data[p + 1] = G;
      img.data[p + 2] = B;
      img.data[p + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}
