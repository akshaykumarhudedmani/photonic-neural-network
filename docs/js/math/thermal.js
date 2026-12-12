/**
 * Client-Side 2D Helmholtz Thermal Crosstalk & Gershgorin Stability Engine
 * Faithfully ports step7_thermal_crosstalk_mitigation.py to ES6 JavaScript.
 */

/**
 * Modified Bessel function of the second kind K_0(x) for x > 0
 * Polynomial approximation (Abramowitz & Stegun 9.8.5 / 9.8.6), error < 1e-7.
 */
export function besselK0(x) {
  if (x <= 0) return 1e6;
  if (x <= 2.0) {
    const y = (x * x) / 4.0;
    const t = x / 3.75;
    const t2 = t * t;
    const i0 =
      1.0 +
      t2 *
        (3.5156229 +
          t2 *
            (3.0899424 +
              t2 *
                (1.2067492 +
                  t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))));
    return (
      -Math.log(x / 2.0) * i0 +
      (-0.57721566 +
        y *
          (0.4227842 +
            y *
              (0.23069756 +
                y *
                  (0.0348859 +
                    y * (0.00262698 + y * (0.0001075 + y * 0.0000074))))))
    );
  }
  const y = 2.0 / x;
  return (
    (Math.exp(-x) / Math.sqrt(x)) *
    (1.25331414 +
      y *
        (-0.07832358 +
          y *
            (0.02189568 +
              y *
                (-0.01062446 +
                  y *
                    (0.00587872 + y * (-0.0025154 + y * 0.00053208))))))
  );
}

/**
 * Generates physical (x, y) coordinates on silicon die for N x N Clements mesh.
 * Default stage pitch dx = 100 um, waveguide track pitch dy = 50 um.
 */
export function generateClementsLayout(N, pitchY = 50.0, pitchX = 100.0) {
  const layout = [];
  let id = 0;
  for (let layer = 0; layer < N; layer++) {
    const pairs = [];
    if (layer % 2 === 0) {
      for (let k = 0; k < Math.floor(N / 2); k++) pairs.push([2 * k, 2 * k + 1]);
    } else {
      for (let k = 0; k < Math.floor((N - 1) / 2); k++)
        pairs.push([2 * k + 1, 2 * k + 2]);
    }
    for (const pair of pairs) {
      layout.push({
        id: id++,
        layer,
        pair,
        x: layer * pitchX,
        y: pair[0] * pitchY,
      });
    }
  }
  return layout;
}

/**
 * Computes M x M thermal coupling matrix H using calibrated 2D Helmholtz kernel.
 */
export function computeThermalMatrix(layout, L_th = 41.5) {
  const M = layout.length;
  const k0_50 = besselK0(50.0 / L_th);
  const H = Array.from({ length: M }, () => new Float64Array(M));

  let maxOffDiagSum = 0;
  for (let i = 0; i < M; i++) {
    let rowOffSum = 0;
    for (let j = 0; j < M; j++) {
      if (i === j) {
        H[i][j] = 1.0;
      } else {
        const dx = layout[i].x - layout[j].x;
        const dy = layout[i].y - layout[j].y;
        const r = Math.hypot(dx, dy);
        const val = 0.234 * (besselK0(r / L_th) / k0_50);
        H[i][j] = val;
        rowOffSum += Math.abs(val);
      }
    }
    if (rowOffSum > maxOffDiagSum) maxOffDiagSum = rowOffSum;
  }

  return { H, maxOffDiagSum };
}

/**
 * Gauss-Jordan inversion of symmetric M x M matrix H.
 */
export function invertMatrix(H) {
  const M = H.length;
  const A = H.map((row) => Float64Array.from(row));
  const inv = Array.from({ length: M }, (_, i) => {
    const r = new Float64Array(M);
    r[i] = 1.0;
    return r;
  });

  for (let col = 0; col < M; col++) {
    let pivot = col;
    let maxVal = Math.abs(A[col][col]);
    for (let row = col + 1; row < M; row++) {
      if (Math.abs(A[row][col]) > maxVal) {
        maxVal = Math.abs(A[row][col]);
        pivot = row;
      }
    }
    if (pivot !== col) {
      [A[col], A[pivot]] = [A[pivot], A[col]];
      [inv[col], inv[pivot]] = [inv[pivot], inv[col]];
    }
    const diag = A[col][col];
    for (let j = 0; j < M; j++) {
      A[col][j] /= diag;
      inv[col][j] /= diag;
    }
    for (let row = 0; row < M; row++) {
      if (row === col) continue;
      const factor = A[row][col];
      if (factor === 0) continue;
      for (let j = 0; j < M; j++) {
        A[row][j] -= factor * A[col][j];
        inv[row][j] -= factor * inv[col][j];
      }
    }
  }
  return inv;
}

/**
 * Estimate 2-norm condition number kappa(H) = lambda_max / lambda_min
 * using power iteration on H and H^-1 (H is symmetric positive-definite).
 */
export function estimateConditionNumber(H, H_inv) {
  const M = H.length;
  const powerMax = (mat) => {
    let v = new Float64Array(M).fill(1 / Math.sqrt(M));
    let lambda = 1;
    for (let it = 0; it < 25; it++) {
      const w = new Float64Array(M);
      let norm = 0;
      for (let i = 0; i < M; i++) {
        let s = 0;
        const row = mat[i];
        for (let j = 0; j < M; j++) s += row[j] * v[j];
        w[i] = s;
        norm += s * s;
      }
      norm = Math.sqrt(norm) || 1;
      lambda = norm;
      for (let i = 0; i < M; i++) v[i] = w[i] / norm;
    }
    return lambda;
  };
  const lMax = powerMax(H);
  const lMinInv = powerMax(H_inv);
  return lMax * lMinInv;
}

export function matVecMul(M_mat, vec) {
  const n = M_mat.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = M_mat[i];
    for (let j = 0; j < n; j++) s += row[j] * vec[j];
    out[i] = s;
  }
  return out;
}

/**
 * Evaluate continuous 2D die temperature field T(x, y) across all M micro-heaters.
 * Returns normalized 2D array [ny][nx].
 */
export function evaluateDieTemperatureGrid(
  layout,
  drivePowers,
  L_th = 41.5,
  nx = 96,
  ny = 54
) {
  let maxX = 100,
    maxY = 100;
  for (const m of layout) {
    if (m.x > maxX) maxX = m.x;
    if (m.y > maxY) maxY = m.y;
  }
  const pad = 70;
  const xMin = -pad,
    xMax = maxX + pad;
  const yMin = -pad,
    yMax = maxY + pad;
  const k0_50 = besselK0(50.0 / L_th);

  const grid = Array.from({ length: ny }, () => new Float32Array(nx));
  let maxT = 1e-6;

  for (let iy = 0; iy < ny; iy++) {
    const y = yMin + (iy / (ny - 1)) * (yMax - yMin);
    for (let ix = 0; ix < nx; ix++) {
      const x = xMin + (ix / (nx - 1)) * (xMax - xMin);
      let temp = 0;
      for (let m = 0; m < layout.length; m++) {
        const dx = x - layout[m].x;
        const dy = y - layout[m].y;
        const r = Math.max(Math.hypot(dx, dy), 6.0);
        const kernel = r <= 6.0 ? 1.0 : 0.234 * (besselK0(r / L_th) / k0_50);
        temp += Math.max(0, drivePowers[m]) * Math.min(1.0, kernel);
      }
      grid[iy][ix] = temp;
      if (temp > maxT) maxT = temp;
    }
  }

  return { grid, maxT, xMin, xMax, yMin, yMax };
}
