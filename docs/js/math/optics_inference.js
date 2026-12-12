/**
 * Client-Side All-Optical MNIST Neural Network Inference Engine
 * Runs PCA projection + ScalablePhotonicNeuralNetwork (U -> Sigma -> V)
 * in the browser for N=4 (4-class) and N=16 (10-class, 120 MZIs).
 */

import {
  generateClementsLayout,
  computeThermalMatrix,
  invertMatrix,
  matVecMul,
} from "./thermal.js";

const thermalCache = new Map();

function getThermalContext(N, pitchY = 50.0) {
  const key = `${N}:${pitchY}`;
  if (!thermalCache.has(key)) {
    const layout = generateClementsLayout(N, pitchY, 100.0);
    const { H } = computeThermalMatrix(layout, 41.5);
    const H_inv = invertMatrix(H);
    thermalCache.set(key, { layout, H, H_inv });
  }
  return thermalCache.get(key);
}

function pseudoRandomNormal(seed) {
  // Deterministic Box-Muller from integer seed for reproducible jitter demo
  let s = seed | 0;
  const next = () => {
    s = (s * 1664525 + 1013904223) | 0;
    return ((s >>> 0) + 0.5) / 4294967296;
  };
  const u1 = Math.max(1e-7, next());
  const u2 = next();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Project 784-length [0..1] image via PCA components and L2-normalize.
 */
export function projectPCA(pixels784, pca) {
  const N = pca.components.length;
  const out = new Float64Array(N);
  let normSq = 0;
  for (let k = 0; k < N; k++) {
    const comp = pca.components[k];
    let dot = 0;
    for (let i = 0; i < 784; i++) {
      dot += (pixels784[i] - pca.mean[i]) * comp[i];
    }
    out[k] = dot;
    normSq += dot * dot;
  }
  const norm = Math.sqrt(normSq) + 1e-8;
  for (let k = 0; k < N; k++) out[k] /= norm;
  return out;
}

function forwardMesh(xRe, xIm, N, layout, thetas, phis, couplerErr = 0) {
  const curRe = Float64Array.from(xRe);
  const curIm = Float64Array.from(xIm);

  for (let layerIdx = 0; layerIdx < N; layerIdx++) {
    const nextRe = Float64Array.from(curRe);
    const nextIm = Float64Array.from(curIm);
    for (const item of layout) {
      if (item.layer !== layerIdx) continue;
      const mId = item.id;
      const [p0, p1] = item.pair;
      const th = thetas[mId];
      const ph = phis[mId];
      const ct = Math.cos(th / 2);
      const st = Math.sin(th / 2);
      const cph = Math.cos(ph);
      const sph = Math.sin(ph);

      // T_MZI = [[e^{j phi}*ct, -e^{j phi}*st], [st, ct]]
      const t00r = cph * ct,
        t00i = sph * ct;
      const t01r = -cph * st,
        t01i = -sph * st;
      const t10r = st,
        t11r = ct;

      const a0r = curRe[p0],
        a0i = curIm[p0];
      const a1r = curRe[p1],
        a1i = curIm[p1];

      nextRe[p0] = t00r * a0r - t00i * a0i + (t01r * a1r - t01i * a1i);
      nextIm[p0] = t00r * a0i + t00i * a0r + (t01r * a1i + t01i * a1r);
      nextRe[p1] = t10r * a0r + t11r * a1r;
      nextIm[p1] = t10r * a0i + t11r * a1i;
    }
    for (let k = 0; k < N; k++) {
      curRe[k] = nextRe[k];
      curIm[k] = nextIm[k];
    }
  }
  return [curRe, curIm];
}

/**
 * Evaluate optical MNIST classification across all 4 hardware deployment modes.
 */
export function runOpticalMnistInference(
  xOptical,
  N,
  numClasses,
  weightsIdeal,
  weightsTcat,
  noiseStd = 0.035,
  pitchY = 50.0
) {
  const { layout, H, H_inv } = getThermalContext(N, pitchY);

  const evalMode = (wSet, mode) => {
    const M = layout.length;
    const getEff = (rawThetas, rawPhis, seedOffset) => {
      let effTh;
      if (mode === "ideal") {
        effTh = Float64Array.from(rawThetas);
      } else if (mode === "unaware" || mode === "tcat") {
        effTh = matVecMul(H, rawThetas);
      } else {
        // ITD: H * (H^-1 * theta)
        const comp = matVecMul(H_inv, rawThetas);
        effTh = matVecMul(H, comp);
      }
      const effPh = Float64Array.from(rawPhis);
      if (noiseStd > 0 && mode !== "ideal") {
        for (let i = 0; i < M; i++) {
          effTh[i] += pseudoRandomNormal(i * 31 + seedOffset) * noiseStd;
          effPh[i] += pseudoRandomNormal(i * 37 + seedOffset + 7) * noiseStd;
        }
      }
      return [effTh, effPh];
    };

    const [uTh, uPh] = getEff(wSet.U_theta, wSet.U_phi, 101);
    const [vTh, vPh] = getEff(wSet.V_theta, wSet.V_phi, 503);

    const zeroIm = new Float64Array(N);
    const [e1r, e1i] = forwardMesh(xOptical, zeroIm, N, layout, uTh, uPh);
    for (let k = 0; k < N; k++) {
      e1r[k] *= wSet.sigma[k];
      e1i[k] *= wSet.sigma[k];
    }
    const [e3r, e3i] = forwardMesh(e1r, e1i, N, layout, vTh, vPh);

    const intensities = [];
    const scale = N === 4 ? 3.0 : 5.0;
    const logits = [];
    for (let c = 0; c < numClasses; c++) {
      const p = e3r[c] * e3r[c] + e3i[c] * e3i[c];
      intensities.push(p);
      logits.push(Math.log(p + 1e-8) * scale);
    }
    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sumE = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumE);
    const pred = probs.indexOf(Math.max(...probs));

    return { intensities, probs, pred };
  };

  return {
    ideal: evalMode(weightsIdeal, "ideal"),
    unaware: evalMode(weightsIdeal, "unaware"),
    itd: evalMode(weightsIdeal, "itd"),
    tcat: evalMode(weightsTcat, "tcat"),
  };
}
