/**
 * Client-Side Clements Unitary Mesh Compiler & Optical Circuit Simulator
 * Faithfully ports step2_clements_compiler.py and step5_interconnect_circuit.py
 * to pure ES6 JavaScript for real-time in-browser photonic compilation.
 */

export function c(re, im = 0) {
  return { re, im };
}
export function cAdd(a, b) {
  return { re: a.re + b.re, im: a.im + b.im };
}
export function cSub(a, b) {
  return { re: a.re - b.re, im: a.im - b.im };
}
export function cMul(a, b) {
  return {
    re: a.re * b.re - a.im * b.im,
    im: a.re * b.im + a.im * b.re,
  };
}
export function cConj(a) {
  return { re: a.re, im: -a.im };
}
export function cAbs(a) {
  return Math.hypot(a.re, a.im);
}
export function cAbs2(a) {
  return a.re * a.re + a.im * a.im;
}
export function cArg(a) {
  return Math.atan2(a.im, a.re);
}
export function cExp(theta) {
  return { re: Math.cos(theta), im: Math.sin(theta) };
}

export function matMul(A, B) {
  const m = A.length;
  const n = B[0].length;
  const kLen = B.length;
  const C = Array.from({ length: m }, () =>
    Array.from({ length: n }, () => c(0, 0))
  );
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < kLen; k++) {
      const aik = A[i][k];
      if (aik.re === 0 && aik.im === 0) continue;
      for (let j = 0; j < n; j++) {
        const bkj = B[k][j];
        C[i][j].re += aik.re * bkj.re - aik.im * bkj.im;
        C[i][j].im += aik.re * bkj.im + aik.im * bkj.re;
      }
    }
  }
  return C;
}

export function matConjTranspose(A) {
  const m = A.length;
  const n = A[0].length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: m }, (__, j) => cConj(A[j][i]))
  );
}

/**
 * Real 4x4 SVD via one-sided Jacobi orthogonalization: W = U * diag(S) * V^T
 * Returns complex U, real S[], complex Vh (V^H).
 */
export function svdReal(W_real) {
  const N = W_real.length;
  // Copy W into A (columns will become U * S)
  const A = W_real.map((row) => row.slice());
  const V = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (__, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < 40; sweep++) {
    let converged = true;
    for (let p = 0; p < N - 1; p++) {
      for (let q = p + 1; q < N; q++) {
        let alpha = 0,
          beta = 0,
          gamma = 0;
        for (let i = 0; i < N; i++) {
          alpha += A[i][p] * A[i][p];
          beta += A[i][q] * A[i][q];
          gamma += A[i][p] * A[i][q];
        }
        if (Math.abs(gamma) > 1e-13 * Math.sqrt(alpha * beta + 1e-30)) {
          converged = false;
          const zeta = (beta - alpha) / (2 * gamma);
          const t =
            (zeta >= 0 ? 1 : -1) /
            (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
          const cs = 1 / Math.sqrt(1 + t * t);
          const sn = cs * t;

          for (let i = 0; i < N; i++) {
            const ap = A[i][p],
              aq = A[i][q];
            A[i][p] = cs * ap - sn * aq;
            A[i][q] = sn * ap + cs * aq;

            const vp = V[i][p],
              vq = V[i][q];
            V[i][p] = cs * vp - sn * vq;
            V[i][q] = sn * vp + cs * vq;
          }
        }
      }
    }
    if (converged) break;
  }

  const S = new Array(N);
  const U = Array.from({ length: N }, () => new Array(N));
  for (let j = 0; j < N; j++) {
    let norm = 0;
    for (let i = 0; i < N; i++) norm += A[i][j] * A[i][j];
    norm = Math.sqrt(norm);
    S[j] = norm;
    for (let i = 0; i < N; i++) {
      U[i][j] = norm > 1e-12 ? A[i][j] / norm : i === j ? 1 : 0;
    }
  }

  // Sort singular values descending
  const order = Array.from({ length: N }, (_, i) => i).sort(
    (a, b) => S[b] - S[a]
  );
  const S_sorted = order.map((k) => S[k]);
  const U_c = Array.from({ length: N }, (_, i) =>
    order.map((k) => c(U[i][k], 0))
  );
  // Vh[row][col] = V[col][order[row]]
  const Vh_c = order.map((k) =>
    Array.from({ length: N }, (_, col) => c(V[col][k], 0))
  );

  return { U: U_c, S: S_sorted, Vh: Vh_c };
}

/**
 * Clements rectangular MZI decomposition (Optica 2016)
 * Matches src/step2_clements_compiler.py
 */
export function clementsDecompose(U) {
  const N = U.length;
  const U_curr = U.map((row) => row.map((v) => ({ ...v })));
  const mziList = [];
  const twoPi = 2 * Math.PI;

  for (let i = 0; i < N - 1; i++) {
    if (i % 2 === 0) {
      for (let j = 0; j <= i; j++) {
        const col = j;
        const row = N - 1 - i + j;
        const m = row - 1;
        const n = row;

        const u1 = U_curr[m][col];
        const u2 = U_curr[n][col];
        let theta = 0,
          phi = 0;
        if (cAbs(u2) >= 1e-12) {
          theta = 2 * Math.atan2(cAbs(u2), cAbs(u1));
          phi = cArg(u1) - cArg(u2);
        }

        const ct = Math.cos(theta / 2);
        const st = Math.sin(theta / 2);
        const emj = cExp(-phi);
        const T_inv = [
          [cMul(emj, c(ct, 0)), c(st, 0)],
          [cMul(emj, c(-st, 0)), c(ct, 0)],
        ];

        for (let k = 0; k < N; k++) {
          const rm = U_curr[m][k],
            rn = U_curr[n][k];
          U_curr[m][k] = cAdd(cMul(T_inv[0][0], rm), cMul(T_inv[0][1], rn));
          U_curr[n][k] = cAdd(cMul(T_inv[1][0], rm), cMul(T_inv[1][1], rn));
        }

        mziList.push({
          layer: i + 1,
          channel_m: m,
          channel_n: n,
          theta_rad: ((theta % twoPi) + twoPi) % twoPi,
          phi_rad: ((phi % twoPi) + twoPi) % twoPi,
        });
      }
    } else {
      for (let j = 0; j <= i; j++) {
        const col = N - 1 - i + j;
        const row = j;
        const m = col - 1;
        const n = col;

        const u1 = U_curr[row][m];
        const u2 = U_curr[row][n];
        let theta = Math.PI,
          phi = 0;
        if (cAbs(u1) >= 1e-12) {
          theta = 2 * Math.atan2(cAbs(u1), cAbs(u2));
          phi = cArg(u2) - cArg(u1);
        }

        const ct = Math.cos(theta / 2);
        const st = Math.sin(theta / 2);
        const ejp = cExp(phi);
        const T = [
          [cMul(ejp, c(ct, 0)), c(-st, 0)],
          [cMul(ejp, c(st, 0)), c(ct, 0)],
        ];

        for (let k = 0; k < N; k++) {
          const cm = U_curr[k][m],
            cn = U_curr[k][n];
          U_curr[k][m] = cAdd(cMul(cm, T[0][0]), cMul(cn, T[1][0]));
          U_curr[k][n] = cAdd(cMul(cm, T[0][1]), cMul(cn, T[1][1]));
        }

        mziList.push({
          layer: i + 1,
          channel_m: m,
          channel_n: n,
          theta_rad: ((theta % twoPi) + twoPi) % twoPi,
          phi_rad: ((phi % twoPi) + twoPi) % twoPi,
        });
      }
    }
  }

  const diagPhases = Array.from(
    { length: N },
    (_, i) => ((cArg(U_curr[i][i]) % twoPi) + twoPi) % twoPi
  );
  return { mziList, diagPhases };
}

/**
 * Compile a 4x4 real weight matrix W into MZI phases, heater voltages,
 * temperatures, and VOA attenuations.
 */
export function compileWeightMatrix(W_real, hardwareDb) {
  const { U, S, Vh } = svdReal(W_real);
  const { mziList: mzi_U } = clementsDecompose(U);
  const { mziList: mzi_V } = clementsDecompose(matConjTranspose(Vh));

  const ps = hardwareDb?.phase_shifter || {
    delta_T_pi_K: 41.7,
    heater_resistance_ohms: 100.0,
    tuning_efficiency_mW_per_pi: 20.0,
  };
  const dT_pi = ps.delta_T_pi_K;
  const R = ps.heater_resistance_ohms;
  const mW_pi = ps.tuning_efficiency_mW_per_pi;

  const annotate = (list) =>
    list.map((m) => {
      const pTh = (m.theta_rad / Math.PI) * mW_pi * 1e-3;
      const pPh = (m.phi_rad / Math.PI) * mW_pi * 1e-3;
      return {
        ...m,
        heater_theta_delta_T_C: Number(((m.theta_rad / Math.PI) * dT_pi).toFixed(2)),
        heater_phi_delta_T_C: Number(((m.phi_rad / Math.PI) * dT_pi).toFixed(2)),
        heater_theta_voltage_V: Number(Math.sqrt(pTh * R).toFixed(3)),
        heater_phi_voltage_V: Number(Math.sqrt(pPh * R).toFixed(3)),
        power_mW: Number(((pTh + pPh) * 1e3).toFixed(2)),
      };
    });

  // Reconstruction check: ||W - U * diag(S) * Vh||_F
  let reconErr = 0;
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      let sum = c(0, 0);
      for (let k = 0; k < 4; k++) {
        sum = cAdd(sum, cMul(cMul(U[i][k], c(S[k], 0)), Vh[k][j]));
      }
      reconErr += (W_real[i][j] - sum.re) ** 2 + sum.im ** 2;
    }
  }

  return {
    U,
    S,
    Vh,
    singular_values_sigma: S.map((s) => Number(s.toFixed(4))),
    optical_attenuations_dB: S.map((s) =>
      Number((-20 * Math.log10(Math.max(s, 1e-6))).toFixed(2))
    ),
    mzi_mesh_U: annotate(mzi_U),
    mzi_mesh_V_dagger: annotate(mzi_V),
    reconstruction_rmse: Math.sqrt(reconErr / 16),
  };
}

/**
 * Propagate 4-channel complex input state through a Clements mesh.
 * Returns final state and per-stage channel power snapshots.
 */
export function propagateClementsMesh(inputReal, mziList, wavelengthNm = 1550) {
  const lambda0 = 1550;
  const L_coupler = 34.73e-6;
  const kappa0 = Math.PI / (4 * L_coupler);
  const kappa = kappa0 * (1 + 1.25 * ((wavelengthNm - lambda0) / lambda0));
  const tc = kappa * L_coupler;
  const cc = Math.cos(tc);
  const sc = Math.sin(tc);
  const C = [
    [c(cc, 0), c(0, -sc)],
    [c(0, -sc), c(cc, 0)],
  ];

  let state = inputReal.map((v) => c(v, 0));
  const stages = [state.map((x) => cAbs2(x))];

  for (const mzi of mziList) {
    const th = mzi.theta_rad * (lambda0 / wavelengthNm);
    const ph = mzi.phi_rad * (lambda0 / wavelengthNm);
    const P_int = [
      [cExp(th), c(0, 0)],
      [c(0, 0), c(1, 0)],
    ];
    const P_ext = [
      [cExp(ph), c(0, 0)],
      [c(0, 0), c(1, 0)],
    ];
    const MZI = matMul(P_ext, matMul(C, matMul(P_int, C)));
    const m = mzi.channel_m;
    const n = mzi.channel_n;
    const sm = state[m],
      sn = state[n];
    const next = state.map((x) => ({ ...x }));
    next[m] = cAdd(cMul(MZI[0][0], sm), cMul(MZI[0][1], sn));
    next[n] = cAdd(cMul(MZI[1][0], sm), cMul(MZI[1][1], sn));
    state = next;
    stages.push(state.map((x) => cAbs2(x)));
  }

  return { state, stages };
}
