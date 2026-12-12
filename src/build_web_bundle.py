"""
Build Web Asset Bundles for docs/ (GitHub Pages Static Workbench)
=================================================================
Exports real Lumerical FDE tensors (.npz), Touchstone S-parameters (.s4p),
CSV sweeps, 2D Scipy Sparse LU thermal PDE field, and trained optical MNIST
weights/samples into compact JSON bundles under docs/assets/data/.
"""

import csv
import json
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from torchvision import datasets

try:
    from src.paths import DATA_DIR, FIGURES_DIR, MNIST_DIR, ROOT_DIR
    from src.step7_thermal_crosstalk_mitigation import (
        ScalablePhotonicNeuralNetwork,
        solve_2d_pde_heat_diffusion,
        generate_clements_layout,
        compute_thermal_matrix_for_mesh,
    )
except ImportError:
    from paths import DATA_DIR, FIGURES_DIR, MNIST_DIR, ROOT_DIR
    from step7_thermal_crosstalk_mitigation import (
        ScalablePhotonicNeuralNetwork,
        solve_2d_pde_heat_diffusion,
        generate_clements_layout,
        compute_thermal_matrix_for_mesh,
    )

DOCS_DIR = ROOT_DIR / "docs"
WEB_DATA_DIR = DOCS_DIR / "assets" / "data"
WEB_FIG_DIR = DOCS_DIR / "assets" / "figures"

WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
WEB_FIG_DIR.mkdir(parents=True, exist_ok=True)


def export_fde_and_sweeps():
    print("[1/5] Exporting Lumerical FDE fields & parametric sweeps...")
    wg = np.load(DATA_DIR / "raw_fde_waveguide_fields.npz")
    cp = np.load(DATA_DIR / "raw_coupler_supermode_fields.npz")

    y_wg = wg["y"].squeeze() * 1e6
    z_wg = wg["z"].squeeze() * 1e6
    E_wg = wg["E"].squeeze()  # (51, 51, 3)
    H_wg = wg["H"].squeeze()  # (51, 51, 3)

    # Transpose so rows=z (vertical), cols=y (horizontal) for 2D canvas rendering
    I_E = np.sum(np.abs(E_wg) ** 2, axis=-1).T
    I_H = np.sum(np.abs(H_wg) ** 2, axis=-1).T
    Ey_real = np.real(E_wg[:, :, 1]).T

    I_E = I_E / (np.max(I_E) + 1e-12)
    I_H = I_H / (np.max(I_H) + 1e-12)
    Ey_real = Ey_real / (np.max(np.abs(Ey_real)) + 1e-12)

    y_cp = cp["y"].squeeze() * 1e6
    z_cp = cp["z"].squeeze() * 1e6
    E_even = cp["E_even"].squeeze()
    E_odd = cp["E_odd"].squeeze()
    I_even = np.sum(np.abs(E_even) ** 2, axis=-1).T
    I_odd = np.sum(np.abs(E_odd) ** 2, axis=-1).T
    I_even = I_even / (np.max(I_even) + 1e-12)
    I_odd = I_odd / (np.max(I_odd) + 1e-12)

    # Parse waveguide_dispersion_sweep.csv (multi-section CSV: f,neff... then f_vg,vg then f_D,D)
    disp_rows = []
    with open(DATA_DIR / "waveguide_dispersion_sweep.csv", "r") as f:
        lines = [ln.strip() for ln in f.readlines()]
    section = 0
    for ln in lines:
        if not ln:
            section += 1
            continue
        if ln.startswith("f"):
            continue
        parts = [float(x) for x in ln.split(",")]
        if section == 0 and len(parts) >= 7:
            freq_hz = parts[0]
            wl_nm = (2.99792458e8 / freq_hz) * 1e9
            disp_rows.append({
                "freq_thz": round(freq_hz / 1e12, 3),
                "wavelength_nm": round(wl_nm, 2),
                "neff": round(parts[1], 6),
                "beta": round(parts[4], 1),
                "overlap": round(parts[6], 6),
            })

    with open(DATA_DIR / "coupler_gap_sweep.csv", "r") as f:
        gap_rows = [
            {k: float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]

    payload = {
        "waveguide": {
            "neff": round(float(wg["neff"]), 5),
            "y_um": np.round(y_wg, 4).tolist(),
            "z_um": np.round(z_wg, 4).tolist(),
            "I_E": np.round(I_E, 4).tolist(),
            "I_H": np.round(I_H, 4).tolist(),
            "Ey_real": np.round(Ey_real, 4).tolist(),
        },
        "coupler": {
            "neff_even": round(float(cp["neff_even"]), 5),
            "neff_odd": round(float(cp["neff_odd"]), 5),
            "y_um": np.round(y_cp, 4).tolist(),
            "z_um": np.round(z_cp, 4).tolist(),
            "I_even": np.round(I_even, 4).tolist(),
            "I_odd": np.round(I_odd, 4).tolist(),
        },
        "dispersion_csv": sorted(disp_rows, key=lambda r: r["wavelength_nm"]),
        "coupler_gap_csv": gap_rows,
    }
    with open(WEB_DATA_DIR / "fde_fields.json", "w") as f:
        json.dump(payload, f)


def export_sparams_spectrum():
    print("[2/5] Exporting Touchstone S-parameter spectrum (.s4p)...")
    with open(DATA_DIR / "clements_mesh_4x4.s4p", "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("!") and not ln.startswith("#")]

    # 4 lines per frequency point (4x4 matrix)
    records = []
    for idx in range(0, len(lines), 4):
        if idx + 3 >= len(lines):
            break
        row0 = lines[idx].split()
        freq_hz = float(row0[0])
        wl_nm = (3e8 / freq_hz) * 1e9
        vals = [float(x) for x in row0[1:]]
        for r in range(1, 4):
            vals.extend(float(x) for x in lines[idx + r].split())
        # 16 complex pairs (mag, angle_deg)
        mag_sq = []
        S_complex = np.zeros((4, 4), dtype=complex)
        for k in range(16):
            mag = vals[2 * k]
            ang_rad = np.radians(vals[2 * k + 1])
            i, j = divmod(k, 4)
            S_complex[i, j] = mag * np.exp(1j * ang_rad)
            mag_sq.append(round(mag * mag, 5))
        records.append({
            "wavelength_nm": round(wl_nm, 2),
            "S_complex": S_complex,
            "power_flat": mag_sq,
        })

    records.sort(key=lambda r: r["wavelength_nm"])
    mid = len(records) // 2
    S_nom = records[mid]["S_complex"]

    out = []
    for rec in records[::2]:  # 150 points across 1500-1600 nm (lightweight & smooth)
        fid = min(float(np.abs(np.trace(S_nom.conj().T @ rec["S_complex"])) / 4.0), 1.0)
        out.append({
            "wavelength_nm": rec["wavelength_nm"],
            "fidelity": round(fid, 5),
            "power_4x4": [rec["power_flat"][i * 4 : (i + 1) * 4] for i in range(4)],
        })

    with open(WEB_DATA_DIR / "sparams_spectrum.json", "w") as f:
        json.dump({"nominal_wl_nm": records[mid]["wavelength_nm"], "points": out}, f)


def export_pde_thermal_map():
    print("[3/5] Solving & exporting 2D Scipy Sparse LU PDE thermal map...")
    pde = solve_2d_pde_heat_diffusion()
    # Downsample 241x161 by stride 2 -> 121x81 (~9.8k floats)
    T_sub = pde["T_map"][::2, ::2].T  # shape (81, 121): rows=y, cols=x
    T_norm = T_sub / (np.max(T_sub) + 1e-12)

    scaling = {}
    for N_dim in [4, 8, 16]:
        layout = generate_clements_layout(N_dim)
        _, _, cond_val, err_val = compute_thermal_matrix_for_mesh(layout)
        scaling[str(N_dim)] = {
            "mzi_count": len(layout),
            "condition_number": round(cond_val, 3),
            "inversion_residual": err_val,
        }

    payload = {
        "x_um": np.round(pde["x_grid"][::2], 2).tolist(),
        "y_um": np.round(pde["y_grid"][::2], 2).tolist(),
        "T_norm": np.round(T_norm, 4).tolist(),
        "L_th_um": pde["L_th"],
        "r2_score": round(pde["r2_score"], 5),
        "validation": [
            {"pitch_um": float(p), "exp_pct": float(e), "pde_pct": round(float(s), 2)}
            for p, e, s in zip(pde["exp_pitches"], pde["exp_bleed"], pde["pde_bleed"])
        ],
        "scaling": scaling,
    }
    with open(WEB_DATA_DIR / "pde_thermal_map.json", "w") as f:
        json.dump(payload, f)


def _train_and_extract_net(X_tr, y_tr, N_dim, num_classes, epochs, lr, scale, mode):
    torch.manual_seed(42)
    net = ScalablePhotonicNeuralNetwork(N=N_dim, num_classes=num_classes)
    opt = optim.Adam(net.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    noise = 0.035 if mode == "tcat" else 0.0
    cerr = 0.02 if mode == "tcat" else 0.0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), 128):
            idx = perm[i : i + 128]
            opt.zero_grad()
            out = net(X_tr[idx], mode=mode, noise_std=noise, coupler_err=cerr)
            loss = crit(out * scale, y_tr[idx])
            loss.backward()
            opt.step()
    net.eval()
    return {
        "U_theta": [round(float(m.theta.item()), 5) for m in net.mesh_U.mzis],
        "U_phi": [round(float(m.phi.item()), 5) for m in net.mesh_U.mzis],
        "sigma": [round(float(s), 5) for s in torch.clamp(net.sigma, 0.05, 1.0).detach().tolist()],
        "V_theta": [round(float(m.theta.item()), 5) for m in net.mesh_V.mzis],
        "V_phi": [round(float(m.phi.item()), 5) for m in net.mesh_V.mzis],
    }


def export_mnist_demo():
    print("[4/5] Training & exporting interactive optical MNIST demo bundle...")
    torch.manual_seed(42)
    np.random.seed(42)
    download_needed = not (MNIST_DIR / "MNIST" / "raw" / "train-images-idx3-ubyte").exists()
    train_ds = datasets.MNIST(str(MNIST_DIR), train=True, download=download_needed)
    test_ds = datasets.MNIST(str(MNIST_DIR), train=False, download=download_needed)

    X_tr_full = train_ds.data.numpy().reshape(-1, 784) / 255.0
    y_tr_full = train_ds.targets.numpy()
    X_te_full = test_ds.data.numpy().reshape(-1, 784) / 255.0
    y_te_full = test_ds.targets.numpy()

    # N=4 (4 classes: 0..3)
    c4 = [0, 1, 2, 3]
    mask_tr4 = np.isin(y_tr_full, c4)
    pca4 = PCA(n_components=4, random_state=42)
    X_tr4_np = pca4.fit_transform(X_tr_full[mask_tr4][:3000])
    X_tr4 = torch.tensor(X_tr4_np / (np.linalg.norm(X_tr4_np, axis=1, keepdims=True) + 1e-8), dtype=torch.float32)
    y_tr4 = torch.tensor(y_tr_full[mask_tr4][:3000], dtype=torch.long)

    w4_ideal = _train_and_extract_net(X_tr4, y_tr4, 4, 4, epochs=30, lr=0.03, scale=3.0, mode="ideal")
    w4_tcat = _train_and_extract_net(X_tr4, y_tr4, 4, 4, epochs=30, lr=0.03, scale=3.0, mode="tcat")

    # N=16 (10 classes: 0..9)
    pca16 = PCA(n_components=16, random_state=42)
    X_tr16_np = pca16.fit_transform(X_tr_full[:2000])
    X_tr16 = torch.tensor(X_tr16_np / (np.linalg.norm(X_tr16_np, axis=1, keepdims=True) + 1e-8), dtype=torch.float32)
    y_tr16 = torch.tensor(y_tr_full[:2000], dtype=torch.long)

    w16_ideal = _train_and_extract_net(X_tr16, y_tr16, 16, 10, epochs=25, lr=0.05, scale=5.0, mode="ideal")
    w16_tcat = _train_and_extract_net(X_tr16, y_tr16, 16, 10, epochs=25, lr=0.05, scale=5.0, mode="tcat")

    # Pick 2 clean test samples per digit (0..9) -> 20 samples
    samples = []
    for digit in range(10):
        idxs = np.where(y_te_full == digit)[0][:2]
        for idx in idxs:
            samples.append({
                "label": int(digit),
                "pixels": np.round(X_te_full[idx], 3).tolist(),
            })

    payload = {
        "pca4": {
            "mean": np.round(pca4.mean_, 5).tolist(),
            "components": np.round(pca4.components_, 5).tolist(),
        },
        "pca16": {
            "mean": np.round(pca16.mean_, 5).tolist(),
            "components": np.round(pca16.components_, 5).tolist(),
        },
        "weights_n4": {"ideal": w4_ideal, "tcat": w4_tcat},
        "weights_n16": {"ideal": w16_ideal, "tcat": w16_tcat},
        "samples": samples,
    }
    with open(WEB_DATA_DIR / "mnist_demo.json", "w") as f:
        json.dump(payload, f)


def copy_static_assets():
    print("[5/5] Copying JSON telemetry, S4P, and publication figures to docs/assets/...")
    json_files = [
        "hardware_database.json",
        "compiled_optical_layer.json",
        "interconnect_sparams.json",
        "mnist_benchmark_results.json",
        "thermal_crosstalk_benchmark_results.json",
        "clements_mesh_4x4.s4p",
    ]
    for name in json_files:
        src = DATA_DIR / name
        if src.exists():
            shutil.copy2(src, WEB_DATA_DIR / name)

    for png in FIGURES_DIR.glob("*.png"):
        shutil.copy2(png, WEB_FIG_DIR / png.name)


if __name__ == "__main__":
    export_fde_and_sweeps()
    export_sparams_spectrum()
    export_pde_thermal_map()
    export_mnist_demo()
    copy_static_assets()
    print("[OK] All web bundles exported to docs/assets/")
