"""
Export 4-Port Touchstone S-Parameter File (.s4p)
================================================
Generates the industry-standard Touchstone S-parameter dataset
(data/clements_mesh_4x4.s4p) from the compiled optical layer and
hardware database without requiring a Lumerical license.
"""

import numpy as np

try:
    from src.paths import DATA_DIR
    from src.step5_interconnect_circuit import simulate_optical_circuit, load_hardware_and_layer
except ImportError:
    from paths import DATA_DIR
    from step5_interconnect_circuit import simulate_optical_circuit, load_hardware_and_layer


def export_touchstone():
    print("Generating 4-Port Touchstone S-parameter file (.s4p)...")
    hw_db, compiled_layer = load_hardware_and_layer()
    wavelengths, S_matrix_lambda, _ = simulate_optical_circuit(hw_db, compiled_layer)

    freqs_Hz = 3e8 / wavelengths
    sort_idx = np.argsort(freqs_Hz)
    freqs_sorted = freqs_Hz[sort_idx]
    S_sorted = S_matrix_lambda[sort_idx]

    s4p_path = DATA_DIR / "clements_mesh_4x4.s4p"
    with open(s4p_path, "w") as f:
        f.write("! 4-Channel Clements Photonic Neural Network Unitary Mesh\n")
        f.write("! Platform: 220nm SOI Silicon Photonics, Center Wavelength: 1550 nm\n")
        f.write("! Format: Frequency (Hz), S-parameters: Magnitude / Angle (Degrees)\n")
        f.write("# HZ S MA R 50\n")

        for f_val, S_mat in zip(freqs_sorted, S_sorted):
            f.write(f"{f_val:.6e} ")
            for i in range(4):
                if i > 0:
                    f.write("                 ")
                for j in range(4):
                    val = S_mat[i, j]
                    mag = np.abs(val)
                    ang = np.degrees(np.angle(val))
                    f.write(f" {mag:.6f} {ang:.2f}")
                f.write("\n")

    print(f"[OK] Touchstone file generated: {s4p_path}")


if __name__ == "__main__":
    export_touchstone()
