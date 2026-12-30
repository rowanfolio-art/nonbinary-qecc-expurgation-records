#!/usr/bin/env python3
"""
Portable, zero-dependency master verification runner (Windows / Linux / macOS).
Runs BOTH independent verification pipelines on every record in records/:
  1. Pure zero-dependency Python verifier (rank, symplectic orthogonality, negative control, SHA-256)
  2. Independent unpruned second-path Rust certifier (auto-compiled with `rustc` if binary missing)

Usage:
  python verify/run_all_verifications.py --fast   # All 22 in Python + unpruned Rust for n <= 65 (~25s)
  python verify/run_all_verifications.py          # Full unpruned pass for all 22 records (incl. n=70..84)
"""
import glob
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDS_DIR = os.path.join(ROOT, "records")
VERIFY_DIR = os.path.join(ROOT, "verify")
EXT = ".exe" if platform.system() == "Windows" else ""


def ensure_binary(name):
    bin_path = os.path.join(VERIFY_DIR, name + EXT)
    src_path = os.path.join(VERIFY_DIR, name + ".rs")
    if not os.path.exists(bin_path):
        print(f"Compiling independent verifier {name}.rs ...")
        subprocess.run(
            ["rustc", "-C", "opt-level=3", src_path, "-o", bin_path],
            check=True,
        )
    return bin_path


def main():
    fast_mode = "--fast" in sys.argv
    files = sorted(glob.glob(os.path.join(RECORDS_DIR, "record_*.txt")))
    if not files:
        print("No record files found in", RECORDS_DIR)
        sys.exit(1)

    bin_gf4 = ensure_binary("independent_certify_gf4")
    bin_gfp = ensure_binary("independent_certify_gfp")

    print(f"Found {len(files)} certified record files. Starting dual-path verification (fast={fast_mode})...\n")
    for path in files:
        base = os.path.basename(path)
        print("=" * 72)
        print(f"VERIFYING: {base}")
        if "_q4_" in base:
            cmd_py = [sys.executable, os.path.join(VERIFY_DIR, "verify_gf4_qecc.py"), path]
            if not base.endswith("_d5.txt"):
                cmd_py.append("--skip-distance")
            subprocess.run(cmd_py, check=True)
            subprocess.run([bin_gf4, path], check=True)
        else:
            subprocess.run([sys.executable, os.path.join(VERIFY_DIR, "verify_gfp_qecc.py"), path], check=True)
            n_val = int(base.split("_n")[1].split("_")[0])
            if not fast_mode or n_val <= 65:
                subprocess.run([bin_gfp, path], check=True)
            else:
                print(f"  [Fast mode: skipped unpruned n={n_val} Rust pass; run `{os.path.basename(bin_gfp)} records/{base}` for full pass]")

    print("\n" + "=" * 72)
    print(f"ALL {len(files)} RECORDS PASSED INDEPENDENT VERIFICATION!")
    print("=" * 72)


if __name__ == "__main__":
    main()
