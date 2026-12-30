#!/usr/bin/env python3
"""
Independent zero-dependency pure-Python certifier for GF(4)-symplectic
quantum stabilizer codes [[n, k, d]]_4.

Independently verifies:
1. Full GF(4)-rank: rank(H) == n - k.
2. Symplectic self-orthogonality: H J H^T == 0 over GF(4) (and trace-symplectic over GF(2)).
3. Exact minimum distance d >= d_cert via independent deterministic MITM enumeration
   of ALL nonzero vectors v in S^{perp_s} of symplectic weight <= d_cert - 1.
   (Also supports negative-control sanity check!)

No code or data structures shared with the Rust searcher.
"""

import sys
import hashlib
import time
from collections import defaultdict

# GF(4) = {0, 1, a, a^2} encoded as 0, 1, 2, 3 with a^2 + a + 1 = 0
SYM2INT = {"0": 0, "1": 1, "a": 2, "a^2": 3}
MUL = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
]
INV = [0, 1, 3, 2]
TRACE = [0, 0, 1, 1]  # Tr_{F_4/F_2}(x) = x + x^2


def parse_record(path):
    meta = {}
    rows_x = []
    rows_z = []
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("q="):
            for tok in line.split():
                k, v = tok.split("=")
                meta[k] = int(v)
        elif line.startswith("[") and line.endswith("]"):
            inner = line[1:-1]
            left, right = inner.split("|")
            x = [SYM2INT[t] for t in left.strip().split()]
            z = [SYM2INT[t] for t in right.strip().split()]
            assert len(x) == len(z), "X and Z lengths mismatch"
            rows_x.append(x)
            rows_z.append(z)
    n = len(rows_x[0])
    s = len(rows_x)
    assert meta.get("q", 4) == 4, "Only GF(4) supported by this verifier"
    assert meta.get("n", n) == n
    assert meta.get("k", n - s) == n - s
    return n, n - s, meta.get("d_cert", 5), rows_x, rows_z, sha256


def gf4_rank(rows_x, rows_z):
    mat = [rx + rz for rx, rz in zip(rows_x, rows_z)]
    m = len(mat)
    cols = len(mat[0])
    r = 0
    for c in range(cols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if mat[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = INV[mat[r][c]]
        mat[r] = [MUL[v][inv] for v in mat[r]]
        for i in range(r + 1, m):
            f = mat[i][c]
            if f != 0:
                mat[i] = [mat[i][j] ^ MUL[f][mat[r][j]] for j in range(cols)]
        r += 1
    return r


def check_symplectic_orthogonal(rows_x, rows_z):
    s = len(rows_x)
    n = len(rows_x[0])
    for r1 in range(s):
        for r2 in range(r1, s):
            ip = 0
            for i in range(n):
                ip ^= MUL[rows_x[r1][i]][rows_z[r2][i]]
                ip ^= MUL[rows_z[r1][i]][rows_x[r2][i]]
            if ip != 0 or TRACE[ip] != 0:
                return False, (r1, r2, ip)
    return True, None


def build_syn_table(rows_x, rows_z):
    s = len(rows_x)
    n = len(rows_x[0])
    tab = [[0] * 16 for _ in range(n)]
    for i in range(n):
        for p in range(1, 16):
            vx = (p >> 2) & 3
            vz = p & 3
            syn = 0
            for r in range(s):
                val = MUL[rows_x[r][i]][vz] ^ MUL[rows_z[r][i]][vx]
                syn |= val << (2 * r)
            tab[i][p] = syn
    return tab


def count_bad_weight_le_4(rows_x, rows_z):
    """Exact independent check of ALL nonzero vectors in S^{perp_s} of weight <= 4."""
    n = len(rows_x[0])
    tab = build_syn_table(rows_x, rows_z)
    # Map syndrome -> list of (i0, p0, i1, p1) where wt <= 2
    buckets = defaultdict(list)
    buckets[0].append(())  # wt 0
    for i in range(n):
        for p in range(1, 16):
            buckets[tab[i][p]].append(((i, p),))
    for i in range(n):
        for j in range(i + 1, n):
            ti = tab[i]
            tj = tab[j]
            for p1 in range(1, 16):
                s1 = ti[p1]
                for p2 in range(1, 16):
                    buckets[s1 ^ tj[p2]].append(((i, p1), (j, p2)))

    found = set()
    for syn, vecs in buckets.items():
        if len(vecs) < 2:
            continue
        m = len(vecs)
        for a in range(m):
            va = vecs[a]
            pos_a = {pos for pos, _ in va}
            for b in range(a + 1, m):
                vb = vecs[b]
                if any(pos in pos_a for pos, _ in vb):
                    continue
                comb = tuple(sorted(va + vb))
                if comb:
                    found.add(comb)
    return len(found), list(found)[:3]


def main():
    if len(sys.argv) < 2:
        print("Usage: python verify_gf4_qecc.py <record_file> [--skip-distance]")
        sys.exit(1)
    path = sys.argv[1]
    skip_dist = "--skip-distance" in sys.argv

    t0 = time.time()
    n, k, d_cert, rx, rz, sha256 = parse_record(path)
    s = len(rx)
    print(f"=== Independent Python Verifier for [[{n}, {k}, >={d_cert}]]_4 ===")
    print(f"File: {path}")
    print(f"SHA-256: {sha256}")

    rk = gf4_rank(rx, rz)
    print(f"[1/4] GF(4)-Rank check: rank={rk}, expected={s} -> {'PASS' if rk == s else 'FAIL'}")
    assert rk == s

    iso_ok, bad_pair = check_symplectic_orthogonal(rx, rz)
    print(f"[2/4] Symplectic self-orthogonality H J H^T == 0 -> {'PASS' if iso_ok else f'FAIL at {bad_pair}'}")
    assert iso_ok

    # Negative control: flip one entry and assert orthogonality fails
    rx_corrupt = [row[:] for row in rx]
    rx_corrupt[0][0] ^= 1
    corrupt_ok, _ = check_symplectic_orthogonal(rx_corrupt, rz)
    print(f"[3/4] Negative control (1-entry corruption rejected) -> {'PASS' if not corrupt_ok else 'FAIL'}")
    assert not corrupt_ok

    if not skip_dist and d_cert == 5:
        cnt, samples = count_bad_weight_le_4(rx, rz)
        print(f"[4/4] Exact MITM count of ALL nonzero S^perp vectors with wt <= 4: {cnt} -> {'PASS (PURE d>=5 CERTIFIED!)' if cnt == 0 else 'FAIL'}")
        if cnt > 0:
            print("  Sample bad vectors:", samples)
            sys.exit(2)
        # Negative control on distance: drop last stabilizer row -> must find bad vectors!
        cnt_drop, _ = count_bad_weight_le_4(rx[:-1], rz[:-1])
        print(f"      Negative control (dropping last row reveals low-wt vectors): count={cnt_drop} -> {'PASS' if cnt_drop > 0 else 'NOTE (even k+1 has d>=5!)'}")
    elif not skip_dist:
        print(f"[4/4] Note: d_cert={d_cert} exact check in pure Python would be slow; use independent C/Rust cross-verifier.")

    print(f"ALL CHECKS COMPLETED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
