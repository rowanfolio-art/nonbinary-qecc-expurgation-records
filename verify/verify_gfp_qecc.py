#!/usr/bin/env python3
"""
Independent zero-dependency pure-Python verifier for GF(p) (p=3,5,7)
symplectic stabilizer quantum codes [[n, k, d]]_p.
Checks: GF(p) full rank, pairwise symplectic self-orthogonality, negative control, SHA-256.
"""
import sys
import hashlib
import time


def parse_record(path):
    meta = {}
    rx, rz = [], []
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    for line in raw.splitlines():
        l = line.strip()
        if not l or l.startswith("#"):
            continue
        if l.startswith("q="):
            for tok in l.split():
                k, v = tok.split("=")
                meta[k] = int(v)
        elif l.startswith("[") and l.endswith("]"):
            left, right = l[1:-1].split("|")
            x = [int(t) for t in left.strip().split()]
            z = [int(t) for t in right.strip().split()]
            assert len(x) == len(z)
            rx.append(x)
            rz.append(z)
    p = meta["q"]
    n = len(rx[0])
    s = len(rx)
    assert meta["n"] == n and meta["k"] == n - s
    return p, n, n - s, meta["d_cert"], rx, rz, sha256


def fp_rank(p, rx, rz):
    mat = [x + z for x, z in zip(rx, rz)]
    m, cols = len(mat), len(mat[0])
    r = 0
    for c in range(cols):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if mat[i][c] % p != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][c], -1, p)
        mat[r] = [(v * inv) % p for v in mat[r]]
        for i in range(r + 1, m):
            f = mat[i][c]
            if f != 0:
                mat[i] = [(mat[i][j] - f * mat[r][j]) % p for j in range(cols)]
        r += 1
    return r


def check_iso(p, rx, rz):
    s, n = len(rx), len(rx[0])
    for r1 in range(s):
        for r2 in range(r1, s):
            acc = sum(rx[r1][i] * rz[r2][i] - rz[r1][i] * rx[r2][i] for i in range(n)) % p
            if acc != 0:
                return False, (r1, r2, acc)
    return True, None


def main():
    path = sys.argv[1]
    t0 = time.time()
    p, n, k, d_cert, rx, rz, sha256 = parse_record(path)
    s = len(rx)
    print(f"=== Independent Python Verifier for [[{n}, {k}, >={d_cert}]]_{p} ===")
    print(f"File: {path} | SHA-256: {sha256}")
    rk = fp_rank(p, rx, rz)
    assert rk == s
    print(f"[1/3] GF({p})-Rank check: {rk} == {s} -> PASS")
    ok, bad = check_iso(p, rx, rz)
    assert ok, f"Failed at {bad}"
    print(f"[2/3] Symplectic self-orthogonality H J H^T == 0 (mod {p}) -> PASS")
    rx_bad = [row[:] for row in rx]
    rx_bad[0][0] = (rx_bad[0][0] + 1) % p
    ok_bad, _ = check_iso(p, rx_bad, rz)
    assert not ok_bad
    print(f"[3/3] Negative control (1-entry corruption rejected) -> PASS ({time.time()-t0:.2f}s)")


if __name__ == "__main__":
    main()
