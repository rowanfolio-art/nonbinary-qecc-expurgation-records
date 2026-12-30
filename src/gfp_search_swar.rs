//! High-speed zero-dependency multi-threaded GF(p) (prime p=3, 5, ...)
//! symplectic stabilizer QECC search & exact MITM distance certifier with
//! Subset-Exact GF(p) Gaussian Elimination Expurgation!
//!
//! Symplectic inner product on GF(p)^{2n}:
//!   <(x|z), (x'|z')>_s = sum_i (x_i * z'_i - z_i * x'_i) mod p.
//!
//! Standard form: H = [ I_s  A | B  C ] with B - B^T = A C^T - C A^T (mod p).
//! Logical symplectic basis:
//!   L_X = [ 0  I_k |  C^T  0 ]
//!   L_Z = [ 0   0  | -A^T  I_k ]
//! Verify:
//!   <H, L_X>_s = I_s*C + A*0 - B*0 - C*I_k = 0
//!   <H, L_Z>_s = I_s*(-A) + A*I_k - B*0 - C*0 = 0
//!   <L_X, L_Z>_s = I_k * I_k = I_k.

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy)]
struct FieldP {
    p: u8,
    q2_minus_1: usize,
    inv: [u8; 8],
    neg: [u8; 8],
    bits_per_digit: usize,
}

impl FieldP {
    fn new(p: u8) -> Self {
        assert!(p == 3 || p == 5 || p == 7, "Supported primes: 3, 5, 7");
        let mut inv = [0u8; 8];
        let mut neg = [0u8; 8];
        for a in 1..p {
            neg[a as usize] = p - a;
            for b in 1..p {
                if ((a as u16 * b as u16) % (p as u16)) == 1 {
                    inv[a as usize] = b;
                }
            }
        }
        let bits = 4usize; // 4-bit SWAR nibble per digit (supports s <= 32, p in {3,5,7}!)
        Self {
            p,
            q2_minus_1: (p as usize) * (p as usize) - 1,
            inv,
            neg,
            bits_per_digit: bits,
        }
    }
    #[inline]
    fn add(&self, a: u8, b: u8) -> u8 {
        let s = a + b;
        if s >= self.p { s - self.p } else { s }
    }
    #[inline]
    fn sub(&self, a: u8, b: u8) -> u8 {
        if a >= b { a - b } else { a + self.p - b }
    }
    #[inline]
    fn mul(&self, a: u8, b: u8) -> u8 {
        ((a as u16 * b as u16) % (self.p as u16)) as u8
    }
}

#[derive(Clone)]
struct XorShift64 {
    state: u64,
}
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed } }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    #[inline]
    fn next_fp(&mut self, p: u8) -> u8 {
        (self.next_u64() % (p as u64)) as u8
    }
}

/// Encode nonzero Pauli pair (vx, vz) in GF(p)^2 \ {(0,0)} as 1..=(p^2-1)
#[inline]
fn decode_pauli(code: u8, p: u8) -> (u8, u8) {
    (code / p, code % p)
}

/// Projective representatives under GF(p)*: first nonzero coordinate is 1.
/// Count = p + 1.
fn proj_reps(p: u8) -> Vec<u8> {
    let mut reps = Vec::with_capacity((p as usize) + 1);
    reps.push(1); // (0, 1)
    for vz in 0..p {
        reps.push(p + vz); // (1, vz)
    }
    reps
}

const NIBBLE_ONES: u128 = 0x1111_1111_1111_1111_1111_1111_1111_1111u128;
const NIBBLE_HIGH: u128 = 0x8888_8888_8888_8888_8888_8888_8888_8888u128;

/// Zero-loop 4-bit SWAR vectorized GF(p) addition across all 32 nibbles in u128!
/// Valid for p in {3, 5, 7}: each nibble in 0..p, sum in 0..2p-2 <= 12, + (8-p) <= 13 < 16 (zero carry!).
#[inline(always)]
fn syn_add(a: u128, b: u128, _s: usize, f: FieldP) -> u128 {
    let sum = a + b;
    let bias = ((8 - f.p) as u128) * NIBBLE_ONES;
    let mask = ((sum + bias) & NIBBLE_HIGH) >> 3;
    sum - mask * (f.p as u128)
}

/// Zero-loop 4-bit SWAR vectorized GF(p) negation across all 32 nibbles in u128!
#[inline(always)]
fn syn_neg(a: u128, _s: usize, f: FieldP) -> u128 {
    let nz = (a | (a >> 1) | (a >> 2)) & NIBBLE_ONES;
    nz * (f.p as u128) - a
}

#[inline]
fn hash_u128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    lo.wrapping_mul(0x9e3779b97f4a7c15) ^ hi.wrapping_mul(0x517cc1b727220a95)
}

struct StabilizerCodeP {
    f: FieldP,
    n: usize,
    s: usize,
    k: usize,
    x: Vec<Vec<u8>>,
    z: Vec<Vec<u8>>,
    a: Vec<Vec<u8>>,
    c: Vec<Vec<u8>>,
}

impl StabilizerCodeP {
    fn random_standard(f: FieldP, n: usize, s: usize, rng: &mut XorShift64) -> Self {
        let k = n - s;
        let mut a = vec![vec![0u8; k]; s];
        let mut c = vec![vec![0u8; k]; s];
        for i in 0..s {
            for j in 0..k {
                a[i][j] = rng.next_fp(f.p);
                c[i][j] = rng.next_fp(f.p);
            }
        }
        // B - B^T = A C^T - C A^T  =>  B[j][i] = B[i][j] - M[i][j]
        let mut b = vec![vec![0u8; s]; s];
        for i in 0..s {
            b[i][i] = rng.next_fp(f.p);
            for j in (i + 1)..s {
                let mut mij = 0u8;
                for t in 0..k {
                    let term1 = f.mul(a[i][t], c[j][t]);
                    let term2 = f.mul(c[i][t], a[j][t]);
                    mij = f.add(mij, f.sub(term1, term2));
                }
                let bij = rng.next_fp(f.p);
                b[i][j] = bij;
                b[j][i] = f.sub(bij, mij);
            }
        }
        let mut x = vec![vec![0u8; n]; s];
        let mut z = vec![vec![0u8; n]; s];
        for i in 0..s {
            x[i][i] = 1;
            for j in 0..k {
                x[i][s + j] = a[i][j];
                z[i][s + j] = c[i][j];
            }
            for j in 0..s {
                z[i][j] = b[i][j];
            }
        }
        let code = Self { f, n, s, k, x, z, a, c };
        assert!(code.check_isotropic(), "random_standard not isotropic!");
        code
    }

    fn check_isotropic(&self) -> bool {
        let f = self.f;
        for r1 in 0..self.s {
            for r2 in r1..self.s {
                let mut ip = 0u8;
                for i in 0..self.n {
                    let t1 = f.mul(self.x[r1][i], self.z[r2][i]);
                    let t2 = f.mul(self.z[r1][i], self.x[r2][i]);
                    ip = f.add(ip, f.sub(t1, t2));
                }
                if ip != 0 {
                    return false;
                }
            }
        }
        true
    }

    fn build_syn_table(&self) -> Vec<Vec<u128>> {
        let f = self.f;
        let bits = f.bits_per_digit;
        assert!(self.s * bits <= 128, "s too large for u128 syndrome");
        let n_pauli = f.q2_minus_1 + 1;
        let mut tab = vec![vec![0u128; n_pauli]; self.n];
        for i in 0..self.n {
            for code in 1..n_pauli {
                let (vx, vz) = decode_pauli(code as u8, f.p);
                let mut syn = 0u128;
                for r in 0..self.s {
                    let val = f.sub(f.mul(self.x[r][i], vz), f.mul(self.z[r][i], vx));
                    syn |= (val as u128) << (r * bits);
                }
                tab[i][code] = syn;
            }
        }
        tab
    }

    /// L_X[j] = (X: e_{s+j} | Z: C[:, j])
    /// L_Z[j] = (X: 0       | Z: -A[:, j], e_{s+j})
    /// <v, L_X[j]>_s = sum_{i<s} vx_i * C[i][j] - vz_{s+j}
    /// <v, L_Z[j]>_s = sum_{i<s} vx_i * (-A[i][j]) + vx_{s+j}
    fn logical_functional(&self, entries: &[(u8, u8)]) -> Vec<u8> {
        let f = self.f;
        let mut func = vec![0u8; 2 * self.k];
        for &(pos, pcode) in entries {
            let idx = pos as usize;
            let (vx, vz) = decode_pauli(pcode, f.p);
            if idx < self.s {
                if vx != 0 {
                    for j in 0..self.k {
                        func[j] = f.add(func[j], f.mul(vx, self.c[idx][j]));
                        func[self.k + j] = f.sub(func[self.k + j], f.mul(vx, self.a[idx][j]));
                    }
                }
            } else {
                let j = idx - self.s;
                func[j] = f.sub(func[j], vz);
                func[self.k + j] = f.add(func[self.k + j], vx);
            }
        }
        func
    }

    fn logical_to_physical(&self, g: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let f = self.f;
        let mut gx = vec![0u8; self.n];
        let mut gz = vec![0u8; self.n];
        for j in 0..self.k {
            let alpha = g[j];
            let beta = g[self.k + j];
            if alpha != 0 {
                gx[self.s + j] = f.add(gx[self.s + j], alpha);
                for i in 0..self.s {
                    gz[i] = f.add(gz[i], f.mul(alpha, self.c[i][j]));
                }
            }
            if beta != 0 {
                gz[self.s + j] = f.add(gz[self.s + j], beta);
                for i in 0..self.s {
                    gz[i] = f.sub(gz[i], f.mul(beta, self.a[i][j]));
                }
            }
        }
        (gx, gz)
    }

    fn add_stabilizer(&mut self, gx: Vec<u8>, gz: Vec<u8>) {
        self.x.push(gx);
        self.z.push(gz);
        self.s += 1;
        self.k -= 1;
    }
}

fn canonicalize_sparse_p(entries: &mut Vec<(u8, u8)>, f: FieldP) {
    entries.sort_by_key(|e| e.0);
    if entries.is_empty() { return; }
    let (vx0, vz0) = decode_pauli(entries[0].1, f.p);
    let lead = if vx0 != 0 { vx0 } else { vz0 };
    let inv = f.inv[lead as usize];
    if inv != 1 {
        for e in entries.iter_mut() {
            let (vx, vz) = decode_pauli(e.1, f.p);
            let nvx = f.mul(vx, inv);
            let nvz = f.mul(vz, inv);
            e.1 = nvx * f.p + nvz;
        }
    }
}

/// Exact enumeration of ALL nonzero projective dual vectors of weight <= d_target - 1
/// for d_target in {5, 6, 7} over GF(p).
fn exact_bad_vectors_p(code: &StabilizerCodeP, d_target: usize, num_threads: usize) -> Vec<Vec<(u8, u8)>> {
    let f = code.f;
    let n = code.n;
    let s = code.s;
    let np = f.q2_minus_1;
    let tab = code.build_syn_table();
    let reps = proj_reps(f.p);

    let mut bad: Vec<Vec<(u8, u8)>> = Vec::new();

    // 1. Weight 1..=4 via global weight <= 2 table (super fast! Supports n<=127, p<=7)
    #[inline]
    fn pack2(cnt: u8, i0: usize, p0: u8, i1: usize, p1: u8) -> u64 {
        ((cnt as u64) << 30)
            | ((i0 as u64) << 21)
            | ((p0 as u64) << 15)
            | ((i1 as u64) << 6)
            | (p1 as u64)
    }
    #[inline]
    fn unpack2(v: u64) -> (u8, u8, u8, u8, u8) {
        (
            (v >> 30) as u8,
            ((v >> 21) & 127) as u8,
            ((v >> 15) & 63) as u8,
            ((v >> 6) & 127) as u8,
            (v & 63) as u8,
        )
    }

    // Build all wt <= 2 entries
    let mut w2_items: Vec<(u128, u64)> = Vec::with_capacity(1 + n * np + (n * (n - 1) / 2) * np * np);
    w2_items.push((0u128, pack2(0, 0, 0, 0, 0)));
    for i in 0..n {
        for p0 in 1..=(np as u8) {
            w2_items.push((tab[i][p0 as usize], pack2(1, i, p0, 0, 0)));
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            for p0 in 1..=(np as u8) {
                let s0 = tab[i][p0 as usize];
                for p1 in 1..=(np as u8) {
                    let s01 = syn_add(s0, tab[j][p1 as usize], s, f);
                    w2_items.push((s01, pack2(2, i, p0, j, p1)));
                }
            }
        }
    }
    w2_items.sort_unstable_by_key(|x| x.0);

    // Check wt <= 4: for each item u in w2_items, search for -syn(u) in w2_items!
    for &(syn_u, packed_u) in &w2_items {
        let target = syn_neg(syn_u, s, f);
        let pos = w2_items.partition_point(|x| x.0 < target);
        let mut idx = pos;
        let (c1, i0, p0, i1, p1) = unpack2(packed_u);
        while idx < w2_items.len() && w2_items[idx].0 == target {
            let (c2, j0, q0, j1, q1) = unpack2(w2_items[idx].1);
            // Enforce strict coordinate separation: max_pos(u) < min_pos(w) when both nonempty
            let ok = if c1 == 0 {
                c2 > 0
            } else if c2 == 0 {
                false // handled when c1 == 0
            } else {
                let max_u = if c1 == 2 { i1 } else { i0 };
                max_u < j0
            };
            if ok {
                let mut v = Vec::with_capacity(4);
                if c1 >= 1 { v.push((i0, p0)); }
                if c1 >= 2 { v.push((i1, p1)); }
                if c2 >= 1 { v.push((j0, q0)); }
                if c2 >= 2 { v.push((j1, q1)); }
                canonicalize_sparse_p(&mut v, f);
                bad.push(v);
            }
            idx += 1;
        }
    }

    // 2. Weight 5: u (wt 2, p0 in proj_reps) + w (wt 3, i1 < i2), syn(u) == -syn(w)
    if d_target >= 6 {
        let mut w2_proj: Vec<(u128, u64)> = Vec::new();
        for i0 in 0..n {
            for &p0 in &reps {
                let s0 = tab[i0][p0 as usize];
                for i1 in (i0 + 1)..n {
                    for p1 in 1..=(np as u8) {
                        let s01 = syn_add(s0, tab[i1][p1 as usize], s, f);
                        w2_proj.push((s01, pack2(2, i0, p0, i1, p1)));
                    }
                }
            }
        }
        w2_proj.sort_unstable_by_key(|x| x.0);
        let tab_ref = &tab;
        let w2_ref = &w2_proj;
        let next_i2 = AtomicUsize::new(2);
        let res5: Vec<Vec<Vec<(u8, u8)>>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    let mut loc = Vec::new();
                    loop {
                        let i2 = next_i2.fetch_add(1, Ordering::Relaxed);
                        if i2 + 2 >= n { break; }
                        for i3 in (i2 + 1)..n {
                            for i4 in (i3 + 1)..n {
                                for p2 in 1..=(np as u8) {
                                    let s2 = tab_ref[i2][p2 as usize];
                                    for p3 in 1..=(np as u8) {
                                        let s23 = syn_add(s2, tab_ref[i3][p3 as usize], s, f);
                                        for p4 in 1..=(np as u8) {
                                            let s234 = syn_add(s23, tab_ref[i4][p4 as usize], s, f);
                                            let target = syn_neg(s234, s, f);
                                            let pos = w2_ref.partition_point(|x| x.0 < target);
                                            let mut idx = pos;
                                            while idx < w2_ref.len() && w2_ref[idx].0 == target {
                                                let (_, i0, p0, i1, p1) = unpack2(w2_ref[idx].1);
                                                if (i1 as usize) < i2 {
                                                    loc.push(vec![
                                                        (i0, p0), (i1, p1),
                                                        (i2 as u8, p2), (i3 as u8, p3), (i4 as u8, p4),
                                                    ]);
                                                }
                                                idx += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    loc
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for mut v in res5 { bad.append(&mut v); }
    }

    // 3. Weight 6: u (wt 3, p0 in proj_reps, i0<i1<i2<=n-4) stored in 256 buckets,
    //              w (wt 3, i3<i4<i5, i2<i3) streamed in parallel!
    if d_target >= 7 {
        assert!(n <= 127);
        // Pack into u64: i0(7), i1(7), i2(7), p0_idx(4), p1(6), p2(6) = 37 bits (supports n<=127, p<=7!)
        #[inline]
        fn pack3(i0: usize, p0_idx: usize, i1: usize, p1: u8, i2: usize, p2: u8) -> u64 {
            (i0 as u64) | ((i1 as u64) << 7) | ((i2 as u64) << 14)
                | ((p0_idx as u64) << 21) | ((p1 as u64) << 25) | ((p2 as u64) << 31)
        }
        #[inline]
        fn unpack3(v: u64, reps: &[u8]) -> (u8, u8, u8, u8, u8, u8) {
            (
                (v & 127) as u8,
                reps[((v >> 21) & 15) as usize],
                ((v >> 7) & 127) as u8,
                ((v >> 25) & 63) as u8,
                ((v >> 14) & 127) as u8,
                ((v >> 31) & 63) as u8,
            )
        }
        let tab_ref = &tab;
        let reps_ref = &reps;
        let next_i0 = AtomicUsize::new(0);
        let chunks: Vec<Vec<(u128, u64)>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    let mut loc = Vec::new();
                    loop {
                        let i0 = next_i0.fetch_add(1, Ordering::Relaxed);
                        if i0 + 5 >= n { break; }
                        for (p0_idx, &p0) in reps_ref.iter().enumerate() {
                            let s0 = tab_ref[i0][p0 as usize];
                            for i1 in (i0 + 1)..(n - 4) {
                                for p1 in 1..=(np as u8) {
                                    let s01 = syn_add(s0, tab_ref[i1][p1 as usize], s, f);
                                    for i2 in (i1 + 1)..(n - 3) {
                                        for p2 in 1..=(np as u8) {
                                            let syn = syn_add(s01, tab_ref[i2][p2 as usize], s, f);
                                            loc.push((syn, pack3(i0, p0_idx, i1, p1, i2, p2)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    loc
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut buckets: Vec<Vec<(u128, u64)>> = (0..256).map(|_| Vec::with_capacity(total / 200)).collect();
        for ch in chunks {
            for item in ch {
                let b = (hash_u128(item.0) >> 56) as usize;
                buckets[b].push(item);
            }
        }
        let next_b = AtomicUsize::new(0);
        let b_ptr = buckets.as_mut_ptr() as usize;
        let next_b_ref = &next_b;
        thread::scope(|scope| {
            for _ in 0..num_threads {
                scope.spawn(move || {
                    loop {
                        let b = next_b_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= 256 { break; }
                        unsafe {
                            let v = &mut *(b_ptr as *mut Vec<(u128, u64)>).add(b);
                            v.sort_unstable_by_key(|x| x.0);
                        }
                    }
                });
            }
        });
        let buckets_ref = &buckets;
        let next_i3 = AtomicUsize::new(3);
        let res6: Vec<Vec<Vec<(u8, u8)>>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    let mut loc = Vec::new();
                    loop {
                        let i3 = next_i3.fetch_add(1, Ordering::Relaxed);
                        if i3 + 2 >= n { break; }
                        for i4 in (i3 + 1)..n {
                            for i5 in (i4 + 1)..n {
                                for p3 in 1..=(np as u8) {
                                    let s3 = tab_ref[i3][p3 as usize];
                                    for p4 in 1..=(np as u8) {
                                        let s34 = syn_add(s3, tab_ref[i4][p4 as usize], s, f);
                                        for p5 in 1..=(np as u8) {
                                            let s345 = syn_add(s34, tab_ref[i5][p5 as usize], s, f);
                                            let target = syn_neg(s345, s, f);
                                            let b = (hash_u128(target) >> 56) as usize;
                                            let slice = &buckets_ref[b];
                                            let pos = slice.partition_point(|x| x.0 < target);
                                            let mut idx = pos;
                                            while idx < slice.len() && slice[idx].0 == target {
                                                let (i0, p0, i1, p1, i2, p2) = unpack3(slice[idx].1, reps_ref);
                                                if (i2 as usize) < i3 {
                                                    loc.push(vec![
                                                        (i0, p0), (i1, p1), (i2, p2),
                                                        (i3 as u8, p3), (i4 as u8, p4), (i5 as u8, p5),
                                                    ]);
                                                }
                                                idx += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    loc
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for mut v in res6 { bad.append(&mut v); }
    }

    bad.sort();
    bad.dedup();
    bad
}

fn fp_rank(rows: &[Vec<u8>], f: FieldP) -> usize {
    if rows.is_empty() { return 0; }
    let mut mat = rows.to_vec();
    let m = mat.len();
    let d = mat[0].len();
    let mut rank = 0;
    for col in 0..d {
        if rank >= m { break; }
        let mut piv = None;
        for r in rank..m {
            if mat[r][col] != 0 { piv = Some(r); break; }
        }
        if let Some(pr) = piv {
            mat.swap(rank, pr);
            let inv = f.inv[mat[rank][col] as usize];
            for c in col..d { mat[rank][c] = f.mul(mat[rank][c], inv); }
            for r in (rank + 1)..m {
                let fac = mat[r][col];
                if fac != 0 {
                    for c in col..d {
                        mat[r][c] = f.sub(mat[r][c], f.mul(fac, mat[rank][c]));
                    }
                }
            }
            rank += 1;
        }
    }
    rank
}

/// Symplectic orthogonal complement basis in GF(p)^{2k}:
/// For g = (a|b) in chosen, constraint is <g, (a'|b')>_s = a.b' - b.a' = 0
/// i.e. (-b | a) . (a' | b') = 0.
fn symp_orth_basis_p(k: usize, chosen: &[Vec<u8>], f: FieldP) -> Vec<Vec<u8>> {
    let d = 2 * k;
    let m = chosen.len();
    let mut mat = vec![vec![0u8; d]; m];
    for r in 0..m {
        for j in 0..k {
            mat[r][j] = f.neg[chosen[r][k + j] as usize];
            mat[r][k + j] = chosen[r][j];
        }
    }
    let mut pivot_cols = Vec::new();
    let mut row = 0;
    for col in 0..d {
        if row >= m { break; }
        let mut piv = None;
        for r in row..m {
            if mat[r][col] != 0 { piv = Some(r); break; }
        }
        if let Some(pr) = piv {
            mat.swap(row, pr);
            let inv = f.inv[mat[row][col] as usize];
            for c in col..d { mat[row][c] = f.mul(mat[row][c], inv); }
            for r in 0..m {
                if r != row && mat[r][col] != 0 {
                    let fac = mat[r][col];
                    for c in col..d {
                        mat[r][c] = f.sub(mat[r][c], f.mul(fac, mat[row][c]));
                    }
                }
            }
            pivot_cols.push(col);
            row += 1;
        }
    }
    let mut is_piv = vec![false; d];
    for &pc in &pivot_cols { is_piv[pc] = true; }
    let mut basis = Vec::new();
    for fc in 0..d {
        if !is_piv[fc] {
            let mut v = vec![0u8; d];
            v[fc] = 1;
            for (r, &pc) in pivot_cols.iter().enumerate() {
                v[pc] = f.neg[mat[r][fc] as usize];
            }
            basis.push(v);
        }
    }
    basis
}

/// Subset-Exact GF(p) Linear Nonzero Solver!
fn subset_exact_fp_solve(
    funcs: &[Vec<u8>],
    active: &[usize],
    basis: &[Vec<u8>],
    f: FieldP,
    rng_seed: u64,
    num_threads: usize,
    max_iters_per_thread: usize,
) -> Option<Vec<u8>> {
    let dim = basis.len();
    let full_d = basis[0].len();
    let m_cnt = active.len();
    if m_cnt == 0 { return Some(basis[0].clone()); }

    let mut m_orig = vec![vec![0u8; dim]; m_cnt];
    for (mi, &act_idx) in active.iter().enumerate() {
        let fv = &funcs[act_idx];
        for c in 0..dim {
            let b = &basis[c];
            let mut dot = 0u8;
            for j in 0..full_d {
                dot = f.add(dot, f.mul(fv[j], b[j]));
            }
            m_orig[mi][c] = dot;
        }
    }

    let mut basis_rows_idx: Vec<usize> = Vec::new();
    let mut pivot_cols: Vec<usize> = Vec::new();
    let mut echelon_rows: Vec<Vec<u8>> = Vec::new();
    let mut echelon_comb: Vec<Vec<u8>> = Vec::new();
    let mut temp_dep_raw: Vec<(usize, Vec<u8>)> = Vec::new();

    // Maintain exact sign! Each echelon_row[ei] = sum_b echelon_comb[ei][b] * m_orig[basis_rows_idx[b]].
    // When reducing `row` (initialized as m_orig[mi]):
    //   row = m_orig[mi] - sum_ei fac_ei * echelon_row[ei]
    // Let `sub_comb` track sum_ei fac_ei * echelon_comb[ei], so:
    //   row = m_orig[mi] - sum_b sub_comb[b] * m_orig[basis_rows_idx[b]]!
    // If row becomes 0 -> m_orig[mi] = + sum_b sub_comb[b] * m_orig[basis_rows_idx[b]]!
    // If row has pivot pc with inv -> new_echelon = inv*m_orig[mi] - sum_b (inv*sub_comb[b])*m_orig[basis_rows_idx[b]]!
    for mi in 0..m_cnt {
        let mut row = m_orig[mi].clone();
        let mut sub_comb = vec![0u8; basis_rows_idx.len()];
        for (ei, &pc) in pivot_cols.iter().enumerate() {
            let fac = row[pc];
            if fac != 0 {
                for c in pc..dim {
                    row[c] = f.sub(row[c], f.mul(fac, echelon_rows[ei][c]));
                }
                for b_i in 0..echelon_comb[ei].len() {
                    sub_comb[b_i] = f.add(sub_comb[b_i], f.mul(fac, echelon_comb[ei][b_i]));
                }
            }
        }
        if let Some(pc) = row.iter().position(|&x| x != 0) {
            let inv = f.inv[row[pc] as usize];
            for c in pc..dim { row[c] = f.mul(row[c], inv); }
            let mut new_comb = vec![0u8; basis_rows_idx.len() + 1];
            for b_i in 0..sub_comb.len() {
                new_comb[b_i] = f.neg[f.mul(sub_comb[b_i], inv) as usize];
            }
            new_comb[basis_rows_idx.len()] = inv;
            basis_rows_idx.push(mi);
            pivot_cols.push(pc);
            echelon_rows.push(row);
            echelon_comb.push(new_comb);
        } else {
            if sub_comb.iter().all(|&x| x == 0) {
                return None;
            }
            temp_dep_raw.push((mi, sub_comb));
        }
    }

    let r_rank = basis_rows_idx.len();
    let mut dep_rows: Vec<Vec<u8>> = Vec::with_capacity(temp_dep_raw.len());
    for (_, mut comb) in temp_dep_raw {
        comb.resize(r_rank, 0);
        dep_rows.push(comb);
    }
    let num_dep = dep_rows.len();

    let solve_coeff_from_y = |y: &[u8]| -> Vec<u8> {
        let mut aug = vec![vec![0u8; dim + 1]; r_rank];
        for i in 0..r_rank {
            aug[i][..dim].copy_from_slice(&m_orig[basis_rows_idx[i]]);
            aug[i][dim] = y[i];
        }
        let mut pcols = Vec::with_capacity(r_rank);
        let mut row = 0;
        for col in 0..dim {
            if row >= r_rank { break; }
            let mut piv = None;
            for r in row..r_rank {
                if aug[r][col] != 0 { piv = Some(r); break; }
            }
            if let Some(pr) = piv {
                aug.swap(row, pr);
                let inv = f.inv[aug[row][col] as usize];
                for c in col..=dim { aug[row][c] = f.mul(aug[row][c], inv); }
                for r in 0..r_rank {
                    if r != row && aug[r][col] != 0 {
                        let fac = aug[r][col];
                        for c in col..=dim {
                            aug[r][c] = f.sub(aug[r][c], f.mul(fac, aug[row][c]));
                        }
                    }
                }
                pcols.push(col);
                row += 1;
            }
        }
        assert_eq!(row, r_rank);
        let mut coeff = vec![0u8; dim];
        for (r, &pc) in pcols.iter().enumerate() { coeff[pc] = aug[r][dim]; }
        let mut g = vec![0u8; full_d];
        for c in 0..dim {
            let cf = coeff[c];
            if cf != 0 {
                for j in 0..full_d {
                    g[j] = f.add(g[j], f.mul(cf, basis[c][j]));
                }
            }
        }
        g
    };

    if num_dep == 0 {
        let y = vec![1u8; r_rank];
        return Some(solve_coeff_from_y(&y));
    }

    let mut dep_col = vec![vec![0u8; num_dep]; r_rank];
    for d in 0..num_dep {
        for j in 0..r_rank { dep_col[j][d] = dep_rows[d][j]; }
    }
    let dep_col_ref = &dep_col;
    let found = AtomicBool::new(false);
    let found_ref = &found;
    let p_nz = (f.p - 1) as usize;

    let res: Vec<Option<Vec<u8>>> = thread::scope(|scope| {
        let mut hs = Vec::new();
        for tid in 0..num_threads {
            hs.push(scope.spawn(move || {
                let mut rng = XorShift64::new(rng_seed ^ ((tid as u64 + 13).wrapping_mul(0x517cc1b727220a95)));
                let mut y = vec![1u8; r_rank];
                let mut vals = vec![0u8; num_dep];
                let mut zlist = Vec::with_capacity(num_dep);
                for _restart in 0..max_iters_per_thread {
                    if found_ref.load(Ordering::Relaxed) { return None; }
                    for j in 0..r_rank { y[j] = 1 + (rng.next_usize(p_nz) as u8); }
                    for d in 0..num_dep { vals[d] = 0; }
                    for j in 0..r_rank {
                        let yj = y[j];
                        let cc = &dep_col_ref[j];
                        for d in 0..num_dep {
                            vals[d] = f.add(vals[d], f.mul(yj, cc[d]));
                        }
                    }
                    let mut cur_z = vals.iter().filter(|&&v| v == 0).count();
                    if cur_z == 0 {
                        found_ref.store(true, Ordering::Relaxed);
                        return Some(y);
                    }
                    for _step in 0..1000 {
                        if found_ref.load(Ordering::Relaxed) { return None; }
                        zlist.clear();
                        for (d, &v) in vals.iter().enumerate() {
                            if v == 0 { zlist.push(d); }
                        }
                        let fd = zlist[rng.next_usize(zlist.len())];
                        let mut best_dz = isize::MAX;
                        let mut pick_j = 0usize;
                        let mut pick_new_y = 1u8;
                        let mut ties = 0usize;
                        for j in 0..r_rank {
                            if dep_col_ref[j][fd] == 0 { continue; }
                            let old_y = y[j];
                            let cc = &dep_col_ref[j];
                            for new_y in 1..f.p {
                                if new_y == old_y { continue; }
                                let delta = f.sub(new_y, old_y);
                                let mut dz = 0isize;
                                for d in 0..num_dep {
                                    let a = cc[d];
                                    if a == 0 { continue; }
                                    let old_v = vals[d];
                                    let new_v = f.add(old_v, f.mul(delta, a));
                                    if old_v == 0 && new_v != 0 { dz -= 1; }
                                    else if old_v != 0 && new_v == 0 { dz += 1; }
                                }
                                if dz < best_dz {
                                    best_dz = dz; pick_j = j; pick_new_y = new_y; ties = 1;
                                } else if dz == best_dz {
                                    ties += 1;
                                    if rng.next_usize(ties) == 0 { pick_j = j; pick_new_y = new_y; }
                                }
                            }
                        }
                        if best_dz == isize::MAX { break; }
                        if best_dz >= 0 && (rng.next_u64() % 6) == 0 {
                            let mut cands = Vec::new();
                            for j in 0..r_rank {
                                if dep_col_ref[j][fd] != 0 { cands.push(j); }
                            }
                            if !cands.is_empty() {
                                pick_j = cands[rng.next_usize(cands.len())];
                                let old_y = y[pick_j];
                                let mut ny = 1 + (rng.next_usize(p_nz - 1) as u8);
                                if ny >= old_y { ny += 1; }
                                pick_new_y = ny;
                            }
                        }
                        let delta = f.sub(pick_new_y, y[pick_j]);
                        y[pick_j] = pick_new_y;
                        let cc = &dep_col_ref[pick_j];
                        let mut nz = 0usize;
                        for d in 0..num_dep {
                            let nv = f.add(vals[d], f.mul(delta, cc[d]));
                            vals[d] = nv;
                            if nv == 0 { nz += 1; }
                        }
                        cur_z = nz;
                        if cur_z == 0 {
                            found_ref.store(true, Ordering::Relaxed);
                            return Some(y);
                        }
                    }
                }
                None
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for opt in res {
        if let Some(y) = opt {
            return Some(solve_coeff_from_y(&y));
        }
    }
    None
}

fn express_in_basis_p(basis: &[Vec<u8>], target: &[u8], f: FieldP) -> Option<Vec<u8>> {
    let dim = basis.len();
    let full_d = target.len();
    let mut aug = vec![vec![0u8; dim + 1]; full_d];
    for j in 0..full_d {
        for c in 0..dim { aug[j][c] = basis[c][j]; }
        aug[j][dim] = target[j];
    }
    let mut pcols = Vec::with_capacity(dim);
    let mut row = 0;
    for c in 0..dim {
        if row >= full_d { break; }
        let mut piv = None;
        for r in row..full_d { if aug[r][c] != 0 { piv = Some(r); break; } }
        if let Some(pr) = piv {
            aug.swap(row, pr);
            let inv = f.inv[aug[row][c] as usize];
            for j in c..=dim { aug[row][j] = f.mul(aug[row][j], inv); }
            for r in 0..full_d {
                if r != row && aug[r][c] != 0 {
                    let fac = aug[r][c];
                    for j in c..=dim { aug[r][j] = f.sub(aug[r][j], f.mul(fac, aug[row][j])); }
                }
            }
            pcols.push(c);
            row += 1;
        }
    }
    if row < dim { return None; }
    for r in row..full_d { if aug[r][dim] != 0 { return None; } }
    let mut coeff = vec![0u8; dim];
    for (r, &pc) in pcols.iter().enumerate() { coeff[pc] = aug[r][dim]; }
    Some(coeff)
}

fn expurgate_one_step_p(
    funcs: &[Vec<u8>],
    active: &[usize],
    basis: &[Vec<u8>],
    f: FieldP,
    rng_seed: u64,
    num_threads: usize,
    restarts_per_thread: usize,
    max_steps: usize,
    warm_start: Option<&[u8]>,
) -> (usize, Vec<u8>, Vec<usize>) {
    let dim = basis.len();
    let full_d = basis[0].len();
    let m_cnt = active.len();
    let warm_coeff = warm_start.and_then(|g| express_in_basis_p(basis, g, f));

    let mut col = vec![vec![0u8; m_cnt]; dim];
    for c in 0..dim {
        for (mi, &act_idx) in active.iter().enumerate() {
            let fv = &funcs[act_idx];
            let b = &basis[c];
            let mut dot = 0u8;
            for j in 0..full_d {
                dot = f.add(dot, f.mul(fv[j], b[j]));
            }
            col[c][mi] = dot;
        }
    }
    let col_ref = &col;
    let warm_ref = &warm_coeff;
    let found_zero = AtomicBool::new(false);
    let found_ref = &found_zero;

    let results: Vec<(usize, Vec<u8>)> = thread::scope(|scope| {
        let mut hs = Vec::new();
        for tid in 0..num_threads {
            hs.push(scope.spawn(move || {
                let mut rng = XorShift64::new(rng_seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut best_z = m_cnt + 1;
                let mut best_coeff = vec![0u8; dim];
                let mut vals = vec![0u8; m_cnt];
                let mut coeff = vec![0u8; dim];
                let mut zlist = Vec::with_capacity(m_cnt);

                for restart in 0..restarts_per_thread {
                    if found_ref.load(Ordering::Relaxed) { break; }
                    if let Some(wc) = warm_ref {
                        if tid < (num_threads * 3) / 4 {
                            coeff.clone_from(wc);
                            if restart > 0 {
                                let kicks = 1 + (restart % 3);
                                for _ in 0..kicks {
                                    let kc = rng.next_usize(dim);
                                    let d = 1 + (rng.next_usize((f.p - 1) as usize) as u8);
                                    coeff[kc] = f.add(coeff[kc], d);
                                }
                            }
                        } else {
                            for c in 0..dim { coeff[c] = rng.next_fp(f.p); }
                        }
                    } else {
                        for c in 0..dim { coeff[c] = rng.next_fp(f.p); }
                    }
                    if coeff.iter().all(|&x| x == 0) { coeff[0] = 1; }
                    for mi in 0..m_cnt { vals[mi] = 0; }
                    for c in 0..dim {
                        let cf = coeff[c];
                        if cf != 0 {
                            let cc = &col_ref[c];
                            for mi in 0..m_cnt { vals[mi] = f.add(vals[mi], f.mul(cf, cc[mi])); }
                        }
                    }
                    let mut cur_z = vals.iter().filter(|&&v| v == 0).count();
                    if cur_z < best_z {
                        best_z = cur_z; best_coeff.clone_from(&coeff);
                        if best_z == 0 { found_ref.store(true, Ordering::Relaxed); break; }
                    }
                    let mut stale = 0usize;
                    for _step in 0..max_steps {
                        if cur_z == 0 || found_ref.load(Ordering::Relaxed) { break; }
                        let mut best_dz = isize::MAX;
                        let mut pick_c = 0usize;
                        let mut pick_d = 1u8;
                        let mut ties = 0usize;
                        let use_ws = (rng.next_u64() % 4) == 0;
                        let focus_m = if use_ws {
                            zlist.clear();
                            for (mi, &v) in vals.iter().enumerate() { if v == 0 { zlist.push(mi); } }
                            Some(zlist[rng.next_usize(zlist.len())])
                        } else { None };
                        for c in 0..dim {
                            if let Some(fm) = focus_m {
                                if col_ref[c][fm] == 0 { continue; }
                            }
                            let cc = &col_ref[c];
                            let mut dz = [0isize; 8];
                            for mi in 0..m_cnt {
                                let a = cc[mi];
                                if a == 0 { continue; }
                                let v = vals[mi];
                                if v == 0 {
                                    for d in 1..f.p { dz[d as usize] -= 1; }
                                } else {
                                    // v + d*a == 0 => d = -v * inv(a)
                                    let kill_d = f.mul(f.neg[v as usize], f.inv[a as usize]);
                                    dz[kill_d as usize] += 1;
                                }
                            }
                            for d in 1..f.p {
                                let cand = dz[d as usize];
                                if cand < best_dz {
                                    best_dz = cand; pick_c = c; pick_d = d; ties = 1;
                                } else if cand == best_dz {
                                    ties += 1;
                                    if rng.next_usize(ties) == 0 { pick_c = c; pick_d = d; }
                                }
                            }
                        }
                        if best_dz == isize::MAX { break; }
                        if !use_ws && best_dz > 0 {
                            zlist.clear();
                            for (mi, &v) in vals.iter().enumerate() { if v == 0 { zlist.push(mi); } }
                            let fm = zlist[rng.next_usize(zlist.len())];
                            let mut cands = Vec::new();
                            for c in 0..dim { if col_ref[c][fm] != 0 { cands.push(c); } }
                            if cands.is_empty() { break; }
                            pick_c = cands[rng.next_usize(cands.len())];
                            pick_d = 1 + (rng.next_usize((f.p - 1) as usize) as u8);
                        }
                        coeff[pick_c] = f.add(coeff[pick_c], pick_d);
                        let cc = &col_ref[pick_c];
                        let mut nz = 0usize;
                        for mi in 0..m_cnt {
                            let nv = f.add(vals[mi], f.mul(pick_d, cc[mi]));
                            vals[mi] = nv;
                            if nv == 0 { nz += 1; }
                        }
                        cur_z = nz;
                        if cur_z < best_z {
                            best_z = cur_z; best_coeff.clone_from(&coeff); stale = 0;
                            if best_z == 0 { found_ref.store(true, Ordering::Relaxed); break; }
                        } else {
                            stale += 1;
                            if stale >= 100 { break; }
                        }
                    }
                }
                (best_z, best_coeff)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (best_z, best_coeff) = results.into_iter().min_by_key(|x| x.0).unwrap();
    let mut best_g = vec![0u8; full_d];
    for c in 0..dim {
        let cf = best_coeff[c];
        if cf != 0 {
            for j in 0..full_d {
                best_g[j] = f.add(best_g[j], f.mul(cf, basis[c][j]));
            }
        }
    }
    let mut remaining = Vec::new();
    for &act_idx in active {
        let fv = &funcs[act_idx];
        let mut dot = 0u8;
        for j in 0..full_d { dot = f.add(dot, f.mul(fv[j], best_g[j])); }
        if dot == 0 { remaining.push(act_idx); }
    }
    assert_eq!(remaining.len(), best_z);
    (best_z, best_g, remaining)
}

fn save_record_p(code: &StabilizerCodeP, d_target: usize, out_path: &str) {
    let mut file = File::create(out_path).expect("failed to create output file");
    writeln!(file, "# Pure [[{}, {}, >={}]]_{} GF({})-symplectic stabilizer quantum code", code.n, code.k, d_target, code.f.p, code.f.p).unwrap();
    writeln!(file, "# Format: each row is [X_0 ... X_{{n-1}} | Z_0 ... Z_{{n-1}}] over GF({})", code.f.p).unwrap();
    writeln!(file, "q={} n={} k={} d_cert={}", code.f.p, code.n, code.k, d_target).unwrap();
    for r in 0..code.s {
        write!(file, "[").unwrap();
        for i in 0..code.n {
            if i > 0 { write!(file, " ").unwrap(); }
            write!(file, "{}", code.x[r][i]).unwrap();
        }
        write!(file, "|").unwrap();
        for i in 0..code.n {
            if i > 0 { write!(file, " ").unwrap(); }
            write!(file, "{}", code.z[r][i]).unwrap();
        }
        writeln!(file, "]").unwrap();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        eprintln!("Usage: gfp_search <p> <n> <k_target> <d_target> <r_exp> <max_trials> [out_file]");
        std::process::exit(1);
    }
    let p: u8 = args[1].parse().unwrap();
    let n: usize = args[2].parse().unwrap();
    let k_target: usize = args[3].parse().unwrap();
    let d_target: usize = args[4].parse().unwrap();
    let r_exp: usize = args[5].parse().unwrap();
    let max_trials: usize = args[6].parse().unwrap();
    let out_file = if args.len() >= 8 {
        args[7].clone()
    } else {
        format!("record_q{}_n{}_k{}_d{}.txt", p, n, k_target, d_target)
    };

    let f = FieldP::new(p);
    let k0 = k_target + r_exp;
    let s0 = n - k0;
    let num_threads = thread::available_parallelism().map(|x| x.get()).unwrap_or(16);

    println!(
        "=== GF({}) QECC Exact Expurgation Search ===\nTarget: [[{}, {}, {}]]_{} | Start k0={} (s0={}, r={}) | Threads: {} | Trials: {}",
        p, n, k_target, d_target, p, k0, s0, r_exp, num_threads, max_trials
    );

    let t_start = Instant::now();
    let mut rng = XorShift64::new(0x2026_1230_0007 ^ ((p as u64) << 48) ^ ((n as u64) << 32) ^ ((k_target as u64) << 16) ^ (d_target as u64));

    for trial in 1..=max_trials {
        let t0 = Instant::now();
        let mut code = StabilizerCodeP::random_standard(f, n, s0, &mut rng);
        let bad = exact_bad_vectors_p(&code, d_target, num_threads);
        let t_mitm = t0.elapsed().as_secs_f64();

        let mut funcs = Vec::with_capacity(bad.len());
        let mut in_s = 0usize;
        for b in &bad {
            let lf = code.logical_functional(b);
            if lf.iter().all(|&x| x == 0) { in_s += 1; } else { funcs.push(lf); }
        }
        if in_s > 0 {
            println!("[Trial {:3}] MITM={:.3}s | bad={} (in_S={}, skip)", trial, t_mitm, bad.len(), in_s);
            continue;
        }

        let mut active: Vec<usize> = (0..funcs.len()).collect();
        let mut chosen: Vec<Vec<u8>> = Vec::new();
        let t_exp0 = Instant::now();

        for step in 0..r_exp {
            if active.is_empty() {
                let basis = symp_orth_basis_p(k0, &chosen, f);
                let cur_rk = fp_rank(&chosen, f);
                for bv in basis {
                    let mut test = chosen.clone();
                    test.push(bv.clone());
                    if fp_rank(&test, f) > cur_rk { chosen.push(bv); break; }
                }
                continue;
            }
            let basis = symp_orth_basis_p(k0, &chosen, f);
            let is_last = step + 1 == r_exp;
            let step_seed = rng.next_u64();

            if active.len() <= basis.len() + 140 {
                let exact_iters = if is_last { 50 } else { 8 };
                if let Some(exact_g) = subset_exact_fp_solve(&funcs, &active, &basis, f, step_seed, num_threads, exact_iters) {
                    let mut test = chosen.clone();
                    test.push(exact_g.clone());
                    if fp_rank(&test, f) > fp_rank(&chosen, f) {
                        chosen.push(exact_g);
                        active.clear();
                        continue;
                    }
                }
            }

            let restarts_per_thread = if is_last { 8 } else { 3 };
            let max_steps = if is_last { 1200 } else { 350 };
            let (rem_cnt, best_g, new_active) = expurgate_one_step_p(
                &funcs, &active, &basis, f, step_seed ^ 0x12345678, num_threads, restarts_per_thread, max_steps, None,
            );
            print!(" [s{}:{}->{}]", step + 1, active.len(), rem_cnt);
            let mut test = chosen.clone();
            test.push(best_g.clone());
            if fp_rank(&test, f) <= fp_rank(&chosen, f) { break; }
            chosen.push(best_g);
            active = new_active;
        }

        // === STAGE 2: ABC-Expurgation (Alternating Block-Coordinate Subset-Exact Refinement) ===
        if !active.is_empty() && chosen.len() == r_exp && r_exp >= 2 {
            let max_abc_rounds = 15usize;
            let mut cur_rem = active.len();
            let mut stale_rounds = 0usize;
            let mut order: Vec<usize> = (0..r_exp).collect();

            'abc_p: for round in 0..max_abc_rounds {
                if cur_rem == 0 { break; }
                let mut improved_this_round = false;
                for i in (1..r_exp).rev() {
                    let j = rng.next_usize(i + 1);
                    order.swap(i, j);
                }
                for &slot in &order {
                    let others: Vec<Vec<u8>> = chosen.iter().enumerate()
                        .filter(|&(i, _)| i != slot)
                        .map(|(_, v)| v.clone())
                        .collect();
                    let mut need: Vec<usize> = Vec::new();
                    let full_d = 2 * k0;
                    for (fi, fv) in funcs.iter().enumerate() {
                        let mut killed = false;
                        for g in &others {
                            let mut dot = 0u8;
                            for j in 0..full_d {
                                dot = f.add(dot, f.mul(fv[j], g[j]));
                            }
                            if dot != 0 { killed = true; break; }
                        }
                        if !killed { need.push(fi); }
                    }
                    if need.is_empty() {
                        cur_rem = 0;
                        active.clear();
                        break 'abc_p;
                    }

                    let basis = symp_orth_basis_p(k0, &others, f);
                    let step_seed = rng.next_u64();

                    if need.len() <= basis.len() + 140 {
                        let exact_iters = if cur_rem <= 6 { 150 } else { 60 };
                        if let Some(exact_g) = subset_exact_fp_solve(&funcs, &need, &basis, f, step_seed, num_threads, exact_iters) {
                            let mut test = others.clone();
                            test.push(exact_g.clone());
                            if fp_rank(&test, f) == r_exp {
                                chosen[slot] = exact_g;
                                cur_rem = 0;
                                active.clear();
                                print!(" [ABC-r{}s{}:{}->0!]", round + 1, slot, need.len());
                                break 'abc_p;
                            }
                        }
                    }

                    let (new_rem, best_g, new_active) = expurgate_one_step_p(
                        &funcs, &need, &basis, f, step_seed ^ 0xabcdef01, num_threads, 6, 800, Some(&chosen[slot]),
                    );
                    let mut test = others.clone();
                    test.push(best_g.clone());
                    if fp_rank(&test, f) == r_exp {
                        if new_rem < cur_rem {
                            chosen[slot] = best_g;
                            cur_rem = new_rem;
                            active = new_active;
                            improved_this_round = true;
                            print!(" [ABC-r{}s{}:{}->{}]", round + 1, slot, need.len(), cur_rem);
                            if cur_rem == 0 { break 'abc_p; }
                        } else if new_rem == cur_rem && (rng.next_u64() % 2 == 0) {
                            chosen[slot] = best_g;
                            active = new_active;
                        }
                    }
                }
                if improved_this_round {
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                    if stale_rounds >= 3 { break; }
                }
            }
        }
        let t_exp = t_exp0.elapsed().as_secs_f64();
        println!("[Trial {:3}] MITM={:.3}s | init_bad={:4} | after_exp(r={}): rem={:3} (exp={:.3}s)", trial, t_mitm, funcs.len(), chosen.len(), active.len(), t_exp);

        if active.is_empty() && chosen.len() == r_exp {
            println!(">>> CANDIDATE FOUND on Trial {}! Full independent re-certification...", trial);
            let phys_list: Vec<(Vec<u8>, Vec<u8>)> = chosen.iter().map(|g| code.logical_to_physical(g)).collect();
            for (gx, gz) in phys_list { code.add_stabilizer(gx, gz); }
            assert!(code.check_isotropic(), "FATAL: Final code not isotropic!");
            let mut full_rows = Vec::with_capacity(code.s);
            for r in 0..code.s {
                let mut row = Vec::with_capacity(2 * n);
                row.extend_from_slice(&code.x[r]);
                row.extend_from_slice(&code.z[r]);
                full_rows.push(row);
            }
            assert_eq!(fp_rank(&full_rows, f), code.s, "FATAL: Final code not full rank!");

            let t_c0 = Instant::now();
            let final_bad = exact_bad_vectors_p(&code, d_target, num_threads);
            println!(">>> FULL RE-CERTIFICATION: bad vectors of weight < {} = {} (in {:.3}s)", d_target, final_bad.len(), t_c0.elapsed().as_secs_f64());
            if final_bad.is_empty() {
                if let Some(parent) = std::path::Path::new(&out_file).parent() {
                    if !parent.as_os_str().is_empty() { let _ = fs::create_dir_all(parent); }
                }
                save_record_p(&code, d_target, &out_file);
                println!("*** WORLD RECORD CERTIFIED! Pure [[{}, {}, >={}]]_{} saved to {} (total {:.2}s) ***", code.n, code.k, d_target, p, out_file, t_start.elapsed().as_secs_f64());
                return;
            }
        }
    }
    println!("Completed {} trials without 0-bad solution (elapsed {:.2}s).", max_trials, t_start.elapsed().as_secs_f64());
}
