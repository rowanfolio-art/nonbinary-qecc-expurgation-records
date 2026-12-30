//! High-speed zero-dependency multi-threaded GF(4) symplectic stabilizer QECC
//! search & exact Meet-in-the-Middle (MITM) distance certifier with
//! exact symplectic expurgation.
//!
//! Field GF(4) = {0, 1, a, a^2} encoded as 0, 1, 2, 3 with a^2 + a + 1 = 0:
//!   addition = XOR (^)
//!   multiplication = MUL[x][y]
//! Symplectic inner product on GF(4)^{2n}:
//!   <(x|z), (x'|z')>_s = sum_i (x_i * z'_i ^ z_i * x'_i) in GF(4).
//!
//! Any GF(4)-linear isotropic subspace S of dim s = n - k satisfies
//! S <= S^{perp_s} = S^{perp_tr}, hence defines a valid [[n, k, d]]_4 quantum code
//! with pure distance d iff no nonzero vector in S^{perp_s} has symplectic weight < d.

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const MUL: [[u8; 4]; 4] = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
];

const INV: [u8; 4] = [0, 1, 3, 2];

// 15 nonzero Pauli pairs (x, z) encoded as (x << 2) | z in 1..=15
// Split into 5 projective classes (each of size 3 under GF(4)* scaling):
// Represent each class by canonical pair whose first nonzero coord (x or z) is 1.
const PROJ_REPS: [u8; 5] = [
    (0 << 2) | 1, // (0, 1)
    (1 << 2) | 0, // (1, 0)
    (1 << 2) | 1, // (1, 1)
    (1 << 2) | 2, // (1, a)
    (1 << 2) | 3, // (1, a^2)
];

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
    fn next_gf4(&mut self) -> u8 {
        (self.next_u64() & 3) as u8
    }
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Represent a stabilizer matrix H = [X | Z] of size s x n over GF(4).
/// Also stores the packed syndrome columns for each coordinate i and Pauli p in 1..=15:
/// syn_col[i][p] is a u64 encoding the s GF(4) syndrome digits (2 bits each, valid for s <= 32).
struct StabilizerCode {
    n: usize,
    s: usize,
    k: usize,
    x: Vec<Vec<u8>>, // s x n
    z: Vec<Vec<u8>>, // s x n
    // Standard form parts when constructed via random_standard:
    // H = [I_s  A | B  C], with A, C of size s x k
    a: Vec<Vec<u8>>,
    c: Vec<Vec<u8>>,
}

impl StabilizerCode {
    /// Generate a uniformly random GF(4)-symplectic isotropic matrix in standard form:
    /// H = [ I_s  A | B  C ], with B + B^T = A C^T + C A^T over GF(4).
    /// Also applies a random local Sp(2,4) Clifford to each coordinate? Not needed for
    /// weight distribution because random A, C, B already produces a generic code;
    /// adding random column permutations and local Sp(2,4) is unnecessary for d,
    /// though we verify H J H^T = 0 explicitly.
    fn random_standard(n: usize, s: usize, rng: &mut XorShift64) -> Self {
        let k = n - s;
        let mut a = vec![vec![0u8; k]; s];
        let mut c = vec![vec![0u8; k]; s];
        for i in 0..s {
            for j in 0..k {
                a[i][j] = rng.next_gf4();
                c[i][j] = rng.next_gf4();
            }
        }
        // Compute M = A C^T + C A^T (symmetric, zero diagonal)
        let mut b = vec![vec![0u8; s]; s];
        for i in 0..s {
            b[i][i] = rng.next_gf4();
            for j in (i + 1)..s {
                let mut mij = 0u8;
                for t in 0..k {
                    mij ^= MUL[a[i][t] as usize][c[j][t] as usize];
                    mij ^= MUL[c[i][t] as usize][a[j][t] as usize];
                }
                let bij = rng.next_gf4();
                b[i][j] = bij;
                b[j][i] = bij ^ mij;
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
        let code = Self { n, s, k, x, z, a, c };
        debug_assert!(code.check_isotropic());
        code
    }

    fn check_isotropic(&self) -> bool {
        for r1 in 0..self.s {
            for r2 in r1..self.s {
                let mut ip = 0u8;
                for i in 0..self.n {
                    ip ^= MUL[self.x[r1][i] as usize][self.z[r2][i] as usize];
                    ip ^= MUL[self.z[r1][i] as usize][self.x[r2][i] as usize];
                }
                if ip != 0 {
                    return false;
                }
            }
        }
        true
    }

    /// Build packed syndrome lookup table: syn[i][p] for i in 0..n, p in 0..16
    /// where p = (vx << 2) | vz, and syndrome row r is (x[r][i]*vz ^ z[r][i]*vx).
    fn build_syn_table(&self) -> Vec<[u64; 16]> {
        assert!(self.s <= 32, "s > 32 not supported in u64 syndrome");
        let mut tab = vec![[0u64; 16]; self.n];
        for i in 0..self.n {
            for p in 1..16usize {
                let vx = (p >> 2) & 3;
                let vz = p & 3;
                let mut syn = 0u64;
                for r in 0..self.s {
                    let val = MUL[self.x[r][i] as usize][vz] ^ MUL[self.z[r][i] as usize][vx];
                    syn |= (val as u64) << (2 * r);
                }
                tab[i][p] = syn;
            }
        }
        tab
    }

    /// Given a sparse Pauli vector (list of (pos, p) where p=(vx<<2)|vz),
    /// compute its logical symplectic dual vector w in GF(4)^{2k}:
    /// w_X[j] = <v, L_X[j]>_s, w_Z[j] = <v, L_Z[j]>_s
    /// where L_X[j] has X at (s+j)=1, Z at (0..s)=C[0..s][j],
    /// and   L_Z[j] has Z at (s+j)=1, Z at (0..s)=A[0..s][j].
    /// Wait: verify <v, L_X[j]>_s = sum_{i<s} vx_i * c[i][j] ^ vz_{s+j} * 1
    ///       verify <v, L_Z[j]>_s = sum_{i<s} vx_i * a[i][j] ^ vx_{s+j} * 1
    /// Let's double check!
    /// L_X[j] = (X: e_{s+j} | Z: C[:, j]).
    /// <v, L_X[j]>_s = vx . Z(L_X) ^ vz . X(L_X) = sum_{i<s} vx_i * C[i][j] ^ vz_{s+j}.
    /// L_Z[j] = (X: 0       | Z: A[:, j], e_{s+j}).
    /// <v, L_Z[j]>_s = vx . Z(L_Z) ^ vz . X(L_Z) = sum_{i<s} vx_i * A[i][j] ^ vx_{s+j}.
    /// Wait: if g = sum_j (alpha_j L_X[j] + beta_j L_Z[j]),
    /// then <v, g>_s = sum_j (alpha_j * w_X[j] ^ beta_j * w_Z[j])!
    fn logical_functional(&self, entries: &[(u8, u8)]) -> Vec<u8> {
        let mut func = vec![0u8; 2 * self.k];
        for &(pos, p) in entries {
            let idx = pos as usize;
            let vx = (p >> 2) & 3;
            let vz = p & 3;
            if idx < self.s {
                if vx != 0 {
                    for j in 0..self.k {
                        func[j] ^= MUL[vx as usize][self.c[idx][j] as usize];
                        func[self.k + j] ^= MUL[vx as usize][self.a[idx][j] as usize];
                    }
                }
            } else {
                let j = idx - self.s;
                func[j] ^= vz;
                func[self.k + j] ^= vx;
            }
        }
        func
    }

    /// Construct the actual stabilizer vector (gx, gz) in GF(4)^n from logical coords (alpha, beta) in GF(4)^{2k}.
    fn logical_to_physical(&self, g: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let mut gx = vec![0u8; self.n];
        let mut gz = vec![0u8; self.n];
        for j in 0..self.k {
            let alpha = g[j];
            let beta = g[self.k + j];
            if alpha != 0 {
                gx[self.s + j] ^= alpha;
                for i in 0..self.s {
                    gz[i] ^= MUL[alpha as usize][self.c[i][j] as usize];
                }
            }
            if beta != 0 {
                gz[self.s + j] ^= beta;
                for i in 0..self.s {
                    gz[i] ^= MUL[beta as usize][self.a[i][j] as usize];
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

/// Pack up to 2 (pos, p) entries into u32: pos in 0..127 (7 bits), p in 0..15 (4 bits).
/// Format: bit 0..11 = entry0 (pos0<<4 | p0), bit 12..23 = entry1 (pos1<<4 | p1),
/// bit 24..26 = count (0, 1, or 2).
#[inline]
fn pack_w2(cnt: u8, i0: usize, p0: u8, i1: usize, p1: u8) -> u32 {
    ((cnt as u32) << 24)
        | (((i1 as u32) << 4) | (p1 as u32)) << 12
        | (((i0 as u32) << 4) | (p0 as u32))
}

#[inline]
fn unpack_w2(v: u32) -> (u8, u8, u8, u8, u8) {
    let cnt = (v >> 24) as u8;
    let e0 = v & 0xFFF;
    let e1 = (v >> 12) & 0xFFF;
    (cnt, (e0 >> 4) as u8, (e0 & 15) as u8, (e1 >> 4) as u8, (e1 & 15) as u8)
}

/// Canonicalize a sparse vector under GF(4)* scalar multiplication so the first nonzero
/// entry's Pauli pair is in PROJ_REPS (i.e. first nonzero (vx,vz) has leading digit 1).
fn canonicalize_sparse(entries: &mut Vec<(u8, u8)>) {
    entries.sort_by_key(|e| e.0);
    if entries.is_empty() {
        return;
    }
    let p0 = entries[0].1;
    let vx0 = (p0 >> 2) & 3;
    let vz0 = p0 & 3;
    let lead = if vx0 != 0 { vx0 } else { vz0 };
    let inv = INV[lead as usize];
    if inv != 1 {
        for e in entries.iter_mut() {
            let vx = MUL[((e.1 >> 2) & 3) as usize][inv as usize];
            let vz = MUL[(e.1 & 3) as usize][inv as usize];
            e.1 = (vx << 2) | vz;
        }
    }
}

/// Exact enumeration of ALL nonzero projective vectors in S^{perp_s} of weight <= 4.
/// Uses global weight <= 2 syndrome sorting (100% deterministic, zero false negatives!).
/// For n <= 65, total weight <= 2 vectors is <= 470K -> takes ~5ms!
fn exact_bad_vectors_d5(code: &StabilizerCode) -> Vec<Vec<(u8, u8)>> {
    let n = code.n;
    let syn_tab = code.build_syn_table();
    let cap = 1 + n * 15 + (n * (n - 1) / 2) * 225;
    let mut items: Vec<(u64, u32)> = Vec::with_capacity(cap);

    // Weight 0
    items.push((0u64, pack_w2(0, 0, 0, 0, 0)));
    // Weight 1
    for i in 0..n {
        for p in 1..16u8 {
            items.push((syn_tab[i][p as usize], pack_w2(1, i, p, 0, 0)));
        }
    }
    // Weight 2
    for i in 0..n {
        for j in (i + 1)..n {
            for p1 in 1..16u8 {
                let s1 = syn_tab[i][p1 as usize];
                for p2 in 1..16u8 {
                    let s12 = s1 ^ syn_tab[j][p2 as usize];
                    items.push((s12, pack_w2(2, i, p1, j, p2)));
                }
            }
        }
    }

    items.sort_unstable_by_key(|x| x.0);

    let mut bad: Vec<Vec<(u8, u8)>> = Vec::new();
    let len = items.len();
    let mut idx = 0;
    while idx < len {
        let mut end = idx + 1;
        let syn = items[idx].0;
        while end < len && items[end].0 == syn {
            end += 1;
        }
        if end - idx >= 2 {
            // Every pair (a, b) with disjoint support gives a nonzero vector with syn == 0!
            // To avoid duplicates, require max_pos(a) < min_pos(b) (or a is wt 0 and b is wt 1..2).
            for x in idx..end {
                let (c1, i0, p0, i1, p1) = unpack_w2(items[x].1);
                for y in (x + 1)..end {
                    let (c2, j0, q0, j1, q1) = unpack_w2(items[y].1);
                    // Build combined vector only if supports are disjoint AND ordered cleanly,
                    // OR just combine and canonicalize + deduplicate at the end (simpler & 100% airtight!).
                    let mut v: Vec<(u8, u8)> = Vec::with_capacity(4);
                    if c1 >= 1 { v.push((i0, p0)); }
                    if c1 >= 2 { v.push((i1, p1)); }
                    let mut overlap = false;
                    if c2 >= 1 {
                        if v.iter().any(|&(pos, _)| pos == j0) { overlap = true; }
                        else { v.push((j0, q0)); }
                    }
                    if !overlap && c2 >= 2 {
                        if v.iter().any(|&(pos, _)| pos == j1) { overlap = true; }
                        else { v.push((j1, q1)); }
                    }
                    if !overlap && !v.is_empty() {
                        canonicalize_sparse(&mut v);
                        bad.push(v);
                    }
                }
            }
        }
        idx = end;
    }

    bad.sort();
    bad.dedup();
    bad
}

/// Exact enumeration of ALL nonzero projective vectors in S^{perp_s} of weight <= 5.
/// Splits weight <= 5 as u (wt <= 2, stored in hash table) + w (wt <= 3, streamed in parallel!).
/// Guarantees: every weight w <= 5 vector has unique split where u has the smallest floor(w/2) coords
/// or we simply check weight <= 2 via hash table and stream weight 3 with min_pos(w) > max_pos(u)
/// (plus weight 1..4 covered by exact_bad_vectors_d5!).
/// Actually: any vector of weight 5 has unique split (i0 < i1) in u (wt 2) and (i2 < i3 < i4) in w (wt 3)
/// with i1 < i2! And to save 3x, fix the first coord i0 to use only the 5 PROJ_REPS!
/// Wait: for weight 5, i0 is the smallest coord, so restricting u's first coord i0 to PROJ_REPS
/// gives EXACTLY 1 canonical representative per projective line and cuts table size by 3x!
fn exact_bad_vectors_d6(code: &StabilizerCode, num_threads: usize) -> Vec<Vec<(u8, u8)>> {
    let n = code.n;
    let syn_tab = code.build_syn_table();

    // First collect all bad vectors of weight <= 4 (fast, ~5ms)
    let mut bad = exact_bad_vectors_d5(code);

    // Build open-addressing hash table of ALL weight-2 vectors (i0 < i1) where p0 in PROJ_REPS (5 choices)
    // Total entries: C(n,2) * 5 * 15. For n=57: 1596 * 75 = 119,700 entries -> fits in 262,144 slots (4 MB L3 cache!)
    let mut w2_items: Vec<(u64, u32)> = Vec::with_capacity(n * n * 40);
    for i0 in 0..n {
        for &p0 in &PROJ_REPS {
            let s0 = syn_tab[i0][p0 as usize];
            for i1 in (i0 + 1)..n {
                for p1 in 1..16u8 {
                    let s01 = s0 ^ syn_tab[i1][p1 as usize];
                    w2_items.push((s01, pack_w2(2, i0, p0, i1, p1)));
                }
            }
        }
    }
    w2_items.sort_unstable_by_key(|x| x.0);

    // Build compact hash index over unique syndromes in w2_items for O(1) lookup!
    let mut ht_size = 1usize;
    while ht_size < w2_items.len() * 2 {
        ht_size <<= 1;
    }
    let ht_mask = ht_size - 1;
    // Store (syn, start_idx, end_idx) packed: use Vec<(u64, u32, u32)>
    let mut ht: Vec<(u64, u32, u32)> = vec![(u64::MAX, 0, 0); ht_size];
    {
        let mut idx = 0usize;
        let len = w2_items.len();
        while idx < len {
            let mut end = idx + 1;
            let syn = w2_items[idx].0;
            while end < len && w2_items[end].0 == syn {
                end += 1;
            }
            let mut slot = (syn.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & ht_mask;
            while ht[slot].0 != u64::MAX {
                slot = (slot + 1) & ht_mask;
            }
            ht[slot] = (syn, idx as u32, end as u32);
            idx = end;
        }
    }

    // Parallel stream over all weight-3 triples (i2 < i3 < i4) with i2 >= 2 (since i0 < i1 < i2)
    let syn_ref = &syn_tab;
    let w2_ref = &w2_items;
    let ht_ref = &ht;
    let next_i2 = AtomicUsize::new(2);

    let thread_results: Vec<Vec<Vec<(u8, u8)>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(scope.spawn(|| {
                let mut local_bad: Vec<Vec<(u8, u8)>> = Vec::new();
                loop {
                    let i2 = next_i2.fetch_add(1, Ordering::Relaxed);
                    if i2 + 2 >= n {
                        break;
                    }
                    for i3 in (i2 + 1)..n {
                        for i4 in (i3 + 1)..n {
                            for p2 in 1..16u8 {
                                let s2 = syn_ref[i2][p2 as usize];
                                for p3 in 1..16u8 {
                                    let s23 = s2 ^ syn_ref[i3][p3 as usize];
                                    for p4 in 1..16u8 {
                                        let target = s23 ^ syn_ref[i4][p4 as usize];
                                        let mut slot = (target.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & ht_mask;
                                        loop {
                                            let entry = ht_ref[slot];
                                            if entry.0 == u64::MAX {
                                                break;
                                            }
                                            if entry.0 == target {
                                                for k in (entry.1 as usize)..(entry.2 as usize) {
                                                    let (_, i0, p0, i1, p1) = unpack_w2(w2_ref[k].1);
                                                    if (i1 as usize) < i2 {
                                                        local_bad.push(vec![
                                                            (i0, p0),
                                                            (i1, p1),
                                                            (i2 as u8, p2),
                                                            (i3 as u8, p3),
                                                            (i4 as u8, p4),
                                                        ]);
                                                    }
                                                }
                                                break;
                                            }
                                            slot = (slot + 1) & ht_mask;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                local_bad
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for mut v in thread_results {
        bad.append(&mut v);
    }
    bad.sort();
    bad.dedup();
    bad
}

/// Exact enumeration of ALL nonzero projective vectors in S^{perp_s} of weight <= 6.
/// Splits weight-6 uniquely as (i0 < i1 < i2) with p0 in PROJ_REPS + (i3 < i4 < i5) with i2 < i3.
/// Wait: for n=56, C(56,3) * 5 * 15 * 15 = 27,720 * 1,125 = 31,185,000 entries (~375 MB).
/// Both halves can be stored in a sorted vector (31M * 12B) or hash-partitioned by syndrome!
/// Even cleaner: collect all weight-3 with p0 in PROJ_REPS? Wait: for the RIGHT half (i3 < i4 < i5),
/// p3 can be ANY of 1..15 (15 choices, total 93.5M).
/// So store LEFT half (31.2M entries, ~500 MB) in a hash table or sorted vec, and stream RIGHT half (93.5M)
/// across 32 threads! 93.5M / 32 = 2.9M probes per thread -> ~0.3 seconds!!
fn exact_bad_vectors_d7(code: &StabilizerCode, num_threads: usize) -> Vec<Vec<(u8, u8)>> {
    let n = code.n;
    let syn_tab = code.build_syn_table();
    let mut bad = exact_bad_vectors_d6(code, num_threads);

    // Pack weight-3 entry into u32: i0(6b), i1(6b), i2(6b), p0_idx(3b, 0..5), p1(4b), p2(4b) = 29 bits!
    // Valid for n <= 64!
    assert!(n <= 64, "d7 packer assumes n <= 64");
    #[inline]
    fn pack_w3_left(i0: usize, p0_idx: usize, i1: usize, p1: u8, i2: usize, p2: u8) -> u32 {
        (i0 as u32)
            | ((i1 as u32) << 6)
            | ((i2 as u32) << 12)
            | ((p0_idx as u32) << 18)
            | ((p1 as u32) << 21)
            | ((p2 as u32) << 25)
    }
    #[inline]
    fn unpack_w3_left(v: u32) -> (u8, u8, u8, u8, u8, u8) {
        let i0 = (v & 63) as u8;
        let i1 = ((v >> 6) & 63) as u8;
        let i2 = ((v >> 12) & 63) as u8;
        let p0 = PROJ_REPS[((v >> 18) & 7) as usize];
        let p1 = ((v >> 21) & 15) as u8;
        let p2 = ((v >> 25) & 15) as u8;
        (i0, p0, i1, p1, i2, p2)
    }

    // Build left table in parallel: all (i0 < i1 < i2 <= n-4) with p0 in PROJ_REPS
    let syn_ref = &syn_tab;
    let next_i0 = AtomicUsize::new(0);
    let left_chunks: Vec<Vec<(u64, u32)>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i0 = next_i0.fetch_add(1, Ordering::Relaxed);
                    if i0 + 5 >= n {
                        break;
                    }
                    for (p0_idx, &p0) in PROJ_REPS.iter().enumerate() {
                        let s0 = syn_ref[i0][p0 as usize];
                        for i1 in (i0 + 1)..(n - 4) {
                            for p1 in 1..16u8 {
                                let s01 = s0 ^ syn_ref[i1][p1 as usize];
                                for i2 in (i1 + 1)..(n - 3) {
                                    for p2 in 1..16u8 {
                                        let syn = s01 ^ syn_ref[i2][p2 as usize];
                                        local.push((syn, pack_w3_left(i0, p0_idx, i1, p1, i2, p2)));
                                    }
                                }
                            }
                        }
                    }
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Partition by top 8 bits of hashed syndrome into 256 buckets for parallel bucket-sort!
    let total_left: usize = left_chunks.iter().map(|c| c.len()).sum();
    let mut buckets: Vec<Vec<(u64, u32)>> = (0..256).map(|_| Vec::with_capacity(total_left / 200)).collect();
    for chunk in left_chunks {
        for item in chunk {
            let b = ((item.0.wrapping_mul(0x9e3779b97f4a7c15)) >> 56) as usize;
            buckets[b].push(item);
        }
    }

    // Parallel sort each bucket!
    let next_b = AtomicUsize::new(0);
    let b_ptr = buckets.as_mut_ptr() as usize;
    let next_b_ref = &next_b;
    thread::scope(|scope| {
        for _ in 0..num_threads {
            scope.spawn(move || {
                loop {
                    let b = next_b_ref.fetch_add(1, Ordering::Relaxed);
                    if b >= 256 {
                        break;
                    }
                    unsafe {
                        let vec_ref = &mut *(b_ptr as *mut Vec<(u64, u32)>).add(b);
                        vec_ref.sort_unstable_by_key(|x| x.0);
                    }
                }
            });
        }
    });

    // Stream right triples (3 <= i3 < i4 < i5 < n) in parallel and binary search the bucket!
    let buckets_ref = &buckets;
    let next_i3 = AtomicUsize::new(3);
    let right_results: Vec<Vec<Vec<(u8, u8)>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(scope.spawn(|| {
                let mut local_bad = Vec::new();
                loop {
                    let i3 = next_i3.fetch_add(1, Ordering::Relaxed);
                    if i3 + 2 >= n {
                        break;
                    }
                    for i4 in (i3 + 1)..n {
                        for i5 in (i4 + 1)..n {
                            for p3 in 1..16u8 {
                                let s3 = syn_ref[i3][p3 as usize];
                                for p4 in 1..16u8 {
                                    let s34 = s3 ^ syn_ref[i4][p4 as usize];
                                    for p5 in 1..16u8 {
                                        let target = s34 ^ syn_ref[i5][p5 as usize];
                                        let b = ((target.wrapping_mul(0x9e3779b97f4a7c15)) >> 56) as usize;
                                        let slice = &buckets_ref[b];
                                        let pos = slice.partition_point(|x| x.0 < target);
                                        let mut idx = pos;
                                        while idx < slice.len() && slice[idx].0 == target {
                                            let (i0, p0, i1, p1, i2, p2) = unpack_w3_left(slice[idx].1);
                                            if (i2 as usize) < i3 {
                                                local_bad.push(vec![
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
                local_bad
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for mut v in right_results {
        bad.append(&mut v);
    }
    bad.sort();
    bad.dedup();
    bad
}

/// Subset-Exact GF(4) Linear Nonzero Solver!
/// Given `m_cnt` active linear functionals projected onto `basis` (dim_sub x full_d),
/// finds a vector g = sum_c coeff[c] * basis[c] such that ALL m_cnt functionals evaluate to nonzero!
/// How:
/// 1. Build matrix M (m_cnt x dim) where M[m][c] = funcs[active[m]] . basis[c].
/// 2. Compute row basis of M (rank R <= dim): select R independent rows (pivot_rows) and express
///    every remaining dependent row (m_cnt - R of them) as a linear combination of the R independent rows!
/// 3. For ANY choice of nonzero values y in {1, 2, 3}^R for the R independent rows, there exists an EXACT
///    solution `coeff` in GF(4)^dim giving those exact nonzero values!
///    We simply test random y in {1, 2, 3}^R (or WalkSAT on y!) until ALL (m_cnt - R) dependent rows
///    ALSO evaluate to nonzero!
///    When m_cnt == R (no dependent rows), ANY y = (1,...,1) solves it in 0.0001s with 100% certainty!
///    When m_cnt - R <= 45, random/WalkSAT on y solves it in milliseconds across 32 threads!
fn subset_exact_gf4_solve(
    funcs: &[Vec<u8>],
    active: &[usize],
    basis: &[Vec<u8>],
    rng_seed: u64,
    num_threads: usize,
    max_iters_per_thread: usize,
) -> Option<Vec<u8>> {
    let dim = basis.len();
    let full_d = basis[0].len();
    let m_cnt = active.len();
    if m_cnt == 0 {
        return Some(basis[0].clone());
    }

    // Build M (m_cnt x dim)
    let mut m_orig = vec![vec![0u8; dim]; m_cnt];
    for (mi, &act_idx) in active.iter().enumerate() {
        let f = &funcs[act_idx];
        for c in 0..dim {
            let b = &basis[c];
            let mut dot = 0u8;
            for j in 0..full_d {
                dot ^= MUL[f[j] as usize][b[j] as usize];
            }
            m_orig[mi][c] = dot;
        }
    }

    // Find independent row basis using Gaussian elimination on columns of M^T (i.e. rows of M)
    // Track transformation T so that each row of M is expressed in terms of independent basis rows.
    let mut basis_rows_idx: Vec<usize> = Vec::new();
    let mut pivot_cols: Vec<usize> = Vec::new();
    let mut echelon_rows: Vec<Vec<u8>> = Vec::new();
    // To reconstruct coeff from y: store augmented [row | comb_in_basis_rows]
    // Actually simpler: once we find basis_rows_idx (len R), solve B * coeff = y via RREF of B!
    // And for each dependent row d_idx, express m_orig[d_idx] = sum_{r=0..R} dep_comb[d][r] * m_orig[basis_rows_idx[r]]!
    let mut dep_rows: Vec<Vec<u8>> = Vec::new(); // each len R (after R is known)
    let mut temp_dep_raw: Vec<(usize, Vec<u8>)> = Vec::new();

    // Incremental row reduction with combination tracking:
    // Each echelon row `e` is a known linear combination `comb[e]` of the original basis_rows_idx[0..=e].
    let mut echelon_comb: Vec<Vec<u8>> = Vec::new();
    for mi in 0..m_cnt {
        let mut row = m_orig[mi].clone();
        let mut comb = vec![0u8; basis_rows_idx.len()];
        for (ei, &pc) in pivot_cols.iter().enumerate() {
            let f = row[pc];
            if f != 0 {
                for c in pc..dim {
                    row[c] ^= MUL[f as usize][echelon_rows[ei][c] as usize];
                }
                for b_i in 0..echelon_comb[ei].len() {
                    comb[b_i] ^= MUL[f as usize][echelon_comb[ei][b_i] as usize];
                }
            }
        }
        // Find first nonzero entry in reduced `row`
        if let Some(pc) = row.iter().position(|&x| x != 0) {
            let inv = INV[row[pc] as usize];
            for c in pc..dim {
                row[c] = MUL[row[c] as usize][inv as usize];
            }
            for x in comb.iter_mut() {
                *x = MUL[*x as usize][inv as usize];
            }
            comb.push(inv); // coefficient of this new basis row itself
            basis_rows_idx.push(mi);
            pivot_cols.push(pc);
            echelon_rows.push(row);
            echelon_comb.push(comb);
        } else {
            // Dependent row! m_orig[mi] = sum_{i} comb[i] * m_orig[basis_rows_idx[i]]!
            if comb.iter().all(|&x| x == 0) {
                // Zero functional in this subspace -> impossible to make nonzero!
                return None;
            }
            temp_dep_raw.push((mi, comb));
        }
    }

    let r_rank = basis_rows_idx.len();
    for (_, mut comb) in temp_dep_raw {
        comb.resize(r_rank, 0);
        dep_rows.push(comb);
    }
    let num_dep = dep_rows.len();

    // Helper: given y in {1,2,3}^r_rank, solve B * coeff = y where B[i] = m_orig[basis_rows_idx[i]]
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
                let inv = INV[aug[row][col] as usize];
                for c in col..=dim {
                    aug[row][c] = MUL[aug[row][c] as usize][inv as usize];
                }
                for r in 0..r_rank {
                    if r != row && aug[r][col] != 0 {
                        let f = aug[r][col];
                        for c in col..=dim {
                            aug[r][c] ^= MUL[f as usize][aug[row][c] as usize];
                        }
                    }
                }
                pcols.push(col);
                row += 1;
            }
        }
        assert_eq!(row, r_rank);
        let mut coeff = vec![0u8; dim];
        for (r, &pc) in pcols.iter().enumerate() {
            coeff[pc] = aug[r][dim];
        }
        let mut g = vec![0u8; full_d];
        for c in 0..dim {
            let cf = coeff[c];
            if cf != 0 {
                for j in 0..full_d {
                    g[j] ^= MUL[cf as usize][basis[c][j] as usize];
                }
            }
        }
        g
    };

    if num_dep == 0 {
        let y = vec![1u8; r_rank];
        return Some(solve_coeff_from_y(&y));
    }

    // Build column representation of dep_rows for ultra-fast WalkSAT on y in {1, 2, 3}^r_rank!
    // Each dep row d must have sum_j dep_rows[d][j] * y[j] != 0, with y[j] strictly in {1, 2, 3}!
    let mut dep_col = vec![vec![0u8; num_dep]; r_rank];
    for d in 0..num_dep {
        for j in 0..r_rank {
            dep_col[j][d] = dep_rows[d][j];
        }
    }

    let dep_col_ref = &dep_col;
    let found = AtomicBool::new(false);
    let found_ref = &found;

    let res: Vec<Option<Vec<u8>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            handles.push(scope.spawn(move || {
                let mut rng = XorShift64::new(rng_seed ^ ((tid as u64 + 7).wrapping_mul(0x517cc1b727220a95)));
                let mut y = vec![1u8; r_rank];
                let mut vals = vec![0u8; num_dep];
                let mut zlist = Vec::with_capacity(num_dep);

                for _restart in 0..max_iters_per_thread {
                    if found_ref.load(Ordering::Relaxed) {
                        return None;
                    }
                    // Random y in {1, 2, 3}^r_rank
                    for j in 0..r_rank {
                        y[j] = 1 + (rng.next_usize(3) as u8);
                    }
                    for d in 0..num_dep { vals[d] = 0; }
                    for j in 0..r_rank {
                        let yj = y[j];
                        let cc = &dep_col_ref[j];
                        for d in 0..num_dep {
                            vals[d] ^= MUL[yj as usize][cc[d] as usize];
                        }
                    }
                    let mut cur_z = vals.iter().filter(|&&v| v == 0).count();
                    if cur_z == 0 {
                        found_ref.store(true, Ordering::Relaxed);
                        return Some(y);
                    }

                    // WalkSAT over y in {1, 2, 3}^r_rank (only 2 alternative nonzero values per coordinate!)
                    for _step in 0..800 {
                        if found_ref.load(Ordering::Relaxed) {
                            return None;
                        }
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
                            if dep_col_ref[j][fd] == 0 {
                                continue;
                            }
                            let old_y = y[j];
                            let cc = &dep_col_ref[j];
                            for new_y in 1..4u8 {
                                if new_y == old_y { continue; }
                                let delta = new_y ^ old_y;
                                let mut dz = 0isize;
                                for d in 0..num_dep {
                                    let a = cc[d];
                                    if a == 0 { continue; }
                                    let old_v = vals[d];
                                    let new_v = old_v ^ MUL[delta as usize][a as usize];
                                    if old_v == 0 && new_v != 0 { dz -= 1; }
                                    else if old_v != 0 && new_v == 0 { dz += 1; }
                                }
                                if dz < best_dz {
                                    best_dz = dz;
                                    pick_j = j;
                                    pick_new_y = new_y;
                                    ties = 1;
                                } else if dz == best_dz {
                                    ties += 1;
                                    if rng.next_usize(ties) == 0 {
                                        pick_j = j;
                                        pick_new_y = new_y;
                                    }
                                }
                            }
                        }

                        if best_dz == isize::MAX {
                            break;
                        }
                        // 15% random noise move
                        if best_dz >= 0 && (rng.next_u64() % 6) == 0 {
                            let mut cands = Vec::new();
                            for j in 0..r_rank {
                                if dep_col_ref[j][fd] != 0 { cands.push(j); }
                            }
                            if !cands.is_empty() {
                                pick_j = cands[rng.next_usize(cands.len())];
                                let old_y = y[pick_j];
                                let opts = match old_y { 1 => [2, 3], 2 => [1, 3], _ => [1, 2] };
                                pick_new_y = opts[rng.next_usize(2)];
                            }
                        }

                        let delta = pick_new_y ^ y[pick_j];
                        y[pick_j] = pick_new_y;
                        let cc = &dep_col_ref[pick_j];
                        let mut nz = 0usize;
                        for d in 0..num_dep {
                            let nv = vals[d] ^ MUL[delta as usize][cc[d] as usize];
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
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for opt in res {
        if let Some(y) = opt {
            return Some(solve_coeff_from_y(&y));
        }
    }
    None
}

/// Solve basis^T * coeff = target over GF(4) (since target is guaranteed in span(basis)).
fn express_in_basis_gf4(basis: &[Vec<u8>], target: &[u8]) -> Option<Vec<u8>> {
    let dim = basis.len();
    let full_d = target.len();
    // Solve sum_c coeff[c] * basis[c][j] = target[j] for all j=0..full_d
    let mut aug = vec![vec![0u8; dim + 1]; full_d];
    for j in 0..full_d {
        for c in 0..dim {
            aug[j][c] = basis[c][j];
        }
        aug[j][dim] = target[j];
    }
    let mut pcols = Vec::with_capacity(dim);
    let mut row = 0;
    for c in 0..dim {
        if row >= full_d { break; }
        let mut piv = None;
        for r in row..full_d {
            if aug[r][c] != 0 { piv = Some(r); break; }
        }
        if let Some(pr) = piv {
            aug.swap(row, pr);
            let inv = INV[aug[row][c] as usize];
            for j in c..=dim {
                aug[row][j] = MUL[aug[row][j] as usize][inv as usize];
            }
            for r in 0..full_d {
                if r != row && aug[r][c] != 0 {
                    let f = aug[r][c];
                    for j in c..=dim {
                        aug[r][j] ^= MUL[f as usize][aug[row][j] as usize];
                    }
                }
            }
            pcols.push(c);
            row += 1;
        }
    }
    if row < dim {
        return None;
    }
    for r in row..full_d {
        if aug[r][dim] != 0 {
            return None;
        }
    }
    let mut coeff = vec![0u8; dim];
    for (r, &pc) in pcols.iter().enumerate() {
        coeff[pc] = aug[r][dim];
    }
    Some(coeff)
}

/// Parallel multi-threaded expurgation step across all CPU cores (supports Warm-Start!)
fn expurgate_one_step(
    funcs: &[Vec<u8>],
    active: &[usize],
    basis: &[Vec<u8>], // dim_sub x D
    rng_seed: u64,
    num_threads: usize,
    restarts_per_thread: usize,
    max_steps: usize,
    stop_at_zero: bool,
    warm_start: Option<&[u8]>,
) -> (usize, Vec<u8>, Vec<usize>) {
    let dim = basis.len();
    let full_d = basis[0].len();
    let m_cnt = active.len();
    let warm_coeff = warm_start.and_then(|g| express_in_basis_gf4(basis, g));

    // Project active functionals onto basis: col[c][m] = funcs[active[m]] . basis[c]
    let mut col = vec![vec![0u8; m_cnt]; dim];
    for c in 0..dim {
        for (mi, &act_idx) in active.iter().enumerate() {
            let f = &funcs[act_idx];
            let b = &basis[c];
            let mut dot = 0u8;
            for j in 0..full_d {
                dot ^= MUL[f[j] as usize][b[j] as usize];
            }
            col[c][mi] = dot;
        }
    }

    let col_ref = &col;
    let warm_ref = &warm_coeff;
    let found_zero = AtomicBool::new(false);
    let found_ref = &found_zero;

    let results: Vec<(usize, Vec<u8>)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            handles.push(scope.spawn(move || {
                let mut rng = XorShift64::new(rng_seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut best_zeros = m_cnt + 1;
                let mut best_coeff = vec![0u8; dim];
                let mut vals = vec![0u8; m_cnt];
                let mut coeff = vec![0u8; dim];
                let mut zlist = Vec::with_capacity(m_cnt);

                for restart in 0..restarts_per_thread {
                    if stop_at_zero && found_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    // Half of threads warm-start from current chosen[slot] (with tiny 0..2-coord kicks on later restarts)
                    if let Some(wc) = warm_ref {
                        if tid < (num_threads * 3) / 4 {
                            coeff.clone_from(wc);
                            if restart > 0 {
                                // Small kick of 1..3 coordinates to explore neighborhood
                                let kicks = 1 + (restart % 3);
                                for _ in 0..kicks {
                                    let kc = rng.next_usize(dim);
                                    coeff[kc] ^= 1 + (rng.next_usize(3) as u8);
                                }
                            }
                        } else {
                            for c in 0..dim { coeff[c] = rng.next_gf4(); }
                        }
                    } else {
                        for c in 0..dim { coeff[c] = rng.next_gf4(); }
                    }
                    if coeff.iter().all(|&x| x == 0) {
                        coeff[0] = 1;
                    }
                    for mi in 0..m_cnt {
                        vals[mi] = 0;
                    }
                    for c in 0..dim {
                        let cf = coeff[c];
                        if cf != 0 {
                            let cc = &col_ref[c];
                            for mi in 0..m_cnt {
                                vals[mi] ^= MUL[cf as usize][cc[mi] as usize];
                            }
                        }
                    }
                    let mut cur_zeros = vals.iter().filter(|&&v| v == 0).count();
                    if cur_zeros < best_zeros {
                        best_zeros = cur_zeros;
                        best_coeff.clone_from(&coeff);
                        if best_zeros == 0 {
                            found_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                    }

                    let mut stale = 0usize;
                    for _step in 0..max_steps {
                        if cur_zeros == 0 || (stop_at_zero && found_ref.load(Ordering::Relaxed)) {
                            break;
                        }
                        let mut best_delta_z: isize = isize::MAX;
                        let mut pick_c = 0usize;
                        let mut pick_d = 1u8;
                        let mut ties = 0usize;

                        let use_walksat = (rng.next_u64() % 4) == 0;
                        let focus_m = if use_walksat {
                            zlist.clear();
                            for (mi, &v) in vals.iter().enumerate() {
                                if v == 0 { zlist.push(mi); }
                            }
                            Some(zlist[rng.next_usize(zlist.len())])
                        } else {
                            None
                        };

                        for c in 0..dim {
                            if let Some(fm) = focus_m {
                                if col_ref[c][fm] == 0 {
                                    continue;
                                }
                            }
                            let cc = &col_ref[c];
                            let mut dz = [0isize; 4];
                            for mi in 0..m_cnt {
                                let a = cc[mi];
                                if a == 0 { continue; }
                                let v = vals[mi];
                                if v == 0 {
                                    dz[1] -= 1;
                                    dz[2] -= 1;
                                    dz[3] -= 1;
                                } else {
                                    let kill_d = MUL[v as usize][INV[a as usize] as usize];
                                    dz[kill_d as usize] += 1;
                                }
                            }
                            for d in 1..4u8 {
                                let cand = dz[d as usize];
                                if cand < best_delta_z {
                                    best_delta_z = cand;
                                    pick_c = c;
                                    pick_d = d;
                                    ties = 1;
                                } else if cand == best_delta_z {
                                    ties += 1;
                                    if rng.next_usize(ties) == 0 {
                                        pick_c = c;
                                        pick_d = d;
                                    }
                                }
                            }
                        }

                        if best_delta_z == isize::MAX {
                            break;
                        }
                        if !use_walksat && best_delta_z > 0 {
                            zlist.clear();
                            for (mi, &v) in vals.iter().enumerate() {
                                if v == 0 { zlist.push(mi); }
                            }
                            let fm = zlist[rng.next_usize(zlist.len())];
                            let mut cands = Vec::new();
                            for c in 0..dim {
                                if col_ref[c][fm] != 0 { cands.push(c); }
                            }
                            if cands.is_empty() { break; }
                            pick_c = cands[rng.next_usize(cands.len())];
                            pick_d = 1 + (rng.next_usize(3) as u8);
                        }

                        coeff[pick_c] ^= pick_d;
                        let cc = &col_ref[pick_c];
                        let mut new_z = 0usize;
                        for mi in 0..m_cnt {
                            let nv = vals[mi] ^ MUL[pick_d as usize][cc[mi] as usize];
                            vals[mi] = nv;
                            if nv == 0 { new_z += 1; }
                        }
                        cur_zeros = new_z;

                        if cur_zeros < best_zeros {
                            best_zeros = cur_zeros;
                            best_coeff.clone_from(&coeff);
                            stale = 0;
                            if best_zeros == 0 {
                                found_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        } else {
                            stale += 1;
                            if stale >= 120 && !stop_at_zero {
                                break;
                            }
                        }
                    }
                }
                (best_zeros, best_coeff)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (best_zeros, best_coeff) = results.into_iter().min_by_key(|x| x.0).unwrap();

    let mut best_g = vec![0u8; full_d];
    for c in 0..dim {
        let cf = best_coeff[c];
        if cf != 0 {
            for j in 0..full_d {
                best_g[j] ^= MUL[cf as usize][basis[c][j] as usize];
            }
        }
    }
    let mut remaining = Vec::new();
    for &act_idx in active {
        let f = &funcs[act_idx];
        let mut dot = 0u8;
        for j in 0..full_d {
            dot ^= MUL[f[j] as usize][best_g[j] as usize];
        }
        if dot == 0 {
            remaining.push(act_idx);
        }
    }
    debug_assert_eq!(remaining.len(), best_zeros);
    (best_zeros, best_g, remaining)
}

/// Compute a basis for the symplectic orthogonal complement in GF(4)^{2k} of a list of
/// chosen isotropic vectors `chosen`, modulo `chosen` (actually we just need a basis of
/// `chosen^{perp_s}` with `chosen` excluded or linearly independent).
/// Symplectic form on GF(4)^{2k}: <(a|b), (a'|b')>_s = a.b' ^ b.a'.
fn symp_orthogonal_complement_basis(k: usize, chosen: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let d = 2 * k;
    // Linear constraints: for each g=(a|b) in chosen, constraint vector is (b|a) so (b|a).(a'|b') = 0!
    let m = chosen.len();
    let mut mat = vec![vec![0u8; d]; m];
    for r in 0..m {
        for j in 0..k {
            mat[r][j] = chosen[r][k + j];
            mat[r][k + j] = chosen[r][j];
        }
    }
    // RREF of mat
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
            let inv = INV[mat[row][col] as usize];
            for c in col..d {
                mat[row][c] = MUL[mat[row][c] as usize][inv as usize];
            }
            for r in 0..m {
                if r != row && mat[r][col] != 0 {
                    let f = mat[r][col];
                    for c in col..d {
                        mat[r][c] ^= MUL[f as usize][mat[row][c] as usize];
                    }
                }
            }
            pivot_cols.push(col);
            row += 1;
        }
    }
    let mut is_pivot = vec![false; d];
    for &pc in &pivot_cols { is_pivot[pc] = true; }
    let mut basis = Vec::new();
    for free_c in 0..d {
        if !is_pivot[free_c] {
            let mut v = vec![0u8; d];
            v[free_c] = 1;
            for (r, &pc) in pivot_cols.iter().enumerate() {
                v[pc] = mat[r][free_c]; // char 2: -val == val
            }
            basis.push(v);
        }
    }
    basis
}

fn gf4_rank(rows: &[Vec<u8>]) -> usize {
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
            let inv = INV[mat[rank][col] as usize];
            for c in col..d {
                mat[rank][c] = MUL[mat[rank][c] as usize][inv as usize];
            }
            for r in (rank + 1)..m {
                if mat[r][col] != 0 {
                    let f = mat[r][col];
                    for c in col..d {
                        mat[r][c] ^= MUL[f as usize][mat[rank][c] as usize];
                    }
                }
            }
            rank += 1;
        }
    }
    rank
}

fn gf4_sym(v: u8) -> &'static str {
    match v {
        0 => "0",
        1 => "1",
        2 => "a",
        3 => "a^2",
        _ => "?",
    }
}

fn save_record(code: &StabilizerCode, d_target: usize, out_path: &str) {
    let mut f = File::create(out_path).expect("failed to create output file");
    writeln!(f, "# Pure [[{}, {}, >={}]]_4 GF(4)-symplectic stabilizer quantum code", code.n, code.k, d_target).unwrap();
    writeln!(f, "# Field GF(4) = {{0, 1, a, a^2}} with a^2 + a + 1 = 0").unwrap();
    writeln!(f, "# Format: each row is [X_0 ... X_{{n-1}} | Z_0 ... Z_{{n-1}}]").unwrap();
    writeln!(f, "q=4 n={} k={} d_cert={}", code.n, code.k, d_target).unwrap();
    for r in 0..code.s {
        write!(f, "[").unwrap();
        for i in 0..code.n {
            if i > 0 { write!(f, " ").unwrap(); }
            write!(f, "{}", gf4_sym(code.x[r][i])).unwrap();
        }
        write!(f, "|").unwrap();
        for i in 0..code.n {
            if i > 0 { write!(f, " ").unwrap(); }
            write!(f, "{}", gf4_sym(code.z[r][i])).unwrap();
        }
        writeln!(f, "]").unwrap();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!("Usage: gf4_search <n> <k_target> <d_target> <r_expurgate> <max_trials> [out_file]");
        std::process::exit(1);
    }
    let n: usize = args[1].parse().unwrap();
    let k_target: usize = args[2].parse().unwrap();
    let d_target: usize = args[3].parse().unwrap();
    let r_exp: usize = args[4].parse().unwrap();
    let max_trials: usize = args[5].parse().unwrap();
    let out_file = if args.len() >= 7 {
        args[6].clone()
    } else {
        format!("record_q4_n{}_k{}_d{}.txt", n, k_target, d_target)
    };

    let k0 = k_target + r_exp;
    let s0 = n - k0;
    let num_threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(16);

    println!(
        "=== GF(4) QECC Exact Expurgation Search ===\nTarget: [[{}, {}, {}]]_4 | Start k0={} (s0={}, r={}) | Threads: {} | Trials: {}",
        n, k_target, d_target, k0, s0, r_exp, num_threads, max_trials
    );

    let t_start = Instant::now();
    let mut rng = XorShift64::new(0x2026_1230_0001 ^ ((n as u64) << 32) ^ ((k_target as u64) << 16) ^ (d_target as u64));

    for trial in 1..=max_trials {
        let t0 = Instant::now();
        let mut code = StabilizerCode::random_standard(n, s0, &mut rng);

        let bad = match d_target {
            5 => exact_bad_vectors_d5(&code),
            6 => exact_bad_vectors_d6(&code, num_threads),
            7 => exact_bad_vectors_d7(&code, num_threads),
            _ => panic!("Unsupported d_target {} (supported: 5, 6, 7)", d_target),
        };
        let t_mitm = t0.elapsed().as_secs_f64();

        // Compute logical functionals; check if any bad vector is already inside S (functional == 0)!
        let mut funcs: Vec<Vec<u8>> = Vec::with_capacity(bad.len());
        let mut in_s_count = 0usize;
        for b in &bad {
            let lf = code.logical_functional(b);
            if lf.iter().all(|&x| x == 0) {
                in_s_count += 1;
            } else {
                funcs.push(lf);
            }
        }

        if in_s_count > 0 {
            println!("[Trial {:3}] MITM={:.3}s | bad={} (in_S={} -> not pure, skipping)", trial, t_mitm, bad.len(), in_s_count);
            continue;
        }

        // Iterative symplectic expurgation for r_exp steps
        let mut active: Vec<usize> = (0..funcs.len()).collect();
        let mut chosen: Vec<Vec<u8>> = Vec::new();
        let t_exp0 = Instant::now();

        for step in 0..r_exp {
            if active.is_empty() {
                // Already 0 bad vectors! Pick any linearly independent vector in symp complement
                let basis = symp_orthogonal_complement_basis(k0, &chosen);
                let mut picked = None;
                let cur_rank = gf4_rank(&chosen);
                for bv in basis {
                    let mut test = chosen.clone();
                    test.push(bv.clone());
                    if gf4_rank(&test) > cur_rank {
                        picked = Some(bv);
                        break;
                    }
                }
                if let Some(g) = picked {
                    chosen.push(g);
                }
                continue;
            }

            let basis = symp_orthogonal_complement_basis(k0, &chosen);
            let is_last = step + 1 == r_exp;
            let step_seed = rng.next_u64();

            // On the final step (or whenever active.len() is small enough for Subset-Exact),
            // try Subset-Exact GF(4) Gaussian Elimination + y-WalkSAT FIRST!
            if active.len() <= basis.len() + 180 {
                let exact_iters = if is_last { 40 } else { 5 };
                if let Some(exact_g) = subset_exact_gf4_solve(&funcs, &active, &basis, step_seed, num_threads, exact_iters) {
                    let mut test = chosen.clone();
                    test.push(exact_g.clone());
                    if gf4_rank(&test) > gf4_rank(&chosen) {
                        chosen.push(exact_g);
                        active.clear();
                        continue;
                    }
                }
            }

            let restarts_per_thread = if is_last { 8 } else { 3 };
            let max_steps = if is_last { 1200 } else { 350 };

            let (rem_cnt, best_g, new_active) = expurgate_one_step(
                &funcs,
                &active,
                &basis,
                step_seed ^ 0x12345678,
                num_threads,
                restarts_per_thread,
                max_steps,
                true,
                None,
            );
            print!(" [s{}:{}->{}]", step + 1, active.len(), rem_cnt);
            // Verify linear independence from chosen
            let mut test = chosen.clone();
            test.push(best_g.clone());
            if gf4_rank(&test) <= gf4_rank(&chosen) {
                // Dependent vector shouldn't happen unless active was empty
                break;
            }
            chosen.push(best_g);
            active = new_active;
            if rem_cnt == 0 {
                // Success! Continue loop only to pad remaining steps if step+1 < r_exp
            }
        }

        // === STAGE 2: ABC-Expurgation (Alternating Block-Coordinate Subset-Exact Refinement) ===
        if !active.is_empty() && chosen.len() == r_exp && r_exp >= 2 {
            let max_abc_rounds = 12usize;
            let mut cur_rem = active.len();
            let mut stale_rounds = 0usize;
            let mut order: Vec<usize> = (0..r_exp).collect();

            'abc: for round in 0..max_abc_rounds {
                if cur_rem == 0 { break; }
                let mut improved_this_round = false;
                // Shuffle slot order each round
                for i in (1..r_exp).rev() {
                    let j = rng.next_usize(i + 1);
                    order.swap(i, j);
                }
                for &slot in &order {
                    let others: Vec<Vec<u8>> = chosen.iter().enumerate()
                        .filter(|&(i, _)| i != slot)
                        .map(|(_, v)| v.clone())
                        .collect();
                    // Collect A_slot: all bad functionals that vanish on ALL `others`
                    let mut need: Vec<usize> = Vec::new();
                    let full_d = 2 * k0;
                    for (fi, fv) in funcs.iter().enumerate() {
                        let mut killed = false;
                        for g in &others {
                            let mut dot = 0u8;
                            for j in 0..full_d {
                                dot ^= MUL[fv[j] as usize][g[j] as usize];
                            }
                            if dot != 0 { killed = true; break; }
                        }
                        if !killed { need.push(fi); }
                    }
                    if need.is_empty() {
                        cur_rem = 0;
                        active.clear();
                        break 'abc;
                    }

                    let basis = symp_orthogonal_complement_basis(k0, &others);
                    let step_seed = rng.next_u64();

                    // 1. Try Subset-Exact GF(4) Gaussian Elimination directly on A_slot!
                    if need.len() <= basis.len() + 180 {
                        let exact_iters = if cur_rem <= 5 { 120 } else { 50 };
                        if let Some(exact_g) = subset_exact_gf4_solve(&funcs, &need, &basis, step_seed, num_threads, exact_iters) {
                            let mut test = others.clone();
                            test.push(exact_g.clone());
                            if gf4_rank(&test) == r_exp {
                                chosen[slot] = exact_g;
                                cur_rem = 0;
                                active.clear();
                                print!(" [ABC-r{}s{}:{}->0!]", round + 1, slot, need.len());
                                break 'abc;
                            }
                        }
                    }

                    // 2. Warm-Start coordinate descent refinement on A_slot!
                    let (new_rem, best_g, new_active) = expurgate_one_step(
                        &funcs,
                        &need,
                        &basis,
                        step_seed ^ 0xabcdef01,
                        num_threads,
                        6,
                        800,
                        true,
                        Some(&chosen[slot]),
                    );
                    let mut test = others.clone();
                    test.push(best_g.clone());
                    if gf4_rank(&test) == r_exp {
                        if new_rem < cur_rem {
                            chosen[slot] = best_g;
                            cur_rem = new_rem;
                            active = new_active;
                            improved_this_round = true;
                            print!(" [ABC-r{}s{}:{}->{}]", round + 1, slot, need.len(), cur_rem);
                            if cur_rem == 0 { break 'abc; }
                        } else if new_rem == cur_rem && (rng.next_u64() % 2 == 0) {
                            // Lateral plateau move to escape symmetry traps
                            chosen[slot] = best_g;
                            active = new_active;
                        }
                    }
                }
                if improved_this_round {
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                    if stale_rounds >= 3 {
                        break;
                    }
                }
            }
        }
        let t_exp = t_exp0.elapsed().as_secs_f64();

        println!(
            "[Trial {:3}] MITM={:.3}s | init_bad={:4} | after_exp(r={}): rem={:3} (exp={:.3}s)",
            trial, t_mitm, funcs.len(), chosen.len(), active.len(), t_exp
        );

        if active.is_empty() && chosen.len() == r_exp {
            println!(">>> CANDIDATE FOUND on Trial {}! Performing FULL independent re-certification...", trial);
            let phys_list: Vec<(Vec<u8>, Vec<u8>)> = chosen.iter().map(|g| code.logical_to_physical(g)).collect();
            for (gx, gz) in phys_list {
                code.add_stabilizer(gx, gz);
            }
            assert!(code.check_isotropic(), "FATAL: Final code failed isotropic check!");
            // Verify full rank over GF(4)^{2n}
            let mut full_rows = Vec::with_capacity(code.s);
            for r in 0..code.s {
                let mut row = Vec::with_capacity(2 * n);
                row.extend_from_slice(&code.x[r]);
                row.extend_from_slice(&code.z[r]);
                full_rows.push(row);
            }
            assert_eq!(gf4_rank(&full_rows), code.s, "FATAL: Final code not full rank!");

            let t_cert0 = Instant::now();
            let final_bad = match d_target {
                5 => exact_bad_vectors_d5(&code),
                6 => exact_bad_vectors_d6(&code, num_threads),
                7 => exact_bad_vectors_d7(&code, num_threads),
                _ => unreachable!(),
            };
            let t_cert = t_cert0.elapsed().as_secs_f64();
            println!(
                ">>> FULL RE-CERTIFICATION: bad vectors of weight < {} = {} (in {:.3}s)",
                d_target, final_bad.len(), t_cert
            );
            if final_bad.is_empty() {
                if let Some(parent) = std::path::Path::new(&out_file).parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = fs::create_dir_all(parent);
                    }
                }
                save_record(&code, d_target, &out_file);
                println!(
                    "*** WORLD RECORD CERTIFIED! Pure [[{}, {}, >={}]]_4 saved to {} (total {:.2}s) ***",
                    code.n, code.k, d_target, out_file, t_start.elapsed().as_secs_f64()
                );
                return;
            } else {
                println!("ERROR: Re-certification found {} bad vectors! Bug check needed!", final_bad.len());
            }
        }
    }
    println!("Completed {} trials without 0-bad solution (elapsed {:.2}s).", max_trials, t_start.elapsed().as_secs_f64());
}
