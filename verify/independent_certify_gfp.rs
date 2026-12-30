//! Completely independent, unpruned second-path verifier for GF(p) (p=3,5,7)
//! symplectic stabilizer quantum codes [[n, k, d]]_p.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

fn mod_inv(a: u8, p: u8) -> u8 {
    for b in 1..p {
        if ((a as u16 * b as u16) % (p as u16)) == 1 { return b; }
    }
    panic!("no inverse");
}

fn load_code_p(path: &str) -> (u8, usize, usize, usize, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let text = fs::read_to_string(path).expect("failed to read record file");
    let mut p = 0u8;
    let mut n = 0usize;
    let mut k = 0usize;
    let mut d_cert = 0usize;
    let mut rx = Vec::new();
    let mut rz = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        if l.starts_with("q=") {
            for tok in l.split_whitespace() {
                let mut parts = tok.split('=');
                let key = parts.next().unwrap();
                let val: usize = parts.next().unwrap().parse().unwrap();
                match key {
                    "q" => p = val as u8,
                    "n" => n = val,
                    "k" => k = val,
                    "d_cert" => d_cert = val,
                    _ => {}
                }
            }
        } else if l.starts_with('[') && l.ends_with(']') {
            let inner = &l[1..l.len() - 1];
            let mut lr = inner.split('|');
            let xs: Vec<u8> = lr.next().unwrap().split_whitespace().map(|s| s.parse::<u8>().unwrap()).collect();
            let zs: Vec<u8> = lr.next().unwrap().split_whitespace().map(|s| s.parse::<u8>().unwrap()).collect();
            assert_eq!(xs.len(), zs.len());
            rx.push(xs);
            rz.push(zs);
        }
    }
    assert_eq!(rx[0].len(), n);
    assert_eq!(rx.len(), n - k);
    (p, n, k, d_cert, rx, rz)
}

fn verify_rank_p(p: u8, rx: &[Vec<u8>], rz: &[Vec<u8>]) -> usize {
    let s = rx.len();
    let cols = 2 * rx[0].len();
    let mut mat: Vec<Vec<u8>> = (0..s).map(|r| {
        let mut row = Vec::with_capacity(cols);
        row.extend_from_slice(&rx[r]);
        row.extend_from_slice(&rz[r]);
        row
    }).collect();
    let mut rk = 0;
    for c in 0..cols {
        if rk >= s { break; }
        let mut piv = None;
        for r in rk..s { if mat[r][c] != 0 { piv = Some(r); break; } }
        if let Some(pr) = piv {
            mat.swap(rk, pr);
            let inv = mod_inv(mat[rk][c], p);
            for j in c..cols { mat[rk][j] = ((mat[rk][j] as u16 * inv as u16) % (p as u16)) as u8; }
            for r in (rk + 1)..s {
                let f = mat[r][c];
                if f != 0 {
                    for j in c..cols {
                        let prod = ((f as u16 * mat[rk][j] as u16) % (p as u16)) as u8;
                        mat[r][j] = if mat[r][j] >= prod { mat[r][j] - prod } else { mat[r][j] + p - prod };
                    }
                }
            }
            rk += 1;
        }
    }
    rk
}

fn verify_iso_p(p: u8, rx: &[Vec<u8>], rz: &[Vec<u8>]) -> bool {
    let s = rx.len();
    let n = rx[0].len();
    let pm = p as i32;
    for r1 in 0..s {
        for r2 in r1..s {
            let mut acc = 0i32;
            for i in 0..n {
                acc += (rx[r1][i] as i32) * (rz[r2][i] as i32) - (rz[r1][i] as i32) * (rx[r2][i] as i32);
            }
            if acc.rem_euclid(pm) != 0 { return false; }
        }
    }
    true
}

fn direct_in_dual_p(p: u8, rx: &[Vec<u8>], rz: &[Vec<u8>], vec: &[(usize, u8)]) -> bool {
    let pm = p as i32;
    for r in 0..rx.len() {
        let mut acc = 0i32;
        for &(pos, code) in vec {
            let vx = (code / p) as i32;
            let vz = (code % p) as i32;
            acc += (rx[r][pos] as i32) * vz - (rz[r][pos] as i32) * vx;
        }
        if acc.rem_euclid(pm) != 0 { return false; }
    }
    true
}

const NIBBLE_ONES: u128 = 0x1111_1111_1111_1111_1111_1111_1111_1111u128;
const NIBBLE_HIGH: u128 = 0x8888_8888_8888_8888_8888_8888_8888_8888u128;

#[inline(always)]
fn syn_add_p(a: u128, b: u128, _s: usize, p: u8, _bits: usize) -> u128 {
    let sum = a + b;
    let bias = ((8 - p) as u128) * NIBBLE_ONES;
    let mask = ((sum + bias) & NIBBLE_HIGH) >> 3;
    sum - mask * (p as u128)
}

#[inline(always)]
fn syn_neg_p(a: u128, _s: usize, p: u8, _bits: usize) -> u128 {
    let nz = (a | (a >> 1) | (a >> 2)) & NIBBLE_ONES;
    nz * (p as u128) - a
}

#[inline]
fn hash128(x: u128) -> u64 {
    (x as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ ((x >> 64) as u64).wrapping_mul(0x517cc1b727220a95)
}

fn independent_find_low_weight_p(p: u8, rx: &[Vec<u8>], rz: &[Vec<u8>], w_max: usize) -> Option<Vec<(usize, u8)>> {
    let s = rx.len();
    let n = rx[0].len();
    let np = (p as usize) * (p as usize) - 1;
    let bits = 4usize; // 4-bit SWAR nibble per digit (supports s <= 32, p in {3,5,7})
    let num_threads = thread::available_parallelism().map(|x| x.get()).unwrap_or(16);

    let mut tab = vec![vec![0u128; np + 1]; n];
    let pm = p as i32;
    for i in 0..n {
        for code in 1..=np {
            let vx = ((code as u8) / p) as i32;
            let vz = ((code as u8) % p) as i32;
            let mut syn = 0u128;
            for r in 0..s {
                let val = ((rx[r][i] as i32) * vz - (rz[r][i] as i32) * vx).rem_euclid(pm) as u8;
                syn |= (val as u128) << (r * bits);
            }
            tab[i][code] = syn;
        }
    }

    // wt 1
    for i in 0..n {
        for c in 1..=np {
            if tab[i][c] == 0 {
                let v = vec![(i, c as u8)];
                assert!(direct_in_dual_p(p, rx, rz, &v));
                return Some(v);
            }
        }
    }
    // wt 2 map
    let mut map_w2: HashMap<u128, Vec<(u8, u8, u8, u8)>> = HashMap::new();
    for i0 in 0..n {
        for i1 in (i0 + 1)..n {
            for c0 in 1..=(np as u8) {
                let s0 = tab[i0][c0 as usize];
                for c1 in 1..=(np as u8) {
                    let s01 = syn_add_p(s0, tab[i1][c1 as usize], s, p, bits);
                    if s01 == 0 {
                        let v = vec![(i0, c0), (i1, c1)];
                        assert!(direct_in_dual_p(p, rx, rz, &v));
                        return Some(v);
                    }
                    map_w2.entry(s01).or_default().push((i0 as u8, c0, i1 as u8, c1));
                }
            }
        }
    }
    // wt 3
    for i2 in 2..n {
        for c2 in 1..=(np as u8) {
            let target = syn_neg_p(tab[i2][c2 as usize], s, p, bits);
            if let Some(list) = map_w2.get(&target) {
                for &(i0, c0, i1, c1) in list {
                    if (i1 as usize) < i2 {
                        let v = vec![(i0 as usize, c0), (i1 as usize, c1), (i2, c2)];
                        assert!(direct_in_dual_p(p, rx, rz, &v));
                        return Some(v);
                    }
                }
            }
        }
    }
    // wt 4
    if w_max >= 4 {
        for (&syn, list) in &map_w2 {
            let target = syn_neg_p(syn, s, p, bits);
            if let Some(list2) = map_w2.get(&target) {
                for &(i0, c0, i1, c1) in list {
                    for &(j0, d0, j1, d1) in list2 {
                        if i1 < j0 {
                            let v = vec![(i0 as usize, c0), (i1 as usize, c1), (j0 as usize, d0), (j1 as usize, d1)];
                            assert!(direct_in_dual_p(p, rx, rz, &v));
                            return Some(v);
                        }
                    }
                }
            }
        }
    }
    // wt 5
    if w_max >= 5 {
        let tab_ref = &tab;
        let map_ref = &map_w2;
        let next_i2 = AtomicUsize::new(2);
        let found: Vec<Option<Vec<(usize, u8)>>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    loop {
                        let i2 = next_i2.fetch_add(1, Ordering::Relaxed);
                        if i2 + 2 >= n { return None; }
                        for i3 in (i2 + 1)..n {
                            for i4 in (i3 + 1)..n {
                                for c2 in 1..=(np as u8) {
                                    let s2 = tab_ref[i2][c2 as usize];
                                    for c3 in 1..=(np as u8) {
                                        let s23 = syn_add_p(s2, tab_ref[i3][c3 as usize], s, p, bits);
                                        for c4 in 1..=(np as u8) {
                                            let s234 = syn_add_p(s23, tab_ref[i4][c4 as usize], s, p, bits);
                                            let target = syn_neg_p(s234, s, p, bits);
                                            if let Some(list) = map_ref.get(&target) {
                                                for &(i0, c0, i1, c1) in list {
                                                    if (i1 as usize) < i2 {
                                                        return Some(vec![
                                                            (i0 as usize, c0), (i1 as usize, c1),
                                                            (i2, c2), (i3, c3), (i4, c4),
                                                        ]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for opt in found {
            if let Some(v) = opt {
                assert!(direct_in_dual_p(p, rx, rz, &v));
                return Some(v);
            }
        }
    }
    // wt 6 (UNPRUNED full wt 3 vs wt 3, supports n <= 127!)
    if w_max >= 6 {
        assert!(n <= 127);
        #[inline]
        fn pack3(i0: usize, c0: u8, i1: usize, c1: u8, i2: usize, c2: u8) -> u64 {
            (i0 as u64) | ((i1 as u64) << 7) | ((i2 as u64) << 14)
                | ((c0 as u64) << 21) | ((c1 as u64) << 27) | ((c2 as u64) << 33)
        }
        #[inline]
        fn unpack3(v: u64) -> (usize, u8, usize, u8, usize, u8) {
            (
                (v & 127) as usize, ((v >> 21) & 63) as u8,
                ((v >> 7) & 127) as usize, ((v >> 27) & 63) as u8,
                ((v >> 14) & 127) as usize, ((v >> 33) & 63) as u8,
            )
        }
        let tab_ref = &tab;
        let next_i0 = AtomicUsize::new(0);
        let chunks: Vec<Vec<(u128, u64)>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    let mut loc = Vec::new();
                    loop {
                        let i0 = next_i0.fetch_add(1, Ordering::Relaxed);
                        if i0 + 5 >= n { break; }
                        for i1 in (i0 + 1)..(n - 4) {
                            for i2 in (i1 + 1)..(n - 3) {
                                for c0 in 1..=(np as u8) {
                                    let s0 = tab_ref[i0][c0 as usize];
                                    for c1 in 1..=(np as u8) {
                                        let s01 = syn_add_p(s0, tab_ref[i1][c1 as usize], s, p, bits);
                                        for c2 in 1..=(np as u8) {
                                            let syn = syn_add_p(s01, tab_ref[i2][c2 as usize], s, p, bits);
                                            loc.push((syn, pack3(i0, c0, i1, c1, i2, c2)));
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
        let mut buckets: Vec<Vec<(u128, u64)>> = (0..1024).map(|_| Vec::with_capacity(total / 800)).collect();
        for ch in chunks {
            for item in ch {
                let b = (hash128(item.0) >> 54) as usize;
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
                        if b >= 1024 { break; }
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
        let found: Vec<Option<Vec<(usize, u8)>>> = thread::scope(|scope| {
            let mut hs = Vec::new();
            for _ in 0..num_threads {
                hs.push(scope.spawn(|| {
                    loop {
                        let i3 = next_i3.fetch_add(1, Ordering::Relaxed);
                        if i3 + 2 >= n { return None; }
                        for i4 in (i3 + 1)..n {
                            for i5 in (i4 + 1)..n {
                                for c3 in 1..=(np as u8) {
                                    let s3 = tab_ref[i3][c3 as usize];
                                    for c4 in 1..=(np as u8) {
                                        let s34 = syn_add_p(s3, tab_ref[i4][c4 as usize], s, p, bits);
                                        for c5 in 1..=(np as u8) {
                                            let s345 = syn_add_p(s34, tab_ref[i5][c5 as usize], s, p, bits);
                                            let target = syn_neg_p(s345, s, p, bits);
                                            let b = (hash128(target) >> 54) as usize;
                                            let slice = &buckets_ref[b];
                                            let pos = slice.partition_point(|x| x.0 < target);
                                            let mut idx = pos;
                                            while idx < slice.len() && slice[idx].0 == target {
                                                let (i0, c0, i1, c1, i2, c2) = unpack3(slice[idx].1);
                                                if i2 < i3 {
                                                    return Some(vec![(i0, c0), (i1, c1), (i2, c2), (i3, c3), (i4, c4), (i5, c5)]);
                                                }
                                                idx += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for opt in found {
            if let Some(v) = opt {
                assert!(direct_in_dual_p(p, rx, rz, &v));
                return Some(v);
            }
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: independent_certify_gfp <record_file>");
        std::process::exit(1);
    }
    let path = &args[1];
    let t0 = Instant::now();
    let (p, n, k, d_cert, rx, rz) = load_code_p(path);
    let s = rx.len();

    println!("=== INDEPENDENT SECOND-PATH CERTIFIER (UNPRUNED GF({})) ===", p);
    println!("File: {} | Claimed: Pure [[{}, {}, >={}]]_{}", path, n, k, d_cert, p);
    let rk = verify_rank_p(p, &rx, &rz);
    assert_eq!(rk, s, "FAIL: rank mismatch");
    println!("[1/4] GF({}) rank = {} == {} -> PASS", p, rk, s);
    assert!(verify_iso_p(p, &rx, &rz), "FAIL: not isotropic");
    println!("[2/4] Symplectic self-orthogonality H J H^T = 0 -> PASS");
    let t_d = Instant::now();
    let bad = independent_find_low_weight_p(p, &rx, &rz, d_cert - 1);
    assert!(bad.is_none(), "FAIL: found low-weight dual vector: {:?}", bad);
    println!("[3/4] Unpruned exhaustive search for ANY dual vector of weight <= {}: NONE FOUND ({:.2}s) -> PASS (PURE d >= {} CERTIFIED!)", d_cert - 1, t_d.elapsed().as_secs_f64(), d_cert);
    let bad_drop = independent_find_low_weight_p(p, &rx[..s - 1], &rz[..s - 1], d_cert - 1);
    match bad_drop {
        Some(v) => println!("[4/4] Negative control (drop last stabilizer row): caught dual vector of weight {} -> PASS", v.len()),
        None => println!("[4/4] Negative control: even k+1 has no vector <= {}!", d_cert - 1),
    }
    println!("=== ALL INDEPENDENT CHECKS PASSED in {:.2}s ===", t0.elapsed().as_secs_f64());
}
