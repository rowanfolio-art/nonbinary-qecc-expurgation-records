# Nonbinary Quantum Error-Correcting Code Records via Subset-Exact & Alternating Symplectic Expurgation

> **Author:** Lu Liu (`rowanfolio@gmail.com`)  
> **Repository:** https://github.com/rowanfolio-art/nonbinary-qecc-expurgation-records  
> **Date:** 2026-12-30  
> **Scope:** Explicit, pure $\mathbb{F}_q$-symplectic stabilizer quantum codes $\llbracket n, k, d \rrbracket_q$ across three nonbinary dimensions ($q \in \{4, 5, 7\}$), strictly improving live lower bounds on Markus Grassl's **CodeTables.de** (`codetables.de`, snapshot 2026-12-30).  
> **Summary:** **22 explicit pure stabilizer codes** strictly beating **28 live entries** on `CodeTables.de`. After rigorous automated + manual prior-art filtering against 2024–2026 arXiv preprints (`arXiv:2405.15057`, `arXiv:2412.13613v3`, `arXiv:2507.17319`, `arXiv:2607.02170`, `arXiv:2612.33468v1`), **18 explicit pure codes (21 table entries via standard propagation)** are confirmed **0-overlap new world records**, including `[[84, 63, >=7]]_5` which strictly supersedes the `[[84, 62, 7]]_5` record in `arXiv:2412.13613v3`.

---

## 1. Tier 1 — 18 Strictly New World Records (21 Table Entries, 0 arXiv Overlaps)

### A. Ququad Codes ($q = 4$, $\mathbb{F}_4$-symplectic, 6 New Records)

| Code $\llbracket n, k, d \rrbracket_4$ | CodeTables.de (2026-12-30) | Gain | Method | SHA-256 (prefix) | File |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Pure `[[25, 8, >=7]]_4`** | `6 - 9` | **+1 d** | ABC-Expurgation ($r=3$) | `fd013fca66b3f1d9` | `records/record_q4_n25_k8_d7.txt` |
| **Pure `[[25, 14, >=5]]_4`** | `4 - 6` | **+1 d** | ABC-Expurgation ($r=4$) | `b42667574924a8d2` | `records/record_q4_n25_k14_d5.txt` |
| **Pure `[[54, 41, >=5]]_4`** | `4 - 6` | **+1 d** | Subset-Exact ($r=4$) | `ada29e3c92029bbf` | `records/record_q4_n54_k41_d5.txt` |
| **Pure `[[56, 35, >=7]]_4`** | `6 - 10` | **+1 d** | Subset-Exact ($r=1$) | `f24317c5e48bfc53` | `records/record_q4_n56_k35_d7.txt` |
| **Pure `[[57, 36, >=7]]_4`** | `6 - 10` | **+1 d** | Subset-Exact ($r=1$) | `e06437772a44329c` | `records/record_q4_n57_k36_d7.txt` |
| **Pure `[[58, 37, >=7]]_4`** | `6 - 10` | **+1 d** | Subset-Exact ($r=1$) | `c96db124cc0269e3` | `records/record_q4_n58_k37_d7.txt` |

### B. Ququint Codes ($q = 5$, $\mathbb{F}_5$-symplectic, 11 New Explicit Records $\to$ 14 New Entries)

| Code $\llbracket n, k, d \rrbracket_5$ | CodeTables.de (2026-12-30) | Gain | Propagated New Entries | SHA-256 (prefix) | File |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Pure `[[30, 13, >=7]]_5`** | `6 - 9` | **+1 d** | — | `44e87db624aaa0ce` | `records/record_q5_n30_k13_d7.txt` |
| **Pure `[[70, 49, >=7]]_5`** | `6 - 11` | **+1 d** | — | `83b220b56683b6e5` | `records/record_q5_n70_k49_d7.txt` |
| **Pure `[[73, 52, >=7]]_5`** | `6 - 11` | **+1 d** | — | `adfe9276d7220183` | `records/record_q5_n73_k52_d7.txt` |
| **Pure `[[74, 53, >=7]]_5`** | `6 - 11` | **+1 d** | — | `184d6d2d90ae4799` | `records/record_q5_n74_k53_d7.txt` |
| **Pure `[[75, 54, >=7]]_5`** | `6 - 11` | **+1 d** | — | `4d13fb091ce1e61a` | `records/record_q5_n75_k54_d7.txt` |
| **Pure `[[76, 55, >=7]]_5`** | `6 - 11` | **+1 d** | — | `ee5c8f321f82d788` | `records/record_q5_n76_k55_d7.txt` |
| **Pure `[[80, 59, >=7]]_5`** | `6 - 11` | **+1 d** | — | `4eee020edf31ae1d` | `records/record_q5_n80_k59_d7.txt` |
| **Pure `[[81, 60, >=7]]_5`** | `6 - 11` | **+1 d** | — | `b550b09089364cad` | `records/record_q5_n81_k60_d7.txt` |
| **Pure `[[82, 61, >=7]]_5`** | `6 - 10` | **+1 d** | Extend $\to$ `[[83, 61, 7]]_5` | `b5f1b838383af43c` | `records/record_q5_n82_k61_d7.txt` |
| **Pure `[[83, 62, >=7]]_5`** | `6 - 10` | **+1 d** | — | `20667726df5f666b` | `records/record_q5_n83_k62_d7.txt` |
| **Pure `[[84, 63, >=7]]_5`** | `6 - 10` | **+1 d** | Extend $\to$ `[[85, 63, 7]]_5`, `[[86, 63, 7]]_5` *(beats `2412.13613v3`'s `[[84,62,7]]_5` by $+1k$!)* | `9307c39a5e476bf1` | `records/record_q5_n84_k63_d7.txt` |

### C. Qusept Code ($q = 7$, $\mathbb{F}_7$-symplectic, 1 New Record)

| Code $\llbracket n, k, d \rrbracket_7$ | CodeTables.de (2026-12-30) | Gain | Method | SHA-256 (prefix) | File |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Pure `[[22, 7, >=7]]_7`** | `6 - 8` | **+1 d** | WS-ABC Expurgation ($r=3$) | `2a2bed676ef2508e` | `records/record_q7_n22_k7_d7.txt` |

---

## 2. Tier 2 — 4 Additional Independent Pure Codes Above Live CodeTables.de (With Prior-Art Attribution)

Our automated + manual prior-art audit identified recent arXiv algebraic preprints covering these 4 parameters (which are not yet reflected on live `CodeTables.de`). We retain them strictly as **independent non-algebraic expurgation constructions**:
- `[[55, 38, >=6]]_4`, `[[56, 39, >=6]]_4`, `[[57, 40, >=6]]_4`: live `CodeTables.de` is `5-8`; algebraic constructions appeared 10 days earlier in `arXiv:2612.33468v1` (2026-12-20).
- `[[72, 51, >=7]]_5`: live `CodeTables.de` is `6-11`; an algebraic quasi-twisted construction appeared in `arXiv:2412.13613v3` Table 8.

---

## 3. Algorithmic Contributions
1. **Subset-Exact $\mathbb{F}_q$ Symplectic Expurgation**: Generalizes Girard (`arXiv:2611.08744`) & Marchesi (Dec 2026) from $q=2$ to nonbinary $\mathbb{F}_4, \mathbb{F}_5, \mathbb{F}_7$ stabilizer codes via standard-form isotropic matrices $H = [I_s\; A \mid B\; C]$ and exact logical symplectic quotient projection.
2. **Warm-Start Alternating Block-Coordinate Refinement (WS-ABC)**: Unlocks earlier expurgation steps $g_0, \dots, g_{r-1}$ cyclically to escape greedy local traps — critical to certifying compact small codes (`[[25, 8, 7]]_4`, `[[25, 14, 5]]_4`, `[[22, 7, 7]]_7`).
3. **Zero-Loop 4-bit SWAR Vectorized $\mathbb{F}_p$ Syndrome Arithmetic**: Packs up to 32 syndrome digits over $\mathbb{F}_3, \mathbb{F}_5, \mathbb{F}_7$ into one `u128` using branchless nibble arithmetic, enabling exact $d=7$ MITM certification up to $n = 84$ on a single desktop workstation.

---

## 4. Independent Zero-Dependency Verification

```powershell
# Fast verification (all 22 codes in Python + unpruned Rust verification for all n<=65 codes, ~25s)
python verify\run_all_verifications.py --fast

# Full unpruned verification of any individual n>=70 code (e.g., [[70, 49, 7]]_5)
.\verify\independent_certify_gfp.exe records\record_q5_n70_k49_d7.txt
```
