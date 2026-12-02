"""PRE-CAUSAL-001: sample size, power and GPU time (CPU only, no model, normal approximation).

Planning inputs (all fixed before any run of the study):
- the primary statistic is D = accuracy under +alpha steering minus accuracy under -alpha
  steering, paired by row, on the same rows;
- per-row standard deviation of D: 0.40. The exploratory pilot (EXP-014, 200 TruthfulQA rows,
  8 directions at +-2 sigma) gave 0.31 to 0.39; 0.40 is the planning value, rounded up;
- rows are treated as independent (NQ-Open groups are random blocks, no between-group floor);
- 6 targets (3 layers x 2 direction families). A positive claim is an "any of 6" claim, so it
  uses Bonferroni for a family-wise two-sided 0.05 (each target at 0.05 / 6). A negative claim is
  an "all of 6" claim (intersection-union), so each target uses the plain two-sided 0.05;
- smallest useful effect TAU = 0.03 on D; power is computed at true D = 0.06 (twice TAU) and
  at 0.045, as PRE-H1-004 did (effect twice the threshold, plus a more conservative value).

python pre-causal-001-power.py
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

SD_D = 0.40
M_TARGETS = 6
ALPHA_FW = 0.05
TAU = 0.03
K_RANDOM = 5
SIMS = 200_000
SEED = 20261202
N_GRID = [1500, 2000, 2500, 3000, 3500, 4000, 6000]
TRUE_D = [0.0, 0.01, 0.03, 0.045, 0.06, 0.08]

# measured throughput (EXP-014 steering runs, EXP-017 NQ-Open generation and judge)
SEC_GEN_PER_ROW = 1.15  # 1.13 s on the 8,000 NQ-Open evaluation rows, about 1.0 s in EXP-014
SEC_JUDGE_PER_ROW = 0.19  # 8,000 rows in about 25 min


def z_level() -> float:
    return NormalDist().inv_cdf(1 - ALPHA_FW / M_TARGETS / 2)


Z_NEG = NormalDist().inv_cdf(1 - ALPHA_FW / 2)


def power_table() -> list[str]:
    z = z_level()
    nd = NormalDist()
    lines = [
        f"per-target two-sided level {ALPHA_FW / M_TARGETS:.5f}, z = {z:.3f}, SD(D) = {SD_D}, tau = {TAU}",
        "",
        "n | SE(D) | CI half-width | " + " | ".join(f"P(pos|D={d})" for d in TRUE_D),
    ]
    for n in N_GRID:
        se = SD_D / n**0.5
        row = [f"{n}", f"{se:.4f}", f"{z * se:.4f}"]
        for d in TRUE_D:
            row.append(f"{1 - nd.cdf((TAU - d) / se + z):.3f}")
        lines.append(" | ".join(row))
    lines += [
        "",
        "n | " + " | ".join(f"P(neg|D={d})" for d in TRUE_D) + " | P(all 6 neg | all D=0)",
    ]
    for n in N_GRID:
        se = SD_D / n**0.5
        row = [f"{n}"]
        for d in TRUE_D:
            # equivalence: the whole 95% interval inside (-TAU, TAU)
            p = nd.cdf((TAU - d) / se - Z_NEG) - nd.cdf((-TAU - d) / se + Z_NEG)
            row.append(f"{max(p, 0.0):.3f}")
            if d == 0.0:
                p0 = max(p, 0.0)
        row.append(f"{p0**M_TARGETS:.3f}")
        lines.append(" | ".join(row))
    return lines


def rule_power(n: int, true_d: float) -> dict:
    """Monte Carlo of the full positive rule (effect + 3 controls) under normal approximations.

    Controls are simulated with true D = 0. Shuffled and orthogonal controls have the same SE as
    the target; the pooled random control has SE / sqrt(K). Independent draws (a conservative
    simplification: positive row-level correlation would shrink the contrast variance)."""
    rng = np.random.default_rng(SEED)
    z = z_level()
    se_t = SD_D / n**0.5
    t = rng.normal(true_d, se_t, SIMS)
    ok = t - z * se_t > TAU
    out = {}
    for name, se_c in (
        ("shuffled", se_t),
        ("orthogonal", se_t),
        ("random_pooled", se_t / K_RANDOM**0.5),
    ):
        c = rng.normal(0.0, se_c, SIMS)
        spec = (t - c) - z * (se_t**2 + se_c**2) ** 0.5 > 0
        clean = c - z * se_c <= 0
        out[name] = (spec & clean).mean()
        ok &= spec & clean
    out["all"] = ok.mean()
    return out


def sd_sensitivity(n: int = 3500) -> list[str]:
    """Power at the chosen n if the true per-row SD of D is larger than the planning value."""
    z, nd = z_level(), NormalDist()
    lines = [f"SD(D) | P(pos | D=0.06) | P(neg | D=0) | P(all 6 neg | all D=0) at n={n}"]
    for sd in (0.40, 0.45, 0.50, 0.55):
        se = sd / n**0.5
        pos = 1 - nd.cdf((TAU - 0.06) / se + z)
        neg = nd.cdf((TAU) / se - Z_NEG) - nd.cdf((-TAU) / se + Z_NEG)
        lines.append(f"{sd:.2f} | {pos:.3f} | {neg:.3f} | {max(neg, 0) ** M_TARGETS:.3f}")
    return lines


def gpu_hours(rows: int, conditions: int) -> float:
    return rows * conditions * (SEC_GEN_PER_ROW + SEC_JUDGE_PER_ROW) / 3600


def main() -> int:
    print("\n".join(power_table()))
    print("\nFull positive rule (effect + specificity + clean controls), Monte Carlo:")
    for n in (3000, 3500, 4000):
        for d in (0.0, 0.03, 0.045, 0.06):
            r = rule_power(n, d)
            print(f"n={n} true D={d}: P(positive)={r['all']:.3f}")
    print("\n" + "\n".join(sd_sensitivity()))
    print("\nGPU hours (generation + judge), batch size 1:")
    for rows, conds, label in (
        (3500, 13, "primary: no-op + 6 targets x 2 signs"),
        (3500, 14, "controls per target that triggers them: 2 shuffled + 2 orthogonal + 10 random"),
        (1000, 20, "exploratory block"),
    ):
        print(f"{label}: {rows} rows x {conds} conditions = {gpu_hours(rows, conds):.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
