"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test loss (nats/char) after 1500 steps, 10 seeds per arm and width, AdamW; a diverged run is scored 10.0 and counted.
Penalty(w) = mean loss of the ternary model minus mean loss of the full-precision model at width w, without rotation (P_tern) and with the rotation (P_rot).
Confirmatory (Holm over the 2 widths 64 and 128): reduction contrast L = rot - 0.75 tern - 0.25 fp = P_rot - 0.75 P_tern; H0: L >= 0, H1: L < 0 (the rotation removes at least 25% of the penalty),
  one-sided Welch-Satterthwaite test of the weighted sum of three independent means. The test is void unless P_tern > 0 with a 95% CI above 0 (otherwise there is no penalty to reduce).
H1 (both widths shown) = the 25% reduction at d = 64 and at d = 128.
Reported: relative reduction 1 - P_rot / P_tern with a 95% percentile bootstrap CI (10 000 resamples of the seeds within each cell); the direct difference rot - tern with a Welch 95% CI and Cohen's d (exploratory);
rot - fp; seconds per run; divergences."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
W = [64, 128]
NB = 10000
rng = np.random.default_rng(95)


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def lin(groups, weights):
    """Welch-Satterthwaite test of sum(w_i * mean_i)."""
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    v = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = math.sqrt(sum(v)); df = sum(v) ** 2 / sum(x * x / (len(g) - 1) for x, g in zip(v, groups))
    t = est / se
    return {"est": float(est), "se": float(se), "df": float(df), "ci95": [float(est - stats.t.ppf(0.975, df) * se), float(est + stats.t.ppf(0.975, df) * se)], "p_less": float(stats.t.cdf(t, df)),
            "p_greater": float(stats.t.sf(t, df))}


def main():
    cell = {(k, w): load(f"{k}_d{w}") for k in ("fp", "tern", "rot") for w in W}
    div = {(k, w): int(load(f"{k}_d{w}", "diverged").sum()) for k in ("fp", "tern", "rot") for w in W}
    secs = {(k, w): float(load(f"{k}_d{w}", "train_seconds").mean()) for k in ("fp", "tern", "rot") for w in W}
    out = {"cells": {}, "confirmatory": {}}
    L = ["| Width | Arm | n | Test loss mean ± std (nats/char) | Train s / run | Diverged |", "|---|---|---|---|---|---|"]
    for w in W:
        for k in ("fp", "tern", "rot"):
            x = cell[(k, w)]
            L.append(f"| {w} | {k} | {len(x)} | {x.mean():.4f} ± {x.std(ddof=1):.4f} | {secs[(k, w)]:.0f} | {div[(k, w)]} |")
            out["cells"][f"{k}_d{w}"] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "seconds": secs[(k, w)], "diverged": div[(k, w)]}
    tests = []
    L += ["", "Penalty and reduction (nats/char; relative reduction with 95% bootstrap CI)", "", "| Width | P_tern (95% CI) | P_rot (95% CI) | reduction 1 - P_rot/P_tern (95% CI) | L = P_rot - 0.75 P_tern (95% CI) | p (one-sided) | p (Holm) | result |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for w in W:
        fp, te, ro = cell[("fp", w)], cell[("tern", w)], cell[("rot", w)]
        pt = lin([te, fp], [1, -1]); pr = lin([ro, fp], [1, -1]); c = lin([ro, te, fp], [1, -0.75, -0.25])
        bs = [rng.choice(g, size=(NB, len(g)), replace=True).mean(axis=1) for g in (fp, te, ro)]
        red = 1 - (bs[2] - bs[0]) / (bs[1] - bs[0]); rlo, rhi = np.percentile(red, [2.5, 97.5])
        rmean = 1 - pr["est"] / pt["est"]
        valid = pt["ci95"][0] > 0
        rows.append((w, pt, pr, c, rmean, rlo, rhi, valid))
        tests.append(c["p_less"] if valid else 1.0)
    adj = holm(tests)
    verdicts = []
    for (w, pt, pr, c, rmean, rlo, rhi, valid), ph, p in zip(rows, adj, tests):
        ok = valid and ph < 0.05
        verdicts.append(ok)
        res = "reduction of at least 25% shown" if ok else ("void: no ternary penalty" if not valid else "not shown")
        out["confirmatory"][f"d{w}"] = {"P_tern": pt, "P_rot": pr, "L": c, "reduction": float(rmean), "reduction_ci95": [float(rlo), float(rhi)], "p_raw": p, "p_holm": float(ph), "valid": bool(valid), "result": res}
        L.append(f"| {w} | {pt['est']:+.4f} [{pt['ci95'][0]:+.4f}, {pt['ci95'][1]:+.4f}] | {pr['est']:+.4f} [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}] | {rmean*100:+.1f}% [{rlo*100:+.1f}%, {rhi*100:+.1f}%] | {c['est']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {p:.4g} | {ph:.4g} | {res} |")
    h1 = all(verdicts)
    L += ["", "H1 (reduction of the ternary penalty by at least 25% at d = 64 and d = 128): " + ("**supported**" if h1 else "**not supported**"), "",
          "Exploratory (uncorrected): direct difference rotated - plain ternary and rotated - full precision", "", "| Width | rot - tern (nats/char) | 95% CI | Cohen's d | p (two-sided) | rot - fp | 95% CI |", "|---|---|---|---|---|---|---|"]
    for w in W:
        fp, te, ro = cell[("fp", w)], cell[("tern", w)], cell[("rot", w)]
        a = lin([ro, te], [1, -1]); b = lin([ro, fp], [1, -1]); sp = math.sqrt((ro.var(ddof=1) + te.var(ddof=1)) / 2)
        p2 = 2 * min(a["p_less"], a["p_greater"])
        L.append(f"| {w} | {a['est']:+.4f} | [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] | {a['est']/sp:+.2f} | {p2:.4g} | {b['est']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
        out["confirmatory"][f"d{w}"]["rot_minus_tern"] = a; out["confirmatory"][f"d{w}"]["rot_minus_fp"] = b
    out["h1"] = bool(h1)
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
