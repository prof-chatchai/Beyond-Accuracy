"""Figure and numbers for the release-gate audit, from stored results only.

(a) share of seeds in which each control receives the decision it should receive;
(b) high-urgency miss rate of every real-data fit, split by the equal-weight rule's decision.
Writes results/gate_audit.csv and figures_out/fig_gate_audit.pdf.
Usage: python scripts/make_gate_audit_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT = REPO / "figures_out"

rows = []
for label, d in (("development", R), ("confirmation", R / "confirmation")):
    o = pd.read_csv(d / "oracle_control.csv")
    v = pd.read_csv(d / "safety_first_verdict_seed.csv")
    v = v[(v.substrate == "simulator") & (v.operator == "clean")]
    passed = ("Pass", "Pass-with-conditions")
    for check, hit in (
            ("harm gate passes optimal classifier", o.gate_harm_weighted_loss),
            ("equal-weight rule approves optimal classifier", o.verdict_xai_assumed_pass == "Approve"),
            ("revised rule passes optimal classifier",
             v[v.model == "bayes_oracle"].verdict_new.isin(passed)),
            ("revised rule fails uncalibrated network", v[v.model == "mlp"].verdict_new == "Fail")):
        rows.append(dict(panel="control", set=label, check=check, count=int(hit.sum()), total=int(len(hit))))

fits = []
for suffix, name in (("", "Admission"), ("_severe", "Severe\ndisposition"), ("_undertriage", "Under-triage")):
    k = pd.read_csv(R / f"ktas_seed_metrics{suffix}.csv")
    ok = k.verdict == "Approve"
    rows.append(dict(panel="real", set=name.replace("\n", " "), check="approved fits", count=int(ok.sum()),
                     total=len(k), mean_miss_approved=float(k.fnr_high_framework[ok].mean()),
                     mean_miss_not_approved=float(k.fnr_high_framework[~ok].mean())))
    fits.append((name, k.fnr_high_framework[ok].to_numpy(), k.fnr_high_framework[~ok].to_numpy()))
t = pd.DataFrame(rows)
from scipy.stats import beta  # noqa: E402
t["ci95_low"] = [0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1) for k, n in zip(t["count"], t.total)]
t["ci95_high"] = [1.0 if k == n else beta.ppf(0.975, k + 1, n - k) for k, n in zip(t["count"], t.total)]
t.to_csv(R / "gate_audit.csv", index=False)

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
c = t[t.panel == "control"]
labels = ["Harm gate:\noptimal passes", "Equal-weight rule:\noptimal approved",
          "Revised rule:\noptimal passes", "Revised rule:\nuncalibrated fails"]
y = np.arange(4)
for off, name, colour, hatch in ((-0.19, "development", "#0072B2", ""), (0.19, "confirmation", "#E69F00", "///")):
    g = c[c["set"] == name]
    bars = a.barh(y + off, g["count"] / g.total, 0.36, color=colour, hatch=hatch, edgecolor="black",
                  linewidth=0.4, label=name.capitalize() + " seeds")
    a.bar_label(bars, labels=[f"{n}/{m}" for n, m in zip(g["count"], g.total)], padding=2, fontsize=7)
a.set_yticks(y, labels)
a.invert_yaxis()
a.set_xlim(0, 1.18)
a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a.set_xlabel("Share of seeds with the stated outcome")
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.20), ncol=2)
a.set_title("(a)", loc="left", fontweight="bold")

rng = np.random.default_rng(0)
for i, (name, yes, no) in enumerate(fits):
    for off, values, marker, colour, label in ((-0.18, yes, "o", "#D55E00", "Approved"),
                                              (0.18, no, "s", "#999999", "Not approved")):
        b.scatter(i + off + rng.uniform(-0.09, 0.09, len(values)), values, s=9, marker=marker,
                  facecolor=colour, edgecolor="none", alpha=0.7, label=label if i == 0 else None)
        if len(values):
            b.hlines(values.mean(), i + off - 0.14, i + off + 0.14, color="black", linewidth=1.4, zorder=3)
b.axhline(0.05, color="black", linestyle=":", linewidth=0.9)
b.set_xticks(range(3), [f"{n}\n({len(yes)}/{len(yes) + len(no)} approved)" for n, yes, no in fits], fontsize=7)
b.set_ylim(-0.03, 1.05)
b.set_ylabel("Miss rate, KTAS 1–2 (tier threshold)")
b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
b.set_title("(b)", loc="left", fontweight="bold")
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig_gate_audit.pdf", bbox_inches="tight", metadata={"CreationDate": None})
fig.savefig(OUT / "fig_gate_audit.png", dpi=200, bbox_inches="tight")
print(t.to_string(index=False))
