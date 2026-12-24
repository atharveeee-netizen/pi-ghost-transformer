"""Every table of the paper, as Markdown and LaTeX, from the saved runs only. Runs that are missing print as "not run".

    python scripts/v2/make_tables.py --runs results/v2/runs --out results/v2/tables

Writes <out>/<name>.md, <out>/<name>.tex and <out>/tables.json. Nothing is typed by hand and nothing is trained.
"""
import argparse, json, os, sys
import yaml
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from webspi import tables as T

PHIS = (1000, 10000, 100000)
LEVELS = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "v2", "robustness.yaml")
SPI, LINE, FLOOD = dict(sensor="spi", ablation=None), dict(sensor="cam_line"), dict(sensor="cam_flood")


def diff(label, ga, wa, ka, gb, wb, kb, dataset):
    return (label, ga, dataset, wa, ka, gb, wb, kb)


def build(res, B, splits):
    """List of (name, title, header, rows)."""
    out = []
    add = lambda name, title, header, rows: out.append((name, title, header, rows))
    auroc_head, diff_head = ["variant", "light", "AUROC [95% interval]", "seeds"], ["comparison", "light", "difference [95% interval]", "p", "Holm p", "seeds"]
    out_tune = T.tuning_rows(res) if res.select("G1", "aitex") else []
    add("g1_tuning", "G1 tuning: network / statistic AUROC, mean over the tuning groups", ["setting", "light 1000", "light 10000", "light 100000", "network beats statistic at every level"], out_tune)

    for group, dataset, name in (("G2", "aitex", "g2_aitex"), ("G6", "raw_fabrid", "g6_raw_fabrid"), ("G6", "lusitano", "g6_lusitano")):
        variants = {"single pixel, network": (SPI, "test"), "single pixel, chi2": (SPI, "chi2"), "single pixel, sequential test": (SPI, "sequential"),
                    "line camera, network": (LINE, "test"), "line camera, chi2": (LINE, "chi2"), "line camera, PatchCore": (LINE, "patchcore"),
                    "flood camera, network": (FLOOD, "test"), "flood camera, chi2": (FLOOD, "chi2"), "flood camera, PatchCore": (FLOOD, "patchcore"),
                    "noise-free, network": (dict(sensor="clean"), "test")}
        phis = PHIS if group == "G2" else PHIS
        add(name, f"{group} {dataset}: tile AUROC (macro over fabrics)", auroc_head, T.auroc_rows(res, group, dataset, variants, phis, B)
            if res.select(group, dataset) else [])
        comps = [diff("single pixel vs line camera (network)", group, SPI, "test", group, LINE, "test", dataset),
                 diff("single pixel vs flood camera (network)", group, SPI, "test", group, FLOOD, "test", dataset),
                 diff("single pixel vs its chi2 statistic", group, SPI, "test", group, SPI, "chi2", dataset),
                 diff("single pixel statistic vs line camera statistic", group, SPI, "chi2", group, LINE, "chi2", dataset)]
        add(name + "_differences", f"{group} {dataset}: paired differences", diff_head, T.difference_rows(res, comps, PHIS, B, adjust=group == "G6")
            if res.select(group, dataset) else [])

    full = diff  # shorthand
    ablations = ("no_chi2", "no_std", "no_match", "variance_order", "random_order", "patterns512")
    add("g3_ablations", "G3 ablations: ablated minus full single pixel (network)", diff_head,
        T.difference_rows(res, [full(a, "G3", dict(sensor="spi", ablation=a), "test", "G2", SPI, "test", "aitex") for a in ablations], PHIS, B))
    add("g4_learned_baselines", "G4 learned baselines: single pixel network minus baseline", diff_head,
        T.difference_rows(res, [full(f"vs {b}", "G2", SPI, "test", "G4", dict(sensor=b), "test", "aitex") for b in ("raw_counts", "pattern_tokens")], PHIS, B))
    add("g5_detectors", "G5 real detectors: detector minus photon counting (network)", diff_head,
        T.difference_rows(res, [full(f"{d} vs photon counting", "G5", dict(sensor="spi", detector=d), "test", "G2", SPI, "test", "aitex") for d in ("apd", "photodiode")], PHIS, B))
    rule_head = ["sensor", "light", "rule", "defects released", "sound tiles flagged", "sound released", "sound referred", "light used", "seeds"]
    rows = []
    for phi in PHIS:
        rows += T.rule_rows(res, "G2", "aitex", "spi", [phi], splits=splits)
    add("g2_decision_rule", "G2 decision rule per source image (alpha = beta = 5%)", rule_head, rows)
    levels = yaml.safe_load(open(LEVELS, encoding="utf-8"))
    add("g2_robustness", "G2 robustness of the single pixel (network AUROC); the G2 weights, nothing retrained",
        ["operator", "level", "light", "AUROC [95% interval]", "seeds"], T.robustness_rows(res, "G2", "aitex", levels, PHIS, B))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/v2/runs"); p.add_argument("--out", default="results/v2/tables")
    p.add_argument("--resamples", type=int, default=2000); p.add_argument("--splits", type=int, default=200)
    a = p.parse_args()
    res = T.Results(a.runs)
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for name, title, header, rows in build(res, a.resamples, a.splits):
        open(f"{a.out}/{name}.md", "w", encoding="utf-8").write(T.render_md(title, header, rows))
        open(f"{a.out}/{name}.tex", "w", encoding="utf-8").write(T.render_tex(title, header, rows))
        summary[name] = dict(title=title, header=header, rows=rows)
        print(f"{name}: {len(rows)} rows" + ("" if rows else " (not run)"))
    json.dump(summary, open(f"{a.out}/tables.json", "w"), indent=1)
    print(f"{len(res.recs)} runs read")


if __name__ == "__main__":
    main()
