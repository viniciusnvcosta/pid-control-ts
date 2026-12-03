# ABOUTME: Audit the frozen benchmark v2 and decompose its quantile-pair score.
# ABOUTME: Export post-hoc controller comparisons for endpoint leaves and US.
"""Reproduce descriptive PI diagnostics with the published v2 bundle."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/model-benchmarks-v2"
OUT = ROOT / "docs/analysis/model-benchmarks-v2-diagnostics"
MANIFEST_SHA = "d817b687974a4d0c8561d7d353517b06720fb8731dbcae1003725f596b9b02b6"
MODELS = [
    "arima",
    "sarima",
    "deepar",
    "prophet",
    "transformer",
    "qr_l1",
    "deepar_enhanced",
    "covidhub",
]
LEAVES = [
    "ak",
    "al",
    "ar",
    "az",
    "ca",
    "co",
    "ct",
    "dc",
    "de",
    "fl",
    "ga",
    "hi",
    "ia",
    "id",
    "il",
    "in",
    "ks",
    "ky",
    "la",
    "ma",
    "md",
    "me",
    "mi",
    "mn",
    "mo",
    "ms",
    "mt",
    "nc",
    "nd",
    "ne",
    "nh",
    "nj",
    "nm",
    "nv",
    "ny",
    "oh",
    "ok",
    "or",
    "pa",
    "ri",
    "sc",
    "sd",
    "tn",
    "tx",
    "ut",
    "va",
    "vt",
    "wa",
    "wi",
    "wv",
    "wy",
]
RECS = ["none", "bottom_up", "mint_shrink", "mint_median"]
CTRLS = ["raw", "pi", "pi_norm"]
CELL = ["model", "reconciler", "controller"]
KEY = ["model", "node", "week", "reconciler", "controller"]
TERMS = ["signed_span", "lower_penalty", "upper_penalty"]
SCALED = ["scaled_" + t for t in TERMS]
VALUES = [
    *TERMS,
    *SCALED,
    "interval_score",
    "scaled_interval_score",
    "mean_set_width",
    "scaled_mean_set_width",
    "marginal_coverage",
    "empty_set_rate",
    "below",
    "above",
    "overlap",
]
STORED = [
    "interval_score",
    "scaled_interval_score",
    "mean_set_width",
    "scaled_mean_set_width",
    "marginal_coverage",
    "empty_set_rate",
]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_pairs(frame: pd.DataFrame, expected: pd.MultiIndex) -> None:
    """Check exact observation keys, finite inputs, and common truth within node/week."""
    actual = pd.MultiIndex.from_frame(frame[KEY])
    for problem, keys in [
        ("duplicate", actual[actual.duplicated()]),
        ("missing", expected.difference(actual)),
        ("unexpected", actual.difference(expected)),
    ]:
        if len(keys):
            raise ValueError(f"{problem} observation keys: {keys[:5].tolist()}")
    bad = ~np.isfinite(frame[["lo", "hi", "y"]]).all(axis=1)
    if bad.any():
        raise ValueError(
            f"Nonfinite observations: {frame.loc[bad, KEY].head().to_dict('records')}"
        )
    counts = frame.groupby(["node", "week"]).y.nunique()
    if counts.ne(1).any():
        raise ValueError(f"Unpaired truth: {counts[counts != 1].index[:5].tolist()}")


def components(frame: pd.DataFrame) -> pd.DataFrame:
    """Decompose each signed score using the complete evaluation scale per node."""
    d = frame.copy()
    d["scale"] = d.y.abs().groupby(d.node).transform("mean").clip(lower=1)
    d["signed_span"] = d.hi - d.lo
    d["below"] = d.y < d.lo
    d["above"] = d.y > d.hi
    d["overlap"] = d.below & d.above
    d["lower_penalty"] = 10 * (d.lo - d.y) * d.below
    d["upper_penalty"] = 10 * (d.y - d.hi) * d.above
    d["interval_score"] = d[TERMS].sum(axis=1)
    d["mean_set_width"] = d.signed_span.clip(lower=0)
    d["empty_set_rate"] = d.signed_span < 0
    d["marginal_coverage"] = ~(d.below | d.above)
    for col in [*TERMS, "interval_score", "mean_set_width"]:
        d["scaled_" + col] = d[col] / d.scale
    return d


def _average(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = d.groupby(keys, sort=True)
    avg = g[VALUES].mean()
    avg["n_nodes"] = g.node.nunique()
    avg["n_weeks"] = g.week.nunique()
    avg["n_obs"] = g.size()
    return avg.reset_index()


def _verify(actual: pd.DataFrame, name: str, keys: list[str]) -> None:
    observed = actual.set_index(keys).sort_index()
    stored = pd.read_parquet(SOURCE / f"{name}.parquet").set_index(keys).sort_index()
    pd.testing.assert_index_equal(observed.index, stored.index)
    # Compare the independently aggregated component sum against the published score.
    for col, parts in [("interval_score", TERMS), ("scaled_interval_score", SCALED)]:
        np.testing.assert_allclose(
            observed[parts].sum(axis=1), stored[col], rtol=1e-12, atol=1e-12
        )
    np.testing.assert_allclose(observed[STORED], stored[STORED], rtol=1e-12, atol=1e-12)


def _paired(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    pivot = table.set_index(keys + ["controller"]).sort_index()
    pieces = []
    for target, reference in [("pi", "raw"), ("pi_norm", "raw"), ("pi_norm", "pi")]:
        a = pivot.xs(target, level="controller")
        b = pivot.xs(reference, level="controller")
        pd.testing.assert_index_equal(a.index, b.index)
        diff = a[VALUES] - b[VALUES]
        pieces.append(
            diff.join(a[["n_nodes", "n_weeks", "n_obs"]]).assign(
                controller=target, reference_controller=reference
            )
        )
    return pd.concat(pieces).reset_index()


def _plot(levels: pd.DataFrame, path: Path) -> None:
    data = levels.query("level == 'leaf_mean'")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True, layout="constrained")
    for ax, rec in zip(axes.flat, RECS, strict=True):
        subset = data.query("reconciler == @rec").set_index(["controller", "model"])
        for j, ctrl in enumerate(CTRLS):
            group = subset.loc[ctrl].loc[MODELS]
            x = np.arange(8) + (j - 1) * 0.26
            pos = np.zeros(8)
            neg = np.zeros(8)
            for col, color in zip(
                SCALED, ["#5585b6", "#e59b47", "#48856d"], strict=True
            ):
                val = group[col].to_numpy()
                ax.bar(
                    x,
                    val,
                    width=0.24,
                    bottom=np.where(val >= 0, pos, neg),
                    color=color,
                    label=col.removeprefix("scaled_") if j == 0 else None,
                )
                pos += val.clip(min=0)
                neg += val.clip(max=0)
        ax.set_title(rec)
        ax.set_xticks(np.arange(8), MODELS, rotation=34, ha="right")
        ax.axhline(0, color="black", lw=0.5)
    axes[0, 0].legend()
    fig.supylabel("Mean scaled score contribution (51 states/DC)")
    fig.suptitle("Within each model, left to right: raw, original PI, normalized PI")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Validate the source bundle and write reproducible descriptive evidence."""
    manifest = SOURCE / "manifest.json"
    if _digest(manifest) != MANIFEST_SHA:
        raise ValueError("Source manifest SHA-256 differs from the published v2 bundle")
    meta = json.loads(manifest.read_text())
    for name, sha in meta["artifacts"].items():
        if _digest(SOURCE / name) != sha:
            raise ValueError(f"Source artifact SHA-256 mismatch: {name}")
    nodes = LEAVES + ["us", "as", "gu", "mp", "pr", "vi"]
    weeks = pd.date_range("2021-12-25", "2023-03-04", freq="7D")
    expected = pd.MultiIndex.from_product(
        [MODELS, nodes, weeks, RECS, CTRLS], names=KEY
    )
    frame = pd.read_parquet(SOURCE / "intervals.parquet")
    validate_pairs(frame, expected)
    d = components(frame)
    node = _average(d, [*CELL, "node"])
    endpoint = d[d.node.isin([*LEAVES, "us"])].copy()
    endpoint["level"] = np.where(endpoint.node == "us", "us", "leaf_mean")
    level = _average(endpoint, [*CELL, "level"])
    week = _average(endpoint, [*CELL, "level", "week"])
    _verify(node, "metrics", [*CELL, "node"])
    _verify(level, "level_metrics", [*CELL, "level"])
    node_delta = _paired(node, ["model", "reconciler", "node"])
    week_delta = _paired(week, ["model", "reconciler", "level", "week"])
    endpoint_delta = node_delta[node_delta.node.isin([*LEAVES, "us"])].copy()
    endpoint_delta["level"] = np.where(endpoint_delta.node == "us", "us", "leaf_mean")
    summaries = []
    for table, unit in [(endpoint_delta, "node"), (week_delta, "week")]:
        groups = table.groupby([*CELL, "reference_controller", "level"])
        q = (
            groups[VALUES]
            .quantile([0.1, 0.5, 0.9])
            .rename_axis(index={None: "quantile"})
        )
        counts = groups.agg(n_units=(unit, "size"), n_obs=("n_obs", "sum"))
        summaries.append(q.join(counts).reset_index().assign(unit=unit))
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for name, table in [
        ("pi_nodes", node),
        ("pi_levels", level),
        ("pi_weeks", week),
        ("pi_node_deltas", node_delta),
        ("pi_week_deltas", week_delta),
        ("pi_delta_quantiles", pd.concat(summaries)),
    ]:
        path = OUT / (name + ".csv")
        table.to_csv(path, index=False)
        files.append(path)
    path = OUT / "pi_observations.parquet"
    d.assign(n_obs=1)[[*KEY, "y", "lo", "hi", "scale", *VALUES, "n_obs"]].to_parquet(
        path, index=False
    )
    files.append(path)
    path = OUT / "pi_components.png"
    _plot(level, path)
    files.append(path)
    audit = {
        "command": "uv run --no-sync python -m scripts.analysis.model_benchmarks_v2_diagnostics",
        "script_sha256": _digest(Path(__file__)),
        "source_manifest_sha256": MANIFEST_SHA,
        "source_run_git_sha": meta["git_sha"],
        "verified_artifacts": len(meta["artifacts"]),
        "inputs": {
            name: meta["artifacts"][name]
            for name in [
                "intervals.parquet",
                "metrics.parquet",
                "level_metrics.parquet",
            ]
        },
        "outputs": {p.name: _digest(p) for p in files},
        "interpretation": "Post-hoc descriptive comparisons. Signed span enters the score even for empty intervals; physical width is nonnegative. Below and above can overlap. Normalized PI changes both scale and KI.",
    }
    (OUT / "pi_manifest.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
