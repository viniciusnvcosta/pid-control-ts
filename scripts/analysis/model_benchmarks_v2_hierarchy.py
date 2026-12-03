# ABOUTME: Pair saved hierarchy arms at identical nodes and target weeks.
# ABOUTME: Audit complete sums, recorded repairs and descriptive level differences.
"""Post-hoc hierarchy diagnostics on the frozen v2 evaluation window."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.analysis import model_benchmarks_v2_diagnostics as pi

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALL_LEAVES = [*pi.LEAVES, "as", "gu", "mp", "pr", "vi"]
RECS = pi.RECS
Q = ["q_lo", "q_med", "q_hi"]
SCORES = pi.VALUES
GROUP = ["model", "controller", "reconciler"]
ORIGIN = ["model", "reconciler", "week"]


def residuals(data: pd.DataFrame, keys: list[str], values: list[str]) -> pd.DataFrame:
    """Subtract the sum of all 56 leaves only for fully observed vectors.

    Args:
        data: Long table of root and leaf observations.
        keys: Columns identifying a hierarchy snapshot.
        values: Numeric quantities to sum.

    Returns:
        Signed residuals and missing leaf counts per snapshot.
    """
    result = {}
    for col in values:
        wide = data.pivot(index=keys, columns="node", values=col)
        leaves = wide.reindex(columns=ALL_LEAVES)
        result[col] = wide.us - leaves.sum(axis=1, min_count=56)
        result[col + "_missing_leaves"] = leaves.isna().sum(axis=1)
    return pd.DataFrame(result).reset_index()


def deltas(data: pd.DataFrame) -> pd.DataFrame:
    """Subtract unreconciled scores after checking observation keys and truth.

    Args:
        data: Scored observations for each reconciler.

    Returns:
        Matched score differences with node and endpoint labels.
    """
    keys = ["model", "controller", "week", "node"]
    arms = data.set_index([*keys, "reconciler"]).sort_index()
    ref = arms.xs("none", level="reconciler")
    pieces = []
    for rec in RECS[1:]:
        arm = arms.xs(rec, level="reconciler")
        pd.testing.assert_series_equal(arm.y, ref.y)
        diff = arm[SCORES].astype(float) - ref[SCORES].astype(float)
        pieces.append(diff.assign(reconciler=rec))
    out = pd.concat(pieces).reset_index()
    out["level"] = np.select(
        [out.node.eq("us"), out.node.isin(pi.LEAVES)],
        ["us", "leaf_mean"],
        default="territory",
    )
    return out


def recorded(grid: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach recorded residual vectors by target date and mark absent evidence.

    Args:
        grid: Expected model, reconciler and target-week keys.
        events: Recorded reconciliation diagnostic events.

    Returns:
        Residuals at both stages, with missing records represented by NaN.
    """
    result = grid.copy()
    for stage in ["pre", "post"]:
        rows = events.loc[events.name.eq(stage + "_repair_coherence_residual")].copy()
        rows["week"] = pd.to_datetime(rows.target_date)
        cols = [stage + "_" + col for col in Q]
        rows[cols] = pd.DataFrame(
            rows.value.map(json.loads).tolist(), index=rows.index, columns=cols
        )
        result = result.merge(
            rows[ORIGIN + cols], how="left", on=ORIGIN, validate="1:1"
        )
    return result


def _means(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    group = data.groupby(keys)
    return group[SCORES].mean().join(group.size().rename("n_obs")).reset_index()


def _plot(level: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for row, endpoint in enumerate(["leaf_mean", "us"]):
        for col, ctrl in enumerate(pi.CTRLS):
            ax = axes[row, col]
            subset = level.query("level == @endpoint and controller == @ctrl")
            for rec in RECS[1:]:
                points = (
                    subset[subset.reconciler.eq(rec)].set_index("model").loc[pi.MODELS]
                )
                ax.scatter(
                    points.scaled_interval_score,
                    np.arange(8),
                    label=rec,
                    s=36,
                    alpha=0.75,
                )
            ax.axvline(0, color=".5", lw=1)
            ax.set_yticks(np.arange(8), pi.MODELS if col == 0 else [])
            ax.set_title(f"{endpoint} · {ctrl}")
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("Mean paired scaled interval score difference from none (63 weeks)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Verify source and PI evidence, then export paired deltas and coherence evidence."""
    out = pi.OUT
    manifest = json.loads((pi.SOURCE / "manifest.json").read_text())
    if pi._digest(pi.SOURCE / "manifest.json") != pi.MANIFEST_SHA:
        raise ValueError("Source manifest identity mismatch")
    pi_manifest = json.loads((out / "pi_manifest.json").read_text())
    for directory, checks in [
        (pi.SOURCE, manifest["artifacts"]),
        (out, pi_manifest["outputs"]),
    ]:
        for file, digest in checks.items():
            if pi._digest(directory / file) != digest:
                raise ValueError(f"Evidence mismatch: {file}")
    obs = pd.read_parquet(out / "pi_observations.parquet")
    delta = deltas(obs)
    interval_sums = residuals(obs, ORIGIN + ["controller"], ["lo", "hi"])
    nodes = _means(delta, GROUP + ["level", "node"])
    endpoints = delta[delta.level.ne("territory")]
    weeks = _means(endpoints, GROUP + ["level", "week"])
    level = _means(endpoints, GROUP + ["level"])
    leaf = nodes.query("level == 'leaf_mean'").copy()
    leaf["sign"] = np.sign(leaf.scaled_interval_score)
    signs = (
        leaf.groupby(GROUP + ["sign"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={-1: "improved", 0: "tied", 1: "worsened"})
        .reset_index()
    )
    level = level.merge(
        signs.assign(level="leaf_mean"), on=GROUP + ["level"], how="left"
    )
    raw = pd.read_parquet(pi.SOURCE / "intervals.parquet").query("controller == 'raw'")
    base = pd.read_parquet(pi.SOURCE / "base_forecasts.parquet")
    base = base[base.week.isin(raw.week.unique())]
    keys = ["model", "node", "week"]
    none = raw[raw.reconciler.eq("none")].set_index(keys).sort_index()
    saved = base.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(none[Q], saved[Q])
    truth = none.y.unstack("model")
    if not truth.eq(truth.iloc[:, 0], axis=0).all().all():
        raise ValueError("Truth differs across models")
    truth_res = residuals(truth.iloc[:, 0].rename("y").reset_index(), ["week"], ["y"])
    sums = residuals(raw, ORIGIN, Q)
    events = pd.read_parquet(pi.SOURCE / "forecast_diagnostics.parquet")
    sums = recorded(sums, events)
    for col in Q:
        mask = sums["post_" + col].notna()
        np.testing.assert_allclose(
            sums.loc[mask, col], sums.loc[mask, "post_" + col], atol=1e-8
        )
    repairs = pd.read_parquet(pi.SOURCE / "quantile_repairs.parquet")
    calendar = base[["model", "forecast_date", "week"]].drop_duplicates()
    repairs["forecast_date"] = pd.to_datetime(repairs.forecast_date, format="ISO8601")
    repairs = repairs.merge(calendar, on=["model", "forecast_date"], validate="m:1")
    repairs["level"] = np.select(
        [repairs.node.eq("us"), repairs.node.isin(pi.LEAVES)],
        ["us", "leaf_mean"],
        default="territory",
    )
    entries = []
    for name, table in [
        ("node_deltas", nodes),
        ("week_deltas", weeks),
        ("levels", level),
        ("quantile_residuals", sums),
        ("interval_residuals", interval_sums),
        ("truth_residuals", truth_res),
        ("repairs", repairs),
    ]:
        path = out / f"hierarchy_{name}.csv"
        table.to_csv(path, index=False)
        entries.append(path)
    path = out / "hierarchy_observation_deltas.parquet"
    delta.to_parquet(path, index=False)
    entries.append(path)
    path = out / "hierarchy_levels.png"
    _plot(level, path)
    entries.append(path)
    audit = {
        "command": "uv run --no-sync python -m scripts.analysis.model_benchmarks_v2_hierarchy",
        "source_manifest_sha256": pi.MANIFEST_SHA,
        "script_sha256": pi._digest(Path(__file__)),
        "pi_manifest_sha256": pi._digest(out / "pi_manifest.json"),
        "verified_source_artifacts": len(manifest["artifacts"]),
        "outputs": {
            **pi_manifest["outputs"],
            **{p.name: pi._digest(p) for p in entries},
        },
    }
    (out / "diagnostics_manifest.json").write_text(
        json.dumps(audit, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
