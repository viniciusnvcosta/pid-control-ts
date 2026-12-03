# ABOUTME: Verify paired reconciler changes and complete-hierarchy residuals.
# ABOUTME: Distinguish missing recorded repair evidence from measured zero.
import json

import numpy as np
import pandas as pd
import pytest

from scripts.analysis import model_benchmarks_v2_hierarchy as h


def test_complete_sum_retains_territories_and_missing():
    data = pd.DataFrame(
        {"node": ["us", *h.ALL_LEAVES], "y": [60, *([1] * 56)], "week": 1}
    )
    assert h.residuals(data, ["week"], ["y"]).y.item() == 4
    data.loc[data.node == "as", "y"] = np.nan
    assert np.isnan(h.residuals(data, ["week"], ["y"]).y.item())


def test_pairing_preserves_levels_and_truth_dates():
    index = pd.MultiIndex.from_product(
        [["test"], ["raw"], [1], ["dc", "us"], h.RECS],
        names=["model", "controller", "week", "node", "reconciler"],
    )
    data = index.to_frame(index=False).assign(y=1)
    for col in h.SCORES:
        data[col] = ((data.node == "us") & (data.reconciler == "bottom_up")).astype(
            float
        )
    paired = h.deltas(data).query("reconciler == 'bottom_up'")
    assert paired.set_index("level").scaled_interval_score.to_dict() == {
        "leaf_mean": 0,
        "us": 1,
    }
    data.loc[0, "y"] = 2
    with pytest.raises(AssertionError):
        h.deltas(data)
    data.loc[0, "week"] = 2
    with pytest.raises(AssertionError):
        h.deltas(data)


def test_absent_record_retains_nan():
    dates = pd.date_range("2021-01-01", periods=2)
    grid = pd.DataFrame({"model": "m", "reconciler": "none", "week": dates})
    events = pd.DataFrame(
        [
            {
                "model": "m",
                "reconciler": "none",
                "target_date": dates[0],
                "name": stage + "_repair_coherence_residual",
                "value": json.dumps([0, 1, 2]),
            }
            for stage in ["pre", "post"]
        ]
    )
    out = h.recorded(grid, events)
    assert out.pre_q_lo.iloc[0] == out.post_q_lo.iloc[0] == 0
    assert out.loc[1, ["pre_q_lo", "post_q_lo"]].isna().all()
