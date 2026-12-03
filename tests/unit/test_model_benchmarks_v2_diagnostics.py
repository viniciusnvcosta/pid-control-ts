# ABOUTME: Exercise score decomposition on inverted and ordinary intervals.
# ABOUTME: Reject incomplete or unpaired panels and verify state/DC membership.
import pandas as pd
import pytest

from scripts.analysis import model_benchmarks_v2_diagnostics as diag


def test_components_and_node_scales():
    frame = pd.DataFrame(
        {
            "node": ["ny", "ny", "dc"],
            "y": [2, -4, 0],
            "lo": [4, -5, 0],
            "hi": [1, -2, 0],
        }
    )
    scored = diag.components(frame)
    assert scored.scale.tolist() == [3, 3, 1]
    assert scored.signed_span.tolist() == [-3, 3, 0]
    assert scored.lower_penalty.tolist() == [20, 0, 0]
    assert scored.upper_penalty.tolist() == [10, 0, 0]
    assert scored.mean_set_width.tolist() == [0, 3, 0]
    assert scored.overlap.tolist() == [True, False, False]
    assert scored.scaled_interval_score.tolist() == [9, 1, 0]
    assert scored.marginal_coverage.tolist() == [False, True, True]


@pytest.mark.parametrize("failure", ["truth", "missing", "duplicate"])
def test_paired_grid(failure):
    keys = pd.MultiIndex.from_product(
        [["a"], ["ny"], [1], ["none"], ["raw", "pi"]], names=diag.KEY
    )
    frame = keys.to_frame(index=False).assign(y=1, lo=0, hi=2)
    if failure == "truth":
        frame.loc[1, "y"] = 2
    elif failure == "missing":
        frame = frame.iloc[:1]
    else:
        frame = pd.concat([frame, frame.iloc[:1]])
    with pytest.raises(ValueError, match="ny"):
        diag.validate_pairs(frame, keys)


def test_endpoint_membership():
    expected = set(
        "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".lower().split()
    )
    assert set(diag.LEAVES) == expected
