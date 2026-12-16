from collections import Counter

import pytest

from src.evaluation.stats import cluster_bootstrap_ci, cluster_resamples, load_grouped_predictions


def test_whole_unequal_clusters_with_replacement():
    rows = [dict(group_id="a", id=1), dict(group_id="a", id=2), dict(group_id="b", id=3)]
    sizes = set()
    for sample in cluster_resamples(rows, n_resamples=100):
        counts = Counter(row["id"] for row in sample)
        assert counts[1] == counts[2]
        assert counts[1] + counts[3] == 2
        sizes.add(len(sample))
    assert sizes == {2, 3, 4}


def test_percentiles_and_undefined_metrics():
    rows = [dict(group_id=g, value=i) for i, g in enumerate(["a", "b"])]

    def mean(sample):
        return sum(r["value"] for r in sample) / len(sample)

    ci = cluster_bootstrap_ci(rows, mean)
    assert ci == cluster_bootstrap_ci(rows[::-1], mean)
    assert (ci["lower"], ci["estimate"], ci["upper"]) == (0, .5, 1)
    assert ci["n_groups"] == 2 and ci["valid_resamples"] == 1000
    undefined = cluster_bootstrap_ci(rows, lambda sample: None, n_resamples=10)
    assert undefined["lower"] is None and undefined["valid_resamples"] == 0
    with pytest.raises(ValueError, match="group_id"):
        cluster_bootstrap_ci([{}], mean)
    with pytest.raises(ValueError, match="two"):
        cluster_bootstrap_ci(rows[:1], mean)


def test_group_join(tmp_path):
    emails = tmp_path / "rows.csv"
    predictions = tmp_path / "predictions.csv"
    emails.write_text("id,group_id\na,p01_s13\nb,p01_s13\nc,p02_s03\n")
    predictions.write_text("id,pred\nc,0\nb,1\na,0\n")
    rows = load_grouped_predictions(predictions, emails)
    assert [r["group_id"] for r in rows] == ["p02_s03", "p01_s13", "p01_s13"]
    predictions.write_text("id,pred\nx,0\n")
    with pytest.raises(ValueError, match="unmatched"):
        load_grouped_predictions(predictions, emails)
