"""Training invariance without the private venue archive."""
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import dynamic_inputs as dyn


def sample():
    return pd.DataFrame([
        dict(event_id=i, movie_id=str(i), ticker=f"{i}-{k}", title="Film " + "x"*(i % 8),
             entry_ts=100+i//2, snapshot_ts=99+i//2, label_ts=102+i//2, horizon_days=7,
             mid_price=.4+.01*i, strike=k, actual_score=30+2*i, outcome_yes=int(30+2*i > k),
             is_festival_premiere=0, live_drift=.1)
        for i in range(24) for k in (40, 50, 60)])


def test_prefix_training_invariant_to_ties_unsettled_labels_and_future_rows():
    frame = sample()
    prefix = frame[frame.entry_ts <= 109].sample(frac=1, random_state=42)
    prefix.loc[prefix.label_ts >= 109, ["actual_score", "outcome_yes"]] = [1, 0]
    with patch.object(dyn.duckdb, "read_parquet") as read, patch.object(dyn.Path, "read_text", return_value="{}"):
        read.return_value.df.return_value = pd.DataFrame(columns=["movie_id"])
        full = dyn.predict(dyn.film_priors(frame))
        with patch.object(dyn.film, "fit", wraps=dyn.film.fit) as fit:
            early = dyn.predict(dyn.film_priors(prefix))
        for call in fit.call_args_list:
            assert call.args[0].index.is_monotonic_increasing
    assert early.film_train_n.max() >= 10
    assert early.s3_train_ts.max() > 0
    cols = ["ticker", "film_mean", "p_s3", "p_m2", "p_m3", "film_train_ts", "s3_train_ts"]
    pd.testing.assert_frame_equal(full.loc[full.entry_ts <= 109, cols], early[cols], atol=1e-10, rtol=0)


@pytest.mark.parametrize("column,value", [
    ("snapshot_ts", float("nan")), ("label_ts", 100), ("wiki_ts", float("nan")),
    ("production_ts", 100), ("film_train_ts", float("nan")),
])
def test_invalid_timing_rejected(column, value):
    frame = sample().iloc[:3].assign(film_mean=60., film_train_ts=0, production_ts=0, wiki_ts=0)
    frame[column] = value
    with pytest.raises(ValueError, match="quote|settlement|Missing or late"):
        dyn.predict(frame)
