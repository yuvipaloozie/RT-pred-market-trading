"""Rebuild compact derived CI tables from a verified local archive. Run from repo root."""
import json
from pathlib import Path

import duckdb

from scripts import live_four_signals as live


def build():
    root = Path("tests/fixtures/replay")
    root.mkdir(parents=True, exist_ok=True)

    def save(name, frame, cols):
        duckdb.from_df(frame[cols.split()]).write_parquet(str(root / (name + ".parquet")), compression="zstd")

    def source(path):
        return duckdb.read_parquet(str(path)).df()

    panel, training, run = live._frozen()
    store = live.dyn.STORE
    common = "ticker entry_ts snapshot_ts yes_bid yes_ask label_ts outcome_yes p_m2 p_m3"
    # Preserve all keys and compared values, excluding unrelated source columns.
    save("dynamic_pure", panel, common + " horizon_days rt_verified film_mean p_s3")
    save("before", source(store.parent / "backfill/before/dynamic_pure.parquet"),
         "ticker entry_ts p_s3 film_mean p_m2 p_m3")
    for h in (14, 10, 7, 5):
        name = f"phase6_{h}_pure"
        save(name, source(store / (name + ".parquet")), common)

    # Use the first trained T-10 decision with two eligible strikes for this film.
    target = training[(training.horizon_days == 10) & (training.event_id == "KXRTSMURFS")].iloc[-1]
    ts = target.entry_ts
    assert target.n_train >= live.early.MIN_FILMS
    past = training.label_ts < ts
    current = (training.event_id == target.event_id) & (training.entry_ts == ts)
    save("training", training[past | current], "entry_ts label_ts event_id movie_id horizon_days mid_price outcome_yes Price T21 " +
         " ".join(f"T{h}_{i}" for h in (30, 21) for i in range(5)))
    keep = ((panel.horizon_days == 7) & (panel.label_ts < ts)) | (
        (panel.horizon_days == 10) & ((panel.entry_ts < ts) |
        ((panel.entry_ts == ts) & (panel.event_id == target.event_id))))
    save("panel", panel[keep], "event_id entry_ts label_ts horizon_days film_train_n film_train_ts lp diff hype cal_drift "
         "outcome_yes strike ticker title snapshot_ts close_ts yes_bid yes_ask mid_price live_drift embargo_proxy_ok p_s3")
    raw, wiki, prod = live._history()
    history = raw[(raw.horizon_days == 10) & (raw.label_ts < ts)].drop_duplicates("event_id")
    save("history", history, "event_id movie_id title entry_ts horizon_days label_ts actual_score")
    ids = set(history.movie_id) | {target.movie_id}

    def pick(records, keys):
        return {key: {k: v for k, v in row.items() if k in keys}
                for key, row in records.items() if key in ids and row["status"] == "ok"}

    metadata = dict(run=run,
        wiki=pick(wiki, "status latest_rev_ts cutoff_date wiki_edits_30d wiki_bytes_pre trouble_nlp_count".split()),
        production=pick(prod, ["status", "t14_rev_ts", "cutoff_t14", *live.dyn.film.PRODUCTION]))
    (root / "features.json").write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    build()
