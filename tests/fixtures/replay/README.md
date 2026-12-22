# Offline replay tests

Run `python -m pytest tests` from the repository root. A clean checkout uses these derived
tables. An installed local archive takes precedence for the original integration checks.

* The before, dynamic and four fixed-horizon tables retain all rows and only the fields
  used to check quote parity, label timing, January through September coverage and
  stability of early forecasts. They test consistency of the saved results.
* The smaller training, history, panel and features files reproduce a T-10 decision
  on Smurfs with 21 prior training films. The test supplies the saved data in place
  of the archive readers. It runs the actual model fits and compares the probabilities
  with saved forecasts. The local test also verifies the full source hashes and
  uses the last available T-10 decision.
* The Phase 4 test generates twelve synthetic films in a temporary directory and
  exercises the normal raw quote reader and settlement cutoff.

To refresh after a study rebuild, run `python -m tests.build_replay_fixture` with
the complete archive installed and `src` on PYTHONPATH. Review the new study ID
and any changes to the selected film before committing. Keep the source data local.
