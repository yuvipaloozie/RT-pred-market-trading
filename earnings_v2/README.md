# Earnings Base Rate V2

[EB-01 · Corpus](../notebooks/02_mentions/02_earnings_base_rate/eb_01_language_corpus.html) · [EB-02 · Models](../notebooks/02_mentions/02_earnings_base_rate/eb_02_probability_models.html) · [EB-03 · Validation](../notebooks/02_mentions/02_earnings_base_rate/eb_03_validation.html) · [Design](DESIGN.md)

## Decision

Keep this model as a research challenger. On 1,455 contracts from 113 late calls, event-weighted Brier loss improved from 0.2049 for the matched Base recipe to 0.1991 for V2. The paired gain was 0.00580 with a 95% listing-week bootstrap interval from 0.00280 to 0.01765. Only nine weeks contribute. The earlier MN study already examined this period.

Across March–December the 251 calls with issuer transcripts gained 0.01255 Brier points versus Base. The 146 other calls lost 0.00034, with an interval including zero. These groups differ by issuer and listing mix. The comparison motivates acquiring better coverage. Adding both attention sources and their availability flag to the ensemble improved late Brier by 0.00014 with an interval spanning zero. Over the rolling period the same addition made Brier 0.00013 worse.

On 829 priced contracts V2 scored 0.2116 and the later market midpoint scored 0.1972. The historical rule lost $4.70 on 152 one-unit simulated trades. No scanner or ledger consumes the model.

## What each probability means

* **whole_call** estimates a phrase appearing anywhere in the transcript, including questions. Language training includes firms without a listed market. Each 2017–25 archive call contributes 24 randomly selected tasks from a fixed 322-term business dictionary. The clean archive contains 33,030 calls at 682 symbols. A positive count uses case-insensitive word matching with slash alternatives, possessives and simple plurals. Text normalization and speaker eligibility are approximate.
* **if_listed** estimates YES settlement conditional on the phrase being listed. It is the mean of ridge logistic and shallow histogram boosting predictions. The venue selects unusually salient phrases. For a hypothetical unlisted pair this output is an extrapolation. Prefer whole_call for general language research. Coverage is the number of available historical calls capped at 12, divided by 12.
* **Base** is the MN market-free logistic recipe refit on identical post-publication training rows. Earlier MN results used a different, quote-selected population.
* V2 consumes recent listing frequency, independent of price. **NoAttention** removes listing activity, public edits and mapping availability. The fixed dictionary and study design reflect prior research knowledge. All 35 Wikipedia topics must be present before a full fit.

## Availability and limitations

The [pinned archive](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts/commit/dc9b436a0d8e02e62e393e1616a497fcd54b8b6c) ends May 15, 2025 and was public December 17, 2025. Keep its contents outside the workspace. Company names and hashes remain local. No archived information is used to forecast a market before January 2026. Internal language tests on 2024–25 data use only earlier quarters with a 14-day gap and are retrospective. The old archive cannot capture recent management changes.

Only public [Wikipedia revision timestamps](https://www.mediawiki.org/wiki/API:Revisions) and [existing MN venue data](../combined/README.md) enter the attention calculations. Listing rates are smoothed by one hit and ten opportunities. Revision counts receive one pseudo-edit per fortnight. The UTC cutoff is exclusive. Post hoc access to historical revision IDs cannot certify the original inventory of subsequently deleted edits. The archive, security identifiers, original terms, book depth and historical schedule may have changed. This is a reconstruction conditional on the surviving export. Preserve prospective snapshots for independent confirmation.

## Reproduce

Use the local Python 3.12 environment. In addition to the MN dependencies use pyahocorasick 2.3.1, scikit-learn 1.10.0, SciPy 1.18.1, threadpoolctl, narwhals, joblib and cloudpickle. From the root in PowerShell set

~~~powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$PWD\.venv\plot_libs;$PWD\.venv\audit_libs;$PWD;$PWD\scripts"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "2"
$py = "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
~~~

If missing, acquire the pinned source via `& $py -m combined.corpus` and revision metadata via `& $py -m earnings_v2.revisions`. Preserve the existing cache for exact replication. The local combined inventory, history and quote exports are prerequisites. The following rebuild is offline.

~~~powershell
& $py -m earnings_v2.corpus
& $py -m earnings_v2.language
& $py -m earnings_v2.model
& $py -m earnings_v2.test_v2
& $py -m earnings_v2.books
& $py -m earnings_v2.verify
& $py scripts/check_notebooks.py
~~~

To query a hypothetical issuer and phrase pair at a historical cutoff, run

~~~powershell
& $py -m earnings_v2.predict 2026-10 MSFT "gaming" "debt" "tariff"
~~~

Use March through December 2026 and a phrase indexed in processed/counts.npz. Queries refit the two historical language trees from counts and the settlement models from prior eligible rows. They use no live data. To extend the phrase vocabulary, add independent query keys in corpus.extract and regenerate the counts and downstream stages. Keep TASKS fixed for comparable results.

The local processed directory contains the source manifest, call index, counts, language test, transfer predictions, feature cutoffs, out-of-sample predictions and orders. The notebooks read these generated inputs. Rebuilding model artifacts is separate from rendering. Run tests before accepting a new vintage.
