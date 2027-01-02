# NL · Released-model protocol

The December experiment is a historically reconstructed evaluation of a published model. The notebooks start with the release-gated run and retain the older research for context. Never combine the samples into one performance estimate.

## What is frozen

* [NoLBERT-Calls-2023](https://github.com/Shivesh777/NoLBERT-Calls/tree/bbfbe42915e75e1b27e4848e723030d5cdcadd1a) supplies the tokenizer and 12-layer DeBERTa checkpoint. The expected assembled SHA-256 is 443f9cc9fb24fdd5dead3f578b1689a2548c00c88d381654be9763175663cfb9.
* The [November 30 snapshot](https://github.com/Shivesh777/NoLBERT-Mentions/tree/87c1e2a2475abded49425f3ce97598a87da0be7a) supplies the interface, nine-feature definition, ten full heads and three text-only heads. Later copies used for retrieval must have identical Git blob IDs for the heads, encoder loader and head code. The December correction's price coefficients never enter the experiment. All neural weights are frozen. The [preprint](https://arxiv.org/abs/2611.41813) was submitted November 30. Commit dates and publication metadata are evidence of vintage, not archived proof of public visibility at every instant.
* Use the original query construction including case and alternatives. Use 180-word passages from the latest two available earlier calls, at most 64 per call, prepared and Q&A separated. Omit analyst and operator speech from the neural input. Include the operator for word counts. Match the published tokenization, length limits, mean pooling, L2 normalization and half-precision storage round trip. Use FP32 encoder computation. Average probabilities over heads.
* Each speech source must predate the listing month. All scheduled events in this sample were listed in July 2026 or later. The two newer published archives therefore precede every listing. There are no calls for the previous 30 days in any scored window, so season_30d is always set to the documented default zero. This is missing information. It does not measure actual peer silence. The eight prior calls refer to available history with calendar gaps. Speaker roles are approximations. The local inventory excludes multi-hit contracts.
* Local input preparation uses no outcome or quote in the neural features. Title text and rules rely on the historical export and are susceptible to subsequent changes. A model release gate cannot remove hindsight in selecting this research question or reconstruct contemporaneous access to every dataset. December dates were previously examined by the project. This is not a new prospective holdout.

## Timing and comparisons

At 00:00 UTC December 1, freeze the local calibration coefficients. Only contracts whose entire call was resolved before that timestamp and whose earlier horizon observation was already available enter estimation. Applying the released model to these historical inputs at fit time constructs training features. These predictions are never scored as earlier out-of-sample forecasts. No unresolved or test outcomes enter this fit. No cross-horizon training fallback is used. The same regularized logistic specification is estimated separately for each horizon and model on clipped log odds in [0.01, 0.99]. The training set must have at least 30 calls. Every contrast compares identical terms and price inputs. Score decision timestamps, not call dates, from December 1 onward. Preserve earlier NL quote and eligibility rules.

| Name | Inputs to local logistic regression |
|---|---|
| Price | Market reference alone |
| Fresh | Reference plus the local refreshed logistic history and negative-binomial count forecasts |
| Blend | Reference plus frozen EB V2 |
| Neural | Reference plus the released ten-head probability |
| Joint | Reference plus V2 and the released probability |
| NoPassages | Reference plus the same ten heads with both previous calls removed from attention, keeping word history and query |
| TextOnly | Reference plus the released three-head text model |
| Augmented | Reference plus Fresh inputs and the released probability |

NoPassages is a masking diagnostic. The heads were not trained specifically on this intervention. TextOnly uses different fitted heads. Differences between the published and local estimates can involve changes in firms, dates, transcript quality, missing peer information, costs, and calibration. No fractional attribution is causally identified. A seven-day gain of 3.9 per thousand is the published comparison. Compare to the pooled contract column, alongside the primary equal-call result and call bootstrap uncertainty. Horizons are correlated. Hold-to-settlement order replay uses only calls with a seven-day decision window starting on or after the gate. A missing early quote is an abstention. No orders are sent.

## Reproduction

Use the [NL environment and original inputs](README.md). The new modules use the existing local archive cache in %LOCALAPPDATA%/mentions_research. PyTorch 2.8.0, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.7.0 and huggingface-hub 0.36.2 were selected for Windows CPU inference. The support packages and model installation remain isolated. Use the published models for research and keep raw transcript bodies and embeddings outside the workspace.

~~~powershell
& $py -m earnings_nl.get_encoder
& $py -m earnings_nl.november
& $py -m earnings_nl.neural_inputs
$nlroot = "$env:LOCALAPPDATA\mentions_research\nolbert"
$env:PYTHONPATH = "$nlroot\support;$nlroot\lib;$env:PYTHONPATH"
$env:HF_HUB_OFFLINE = "1"
$env:TOKENIZERS_PARALLELISM = "false"
& $py -m earnings_nl.neural
& $py -m earnings_nl.neural_replay
& $py -m earnings_nl.neural_check
& $py -m earnings_nl.neural_books
& $py scripts/check_notebooks.py
~~~

The previous replay must have generated processed/scores.csv first. Rebuild the new modules whenever the old sample changes. Use neural_books as the publication entry point for the combined reports. The original books command alone publishes the pre-neural experiment.

## Audit files

The processed directory holds neural_inputs.csv (history and prior document hashes), neural.csv (retrospective input probabilities for training and scoring), encoder.json (reference check), neural_coefficients.csv, neural_test.csv (only decisions after the gate), neural_horizons.csv, neural_orders.csv, neural_trades.csv and nn_manifest.json. Only neural_test.csv supports reported held-out neural results. Verify the gate, disjoint event IDs, source dates, reference vectors and invariance of predictions and signal selection when future labels and delayed books change.
