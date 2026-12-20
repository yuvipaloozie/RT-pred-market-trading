# Literature Review & Research Foundation

This folder collects the core empirical and behavioral economics papers underpinning the **Rotten Tomatoes Prediction Market Quant Strategy** (`RT-pred-market-trading`).

> **Copyright note:** Only openly distributed working-paper PDFs from official academic archives (MPRA, NBER, EconStor/CESifo) are mirrored directly in this directory. Published journal versions behind publisher copyright walls are linked via their official DOIs/landing pages.

---

## Core Papers

| # | Authors & Year | Title | Venue / Archive | Local PDF / Official Link | Role in This Project |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Brown, Camerer & Lovallo (2012)** | *To Review or Not to Review? Limited Strategic Thinking at the Movie Box Office* | *AEJ: Microeconomics* 4(2): 1–26 | [AEA Official (DOI)](https://www.aeaweb.org/articles?id=10.1257/mic.4.2.1) | **Pre-Embargo Mechanism:** Proves studios "cold open" / delay review embargoes on weak films and crowds fail to unravel studio silence (level-$k$ thinking). Motivates our `T-14d`–`T-7d` Short-YES window & Phase 1 embargo-timing feature. |
| 2 | **Becker (2025/2026)** | *Microstructure & Wealth Transfer on Kalshi (72M+ Trades)* | Public Research & Open Dataset | [jbecker.dev](https://jbecker.dev) · [GitHub Dataset](https://github.com/Jon-Becker/prediction-market-analysis) | **Domain & YES Bias:** Documents the "Optimism Tax" (asymmetric YES overpricing) on Kalshi and shows mispricing is largest in **Entertainment & Sports** vs. near-efficient Finance/Macro markets. |
| 3 | **Bürgi, Deng & Whelan (2025/2026)** | *Makers and Takers: The Economics of the Kalshi Prediction Market* | MPRA Paper #126350 / UCD WP25/19 | [Burgi_Deng_Whelan_2025_Kalshi_Makers_Takers.pdf](./Burgi_Deng_Whelan_2025_Kalshi_Makers_Takers.pdf) · [MPRA](https://mpra.ub.uni-muenchen.de/126350/) | **Execution Friction:** Econometrically decomposes Kalshi maker vs. taker returns across price levels; justifies our Mid / Passive Maker / Aggressive Taker backtest separation. |
| 4 | **Snowberg & Wolfers (2010)** | *Explaining the Favorite-Longshot Bias: Is it Risk-Love or Misperceptions?* | *Journal of Political Economy* 118(4) / NBER WP #15923 | [NBER WP #15923](https://www.nber.org/papers/w15923) · [JPE DOI](https://www.journals.uchicago.edu/doi/abs/10.1086/655601) | **Cognitive Pricing Distortion:** Proves longshot overpricing stems from probability misperception (Prospect Theory), explaining why `P_mkt` is our #1 independent predictor of `(Y - P)` (`p = 0.000`) in 5-factor clustered OLS. |
| 5 | **Aguiar (2024/2025)** | *Bad Apples on Rotten Tomatoes: Critics, Crowds, and Gender Bias in Product Ratings* | *Marketing Science* / CESifo WP #11422 | [EconStor / CESifo #11422](https://hdl.handle.net/10419/307352) · [ifo Portal](https://www.ifo.de/en/publikationen/2024/working-paper/bad-apples-rotten-tomatoes-critics-crowds-and-gender-bias) | **Critic vs. Crowd Divergence:** Quantifies the structural gap between Rotten Tomatoes professional critics and self-selected crowd sentiment—motivating Phase 1 Regime A (Critic Priors vs. Audience Hype) and Regime B (Early-Review Shrinkage). |

---

## BibTeX Citations

```bibtex
@article{brown2012review,
  title={To Review or Not to Review? Limited Strategic Thinking at the Movie Box Office},
  author={Brown, Alexander L. and Camerer, Colin F. and Lovallo, Dan},
  journal={American Economic Journal: Microeconomics},
  volume={4},
  number={2},
  pages={1--26},
  year={2012},
  doi={10.1257/mic.4.2.1}
}

@techreport{burgi2025makers,
  title={Makers and Takers: The Economics of the Kalshi Prediction Market},
  author={B{\"u}rgi, Constantin and Deng, Wanying and Whelan, Karl},
  institution={MPRA / University College Dublin},
  number={126350},
  year={2025}
}

@article{snowberg2010explaining,
  title={Explaining the Favorite-Longshot Bias: Is it Risk-Love or Misperceptions?},
  author={Snowberg, Erik and Wolfers, Justin},
  journal={Journal of Political Economy},
  volume={118},
  number={4},
  pages={723--746},
  year={2010},
  doi={10.1086/655601}
}

@techreport{aguiar2024bad,
  title={Bad Apples on Rotten Tomatoes: Critics, Crowds, and Gender Bias in Product Ratings},
  author={Aguiar, Luis},
  institution={CESifo Working Paper Series},
  number={11422},
  year={2024}
}
```
