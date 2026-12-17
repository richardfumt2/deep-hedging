# Citation audit — checked December 16, 2026

The report has five references. Each is cited in the body and supports the immediately associated background/method statement. Experimental claims come from this project's executed files rather than these sources. Author names, title, year, and identifier were checked against primary publisher, proceedings, or author-preprint pages. No source is cited as evidence for this project's measured performance.

## Black and Scholes (1973)

Fischer Black and Myron Scholes. *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy 81(3):637–654. DOI **10.1086/260062**.

Primary publisher record: https://www.journals.uchicago.edu/doi/abs/10.1086/260062  
Used for: the Black–Scholes theoretical pricing/delta benchmark. The long-put stock hedge sign follows from differentiating the put value and offsetting its exposure. The paper does not attribute jump-model fair prices, simulated parameters, or an empirically optimal hedge to this source.

## Buehler, Gonon, Teichmann, and Wood (2019)

Hans Buehler, Lukas Gonon, Josef Teichmann, and Ben Wood. *Deep Hedging*. Quantitative Finance 19(8):1271–1291. DOI **10.1080/14697688.2019.1571683**.

Primary publication identifier: https://doi.org/10.1080/14697688.2019.1571683  
Author preprint: https://arxiv.org/abs/1802.03042  
Used for: neural parameterization of trading strategies and portfolio-level risk optimization with frictions. The 2018 preprint date and 2019 journal publication date are distinguished; the report cites the 2019 journal article. The present project does not claim to have invented deep hedging.

## Cao, Chen, Hull, and Poulos (2021)

Jay Cao, Jacky Chen, John Hull, and Zissis Poulos. *Deep Hedging of Derivatives Using Reinforcement Learning*. **arXiv:2103.16409**.

Primary author-preprint record: https://arxiv.org/abs/2103.16409  
Used for: reinforcement-learning hedges with transaction costs and discussion of accounting and cash-flow approaches. The report explicitly cites the 2021 arXiv record; it does not invent journal volume/page information or identify that source's objective as identical to the present pure terminal-variance objective. The manuscript's internal date can differ from the arXiv posting date; the bibliography specifies its source type.

## Heess, Wayne, Silver, Lillicrap, Tassa, and Erez (2015)

Nicolas Heess, Greg Wayne, David Silver, Timothy Lillicrap, Yuval Tassa, and Tom Erez. *Learning Continuous Control Policies by Stochastic Value Gradients*. Advances in Neural Information Processing Systems, volume 28.

Published paper: https://proceedings.neurips.cc/paper_files/paper/2015/file/148510031349642de5ca0c544f31b2ef-Paper.pdf  
Proceedings record: https://proceedings.neurips.cc/paper_files/paper/2015/hash/148510031349642de5ca0c544f31b2ef-Abstract.html  
Used for: the general pathwise-gradient idea of differentiating sequential outcomes through dynamics. The current implementation does not claim to reproduce a learned dynamics model or an SVG actor–critic variant.

**Metadata discrepancy:** the proceedings landing-page metadata orders Erez before Tassa, but the published PDF byline orders **Tassa before Erez**. The report follows the published PDF byline, verified visually on page 1. Unverified page ranges were not added.

## Murray, Wood, Buehler, Wiese, and Pakkanen (2022)

Phillip Murray, Ben Wood, Hans Buehler, Magnus Wiese, and Mikko S. Pakkanen. *Deep Hedging: Continuous Reinforcement Learning for Hedging of General Portfolios across Multiple Risk Aversions*. **arXiv:2207.07467**.

Primary author-preprint record: https://arxiv.org/abs/2207.07467  
Used for: a related continuous actor–critic formulation covering general portfolios and multiple risk preferences. The report cites the 2022 arXiv version rather than supplying unverified final publication details. The current pathwise controller is distinguished from that actor–critic method.

## Non-paper verification sources

Official ICML 2025 instructions and example:
- https://icml.cc/Conferences/2025/AuthorInstructions
- https://media.icml.cc/Conferences/ICML2025/Styles/example_paper.pdf

These establish the formatting specification, not the course's length limit. The supplied ELEN E6885 assignment sets the five-page main-text limit and requires references, contributions, and GitHub code. See `paper/STYLE_PROVENANCE.md` for the exact local style provenance.

PyTorch 2.10 reproducibility note:
- https://docs.pytorch.org/docs/2.10/notes/randomness.html

This supports the warning that reproducibility is not universally guaranteed across releases/platforms or CPU/GPU, even when seeds are fixed. The exact-match claims in this release are based on actually rerunning the code, not on the documentation alone.

## Removed or narrowed claims

The audited paper contains no corporate-event allegation, no SEC/news citation, no claim that a particular event caused real-stock volatility, no historical market-data experiment, and no assertion that citations establish a globally optimal learned hedge. References are not used as evidence for the chosen synthetic volatility/jump parameters; those are declared modeling assumptions.

## Generic-release recheck

The five references and their associated claims were rechecked for release 1.2.0 on December 16, 2026. The Black–Scholes publisher record confirms the authors, 1973 date, volume, pages, and DOI. The Buehler publisher record and author preprint confirm the bibliography and friction-aware neural-hedging context. The Cao and Murray author-preprint records support the stated related-work summaries. Page 1 of the published Heess proceedings PDF was visually checked again for author order and the pathwise-gradient context. No bibliography entry changed during the generic framing revision.

The official ICML author instructions were reopened. Downloading the official style ZIP was attempted again and failed; the existing documented recovered style is therefore retained, not relabeled as an official downloaded archive.

## Version 1.3.0 manuscript revision

The bibliography entries are unchanged from the verified version 1.2.0. The revised prose retains the same related-work claims and method distinctions. No new external research claim or source was added. This release checks citation-key consistency during compilation and verifies that the bibliography text is unchanged; it does not represent a new web re-verification of the sources.
