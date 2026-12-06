# Cost-aware quantum best-arm identification

This repository reproduces the comparison of weak-only Q-Elim, strong-only BestArm, and Fusion with a shared maximum-interval chain. Fusion screens with Strong and runs one weak comparison per budget phase. The experiment samples ideal measurement outcomes on a classical computer. It counts Weak queries from the phase-estimation schedule and models the cost of variable-time Strong calls using the Appendix H convention.

## Run the checks and rebuild the figures

Use Python 3.12. Figure compilation needs `pdflatex` with the LaTeX `standalone` class and PGFPlots.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s experiments -p 'test_*.py'
python -m zipfile -e data/frozen_trials.zip output/fusion_search
python experiments/report_fusion_search.py \
  --manuscript output/fusion_search/manuscript_figure.tex
~~~

The reporter writes a bookmarked `output/fusion_search/fusion_comparison.pdf`, the TikZ sources, and the summary tables. The archived [confirmation summary](data/confirmation_summary.csv) includes paired cost intervals, correctness counts, and handoff sizes. The [exploratory summary](data/exploratory_summary.csv) covers all 140 tried settings.

## Rerun the simulations

Run the stages in order. Use a separate output directory to keep the frozen and regenerated runs side by side. Reduce the worker count if memory is limited.

~~~sh
for stage in pilot extend confirm sensitivity theory fixed wide; do
  python experiments/fusion_search.py "$stage" --workers 4 --output output/rerun
done
python experiments/report_fusion_search.py --input output/rerun
~~~

Pilot seeds 2000–2003 determine the selected gap profile and prices. The primary comparison uses 64 fresh paired relabelings per size at \(\delta=0.05\). The sensitivity checks use the first 16 of those pairs to vary the VTA prefactor and the middle-region flag model. The fixed-price and four-leading-arm checks use 32 separate seeds. All recorded statuses and raw weak and strong query ledgers are in [the frozen trial archive](data/frozen_trials.zip).

## Code

- `experiments/shared_screen.py` implements Fusion, the interval chain, and the shared-interval ablation.
- `experiments/quantum_bai.py` implements query accounting, the pure algorithms, and original Fusion for the ablation.
- `experiments/experiment_model.py` supplies the synthetic instances and the common measurement and query-cost model.
- `experiments/fusion_search.py` runs the search, confirmation, sensitivity checks, and supplemental comparisons.
- `experiments/report_fusion_search.py` verifies the paired trial records and produces the summaries and figures.

Weak follows [Wang et al. (2025), Algorithm 1](https://xuchuangw.com/assets/pdf/qbai-aaai-full-version.pdf). Strong follows [Wang et al. (2021), Algorithms 2–4](https://arxiv.org/pdf/2007.07049). The shared modeled cost uses [Wang et al. (2025), Eq. (6) and Appendix H](https://xuchuangw.com/assets/pdf/qbai-aaai-full-version.pdf#page=18).
