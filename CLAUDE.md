# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This is a PIBIC (Brazilian undergraduate scientific initiation) research project implementing an
association-rule-based classifier inspired by the **CBA** algorithm (Classification Based on
Associations, Liu/Hsu/Ma 1998). It mines frequent itemsets to generate classification rules and
builds a classifier from them.

## Domain terminology

- **Itemset** — a set of items observed together in a transaction.
- **Support** — proportion of transactions containing a given itemset.
- **Confidence** — proportion of transactions with the antecedent (X) that also contain the
  consequent (Y).
- **Lift** — ratio of observed confidence to the confidence expected under independence; lift < 1
  means negative correlation, lift = 1 means independence, lift > 1 means positive correlation.
- **minsup / minconf** — user-defined minimum thresholds for support and confidence, used to filter
  which itemsets/rules are kept.
- **CAR (Class Association Rule)** — an association rule whose consequent is restricted to a class
  label, rather than any itemset.
- **CBA-RG (Rule Generation)** — the step that mines CARs (via Apriori- or FP-Growth-style frequent
  itemset mining, restricted to class-labeled consequents).
- **CBA-CB (Classifier Building)** — the step that prunes and orders CARs, then builds a classifier
  via database coverage. Two variants: **M1** (sequential prune-then-cover) and **M2** (prunes and
  covers simultaneously).

## Repository structure and the fase1/fase2 authorship split

The project is deliberately split into two phases to keep the PIBIC report's authorship claims
clear:

- **`fase1_exploracao/`** — code explored/adapted from [jirifilip/pyARC](https://github.com/jirifilip/pyARC)
  (MIT-licensed; Filip & Kliegr, 2018), used only to learn how CBA works. This is **not the
  bolsista's own work** — never treat code here as something to extend as if it were original, and
  never attribute it to the project author. If anything from this phase influences the final report
  or fase2_implementacao/, cite the original source explicitly.
- **`fase2_implementacao/`** — the actual from-scratch implementation, and the only code that counts
  as the bolsista's contribution for the PIBIC report:
  - `association_rules.py` — support, confidence, lift, and transactional encoding
  - `discretization.py` — equal-frequency (quantile) discretization of continuous attributes
  - `discretization_mdl.py` — entropy/MDL discretization (Fayyad & Irani), as in the CBA paper; optional
  - `apriori.py` — Apriori frequent-itemset mining (the one the classifier uses)
  - `fp_growth.py` — FP-Growth frequent-itemset mining (FP-Tree based alternative to Apriori; used only for
    cross-checking and benchmarks, not integrated into CBA-RG)
  - `pruning.py` — pessimistic rule pruning; optional, off by default
  - `cba.py` — CBA-RG (rule generation) and CBA-CB (classifier building, M1 variant; M2 is a
    later-phase extension, not yet implemented)
  - `cba_qs.py` — CBA-QS rule ordering (quality/simplicity score); implemented and unit-tested, but
    frozen and not validated. Its comparison against classic CBA is postponed to 2027

When asked to implement or fix the classifier itself, work in `fase2_implementacao/`, not
`fase1_exploracao/`. It is fine to read `fase1_exploracao/` for reference on how pyARC approached a
problem, but the `fase2_implementacao/` code must remain an independent implementation, not a copy.

`Baseline` is the working branch; `main` is what GitHub shows and is kept in sync with it. `Baseline` corrects the classic CBA per the supervisor's technical review (`docs/Relatório 02 - Codigo CBA.docx`,
findings A01–A12): M1 minimum-error prefix cut, one consequent per antecedent, exact-fraction precedence,
discretizer contracts (NaN rejected, degenerate cuts), group-aware CV (`group_column`), OOF predictions and
auditable run artifacts (`experimentos/auditoria.py`). CBA-QS (`cba_qs.py`) is frozen there and not validated.

Fase 1 (classic CBA baseline) is implemented and tested — see `tests/` for unit tests against a
hand-verifiable artificial dataset, and `experimentos/` for the reproducible experiment runner. It was
validated on five datasets from Table 1 of the CBA paper (German Credit, Glass, Breast Cancer, Heart
Cleveland, Vehicle; see `docs/VALIDACAO_SEMIC_5_Datasets.md`). The full 5-phase progression plan (baseline → controlled discretization/
threshold study → CBA-QS multicriteria rule selection → comparative evaluation → consolidation) is
documented in `docs/PIBIC___João_e_Fábio.pdf`; only phase 1 is done so far.

Other top-level paths:
- `rodar.py` — short command-line entry point; only wraps `experimentos/runner.py`
- `docs/` — the PIBIC review report and 5-phase progression plan (read before starting new phases)
- `datasets/` — `iris.csv`, `Pokemon.csv` and one folder per UCI dataset (raw files, CSV, README with
  provenance and decisions, `preparar_csv.py`); keep `database.sqlite` out of the repo, it's redundant
- `notebooks/` — Jupyter notebooks for exploration/visualization
- `tests/` — unit tests on a small hand-computable artificial dataset, plus runner, dataset and Table 1
  reproduction tests
- `experimentos/` — experiment runner (`runner.py`), YAML configs, and result logs; separate from
  `tests/` (unit tests) and `fase2_implementacao/` (pure implementation, no experiment/dataset logic)

## Environment

- Python 3.13 virtualenv at `.venv/`. Dependencies are pinned in `requirements.txt` (pandas, numpy,
  pyyaml, pytest) — install with `pip install -r requirements.txt`.
- Run tests with `pytest tests/`.
- `python rodar.py` lists the datasets; `python rodar.py glass` runs one (runner options can follow the
  name); `python rodar.py tabela1` reproduces and checks Table 1 of the partial report. For any other
  config: `python -m experimentos.runner --config <yaml>`.
- Running a dataset appends a line to the versioned `experimentos/resultados/resumo.csv`; `tabela1`
  writes nothing.
- No linter or build tooling is configured yet.