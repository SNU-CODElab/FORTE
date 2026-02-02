# FORTE: Online DataFrame Query Optimizer

FORTE (**F**lexible and p**O**rtable DataFrame query **R**ewri**TE**r) is the first online, source-to-source query optimizer that unifies multiple DataFrame libraries under a shared intermediate representation (DFL). It translates user programs written against pandas, Polars, Modin, or pandas-on-Spark APIs into a DataFlow Language (DFL), applies algebraic rewrites using a learned cost model, and either executes the optimized plan or emits backend-specific code.

## Paper Reference

> **FORTE: Online DataFrame Query Optimizer**
> CGO 2026
>
> *Abstract*: DataFrame libraries are widely adopted in data science for their flexible, Pythonic interfaces, but their fragmented APIs and unstructured query patterns limit systematic optimization. We present FORTE, the first online, source-to-source query optimizer that unifies multiple DataFrame libraries under a shared intermediate representation (DFL). DFL makes DataFrame semantics explicit, enabling composable and portable rewriting rules such as UDF lifting/lowering, loop lifting, and API tuning, alongside classical rewrites. FORTE employs a lightweight, learned cost model and greedy search to apply these rewrites with negligible overhead. Our evaluation shows speedups up to 52.53× (3.7× on average) across Pandas, Modin, Polars, and Pandas-on-Spark.

## Key Features

- **Multi-library support**: Pandas, Polars, Modin, Pandas-on-Spark
- **DFL intermediate representation**: Library-neutral with explicit DataFrame semantics
- **Rewriting rules**: UDF lifting/lowering, loop lifting, API tuning, predicate/projection pushdown, CSE, DCE
- **Learned cost model**: Linear regression with cardinality estimation
- **Cross-library transpilation**: Compile Pandas code to run on Polars

## Quick Start
1. Create a Python 3.10+ environment and install the dependencies in `evaluation/requirements.txt` (or use `evaluation/environment.yml` with `conda`).
2. Run `bash evaluation/setup.sh` to download and unpack the benchmark datasets referenced in the paper.
3. Invoke the CLI to inspect or execute a query, e.g.:
   ```bash
   python forte/forte.py pandas path/to/query.py emit_opt_lib
   ```
   The CLI accepts `library` ∈ {`pandas`, `polars`, `modin`, `pd-on-spark`} and `action` ∈ {`original`, `emit_dfl`, `emit_opt_dfl`, `emit_opt_lib`, `execute`}.

## Components
- **CLI (`forte/forte.py`)** parses arguments, loads the input Python source, translates it to DFL, applies rewrites, and either prints or executes the optimized program.
- **Py2DFL Translator (`forte/Py2DFLTranslator/`)** contains the parsers and mappings that walk a pandas/Polars AST and emit the DFL representation for each API call.
- **IR (`forte/IR/DFL.py`)** defines the core DFL operators, schemas, and helper utilities used across the optimizer.
- **Rewriting Rules (`forte/RewritingRules/rewriting_rules.py`)** holds algebraic transformations (e.g., predicate pushdown, join reordering) that simplify or reorder the DFL plan.
- **Optimizer (`forte/optimizer/`)** couples plan rewrites with PG-style cardinality models and learned cost models (see `card_model.py`, `pattern_matcher.py`, and the serialized `*_cost_model.pkl` files) to choose backend-specific plans or to cross-compile queries.
- **DFL→Library Translators (`forte/DFL2PyTranslator/`)** turn optimized DFL plans back into executable pandas or Polars code.
- **Evaluation Suite (`evaluation/`)** offers reproducible drivers for the PDS-H and real-world benchmarks, dataset preparation (`setup.sh`), plotting helpers, and scripts for training card/cost models.
- **Benchmarks (`benchmarks/`)** stores workload definitions for PDS-H and real-world tasks, organized by backend (pandas, polars, modin, pd_on_spark).

## Directory Layout
```
FORTE/
├── README.md
├── benchmarks/
│   ├── PDS-H-bench/            # Scale-out synthetic workloads per backend
│   └── real-world-bench/       # Real applications mirrored for each backend
├── evaluation/
│   ├── pds_h_*.py              # Scripts to run PDS-H baseline vs. FORTE
│   ├── rw_*.py                 # Scripts for the real-world workload study
│   ├── build_card_models.py    # Collects statistics used by the optimizer
│   ├── train_cost_models.py    # Trains learned cost models from logs
│   ├── environment.yml         # Conda environment alternative
│   └── setup.sh                # Downloads datasets referenced in the paper
└── forte/
    ├── forte.py                # Entry-point CLI
    ├── Py2DFLTranslator/       # pandas & Polars front-ends
    ├── DFL2PyTranslator/       # Back-end code generators
    ├── IR/                     # DFL data structures and utilities
    ├── RewritingRules/         # Algebraic transformation set
    └── optimizer/              # Cost-based optimizer and model artifacts
```

## Reproducing Results
- PDS-H benchmarks: use `evaluation/pds_h_baseline.py` and `evaluation/pds_h_forte.py` with the datasets downloaded via `setup.sh`; the scripts accept dataset roots and emit detailed timing logs.
- Real-world benchmarks: invoke `evaluation/rw_baseline.py`, `evaluation/rw_dias.py`, and `evaluation/rw_forte.py` to compare against the published baselines; plotting helpers in `evaluation/plot.py` aggregate the resulting CSVs.
- Cost/cardinality models: regenerate inputs with `evaluation/build_card_models.py`, then train models with `evaluation/train_cost_models.py` before placing the resulting `*.pkl` files under `forte/optimizer/`.