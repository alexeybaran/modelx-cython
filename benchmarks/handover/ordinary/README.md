# Reproducing ordinary and prepared SEC timings

The portable harness consists of `stage_portable.py`, `run_portable.py` and `paired.py`. It expects a Linux host with Python, modelx, NumPy, pandas and `taskset`. The recorded qualification used Python 3.12, NumPy 2.3.5, Cython 3.3.2 and GCC 14. Use the same toolchain for both native builds.

Check out lifelib `5247f5d2fb4448065dccabcc5bdb8d2f23dcd613` for the unadjusted models. Build each model with the baseline compiler `14863cf22196860031d519ac4d012602bc645d3b` on one side and the candidate on the other. The original exporter for the baseline was modelx `2ea9cd2195c400e054b494c9646c0265cf11e9a7`. Both build directories contain a subdirectory named for each product, which holds its importable `*_nomx_cy` package. The stock per-library `build_sec_cy.py PRODUCT_DIR --out BUILD_DIR/NAME` is the standard build entry point. For the candidate CLI native-arithmetic campaign, export the same model into the same build layout and invoke `mx2cy NAME_nomx --spec spec_sec.py --sample sample_sec.py --native-arithmetic --translate-only` from the directory containing the export and its product CSVs. Then run `python setup.py build_ext --inplace` in that directory. Stage each producer’s native commands and effective flags beside its resulting binaries to distinguish same-flags and emitted-options comparisons.

From the folder containing the harness scripts, substitute your path values in the command below. The example runs the UK critical illness model. Pass any space-separated original SEC model names, or omit the names to run all available products. The staging step reads the original model and executes it through live modelx to obtain independent per-policy monthly reference frames.

```bash
python stage_portable.py \
  --libraries /absolute/path/to/upstream/lifelib/libraries \
  --upstream-builds /absolute/path/to/upstream-builds \
  --candidate-builds /absolute/path/to/candidate-builds \
  --work /absolute/path/to/ordinary-work \
  --historical-counts /absolute/path/to/audited-archived.csv \
  CI_UK_SEC

python run_portable.py \
  --manifest /absolute/path/to/ordinary-work/ordinary-manifest.json \
  --output /absolute/path/to/ordinary-results \
  --cpu 3 --reps 5 --financial-tolerance CI_UK_SEC
```

The historical-counts CSV is optional. `--copies N` controls uniform replication when a historical count is absent. Each copy retains the original policy cases and adjusts their physical CSV point identifiers, policy identifiers and point-indexed side tables. The CSVs are prepared outside timing. The selected processor must be in the machine’s allowed CPU set and should be free of other benchmark work.

The harness recreates a fresh model instance for every observation. The timer measures physical CSV reading, the stock projection-length pass, policy projection and aggregation, and construction of labeled monthly and annual tables. It excludes compilation, imports, report printing and reference checks. CSV hashes, native binary hashes, exact output hashes, per-phase timings and paired observations are in `portable/NAME/verified.json`. The summary gives elapsed throughput in thousands of policies per second and both elapsed and process-CPU speedups. The default checks exact output. Pass `--financial-tolerance` to use the benchmark agreement of `atol=1e-6` and `rtol=1e-10` at both report levels.

For prepared reports, stage the adjusted models with the UK/US
`current.py` or the compiler's Japanese `japan.py` builder. Add
`--candidate-mode prepared` to the staging command and pass its compiled
root as `--candidate-builds`. For a previous-prepared comparison, add
`--upstream-mode prepared` and provide its compiled root using
`--upstream-builds`. Set `PYTHONPATH` to include the compiler's
`benchmarks/isl-sec` and the UK/US fork's `benchmarks/sec` directories so
the worker can load the benchmark adapters.

Use the [previous adjusted policy counts](../evidence/previous-release-throughput.csv)
with `--historical-counts` for books of approximately 10,000 rows. The
timer includes binding and any required first-hit scan for prepared
reports. Both sides must read the staged policy CSV, and the receipt lists
the assumption CSVs opened by each side. Use `--financial-tolerance` for
prepared comparisons with different accumulation orders.
