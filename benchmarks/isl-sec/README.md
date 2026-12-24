# SEC cash-flow reports

Current builds use complete Python exports. The compiler discovers the
ordered report columns, stages fresh sources and plans, and checks the
input files and ABI before the native build. The exported Python host
remains available for other Cells.

For current source revisions, portable timing and open qualification
items, see the [compiler and SEC handover](../handover/README.md).

* The companion lifelib checkout provides the 19 US and UK reports.
  Its `benchmarks/sec/reports.json` contains the input limits, execution
  options and two threshold queries. Run the following command from that
  checkout with this compiler installed. A new output directory is required.

  ```bash
  python benchmarks/sec/current.py --output /tmp/sec-current --jobs 2
  ```

* The [Japanese guide](JAPAN.md) covers nine Japanese products.
  All nine adjusted models support fixed ISL reports. On unmodified
  upstream models eight use fixed reports and Whole Life uses the
  explicit demand engine. Both workflows share the upstream reference.

An accepted build checks policy and portfolio cash flows against the live
reference with a tolerance of 1e-6 plus 1e-10 times the magnitude of the
reference. Measure projection, binding and
CSV-to-report times separately. A successful plan alone gives no timing
or financial accuracy guarantee.

## Historical study

[sec-study-v1.zip](sec-study-v1.zip) preserves all 238 files of the
pre-cleanup benchmark directory including historical scripts, receipts,
the formula restoration experiments and the original reproduction guides.
Its SHA-256 is `a4aa918bce6ddfdaf03d8e0f26770cae3bd1dd5ead9f1dcc897811c6fa4f4f26`.
Extract to a separate directory before reading or verifying past results.

```bash
python -m zipfile -e benchmarks/isl-sec/sec-study-v1.zip /tmp/sec-study-v1
python /tmp/sec-study-v1/benchmarks/isl-sec/verify_results.py
```

The offline verifier covers the pinned comparison with `4e18adeb`.
Rebuilding those experiments requires the revisions in the archived
guides. The current compiler has retired the private planner interface
used by historical drivers.
