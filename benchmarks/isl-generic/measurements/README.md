# Forward claims and reverse valuation

The [trial harness](../trials.py) priced 1,024 policies with three changing discount factors. A generic modelx export, sample and spec went through the normal CLI for each cache policy. The comparison used the [audited compiler](../../isl-sec/remediation/compiler.sha256) and the [updated compiler](../../isl-sec/semantics/compiler.sha256). This baseline differs from the UK and US comparison.

| Cache | Months | Before (ms) | Updated (ms) | Speedup | NumPy (ms) | Workspace bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| retain | 60 | 1.061 | 0.609 | 1.74× | 0.170 | 491,536 |
| retain | 360 | 6.690 | 3.045 | 2.20× | 1.085 | 2,949,136 |
| retain | 720 | 13.465 | 6.051 | 2.23× | 2.091 | 5,898,256 |
| recompute | 60 | 2.891 | 0.902 | 3.21× | 0.361 | 496 |
| recompute | 360 | 15.064 | 5.328 | 2.83× | 2.245 | 2,896 |
| recompute | 720 | 36.886 | 11.572 | 3.19× | 4.823 | 5,776 |

Times are medians of 60 warm trials per configuration on one logical CPU. The native report and NumPy alternated order within each build. Each block used 30 trials. Block one ran the [audited build](before-1.json) first, followed by the [updated build](after-1.json). Block two reversed the order, running the [update](after-2.json) then the [audited build](before-2.json). The NumPy column uses its observations paired with the updated build. Every opening reserve matched the corresponding NumPy calculation exactly for each trial, with four live modelx checks per 60-month run. NumPy was faster on this vectorizable workload.

With retention, claims survive between trials and use space proportional to policies times months. Recomputing claims needs one policy horizon and two scalar slots. Each run also owns 16,392 input bytes and 8,192 output bytes. These buffer sizes exclude the interpreter and allocator. The four records include all samples and single observations of build, bind and first-call latency. Build timings include other concurrent compilation work and are unsuitable for estimating a build speedup.

Reproduce on Linux from the compiler root in a fresh directory per build, using the [SEC environment](../../isl-sec/semantics/environment.json) and a CPU available to the process.

~~~bash
export PYTHONPATH="$PWD" CC=gcc CXX=g++ LDSHARED="gcc -shared"
export CFLAGS="-O3 -march=native -g0 -ffp-contract=off -fno-fast-math"
export CXXFLAGS="$CFLAGS" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
python benchmarks/isl-generic/trials.py /tmp/new-trials --build-only
taskset -c 2 python benchmarks/isl-generic/trials.py /tmp/new-trials --reuse --repeats 30
~~~
