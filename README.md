# Dual-budget response surfaces

Choose the experiment by how the workload changes. Both versions return an executable allocation for a permit limit and a cost limit.

| Workload | Entry point | Recorded measurements |
| --- | --- | --- |
| Changing task cohorts across epochs | [Dynamic admission · v2.0.0](dynamic-admission/README.md) | [32-core report](dynamic-admission/reference/REPORT.md) and [individual records](https://github.com/XSherkey/dual-budget-response-surfaces/releases/tag/v2.0.0) |
| Queries on a fixed snapshot | [Original v1.0.0 tree](https://github.com/XSherkey/dual-budget-response-surfaces/tree/v1.0.0) and the instructions below | [Baseline and supplemental archives](https://github.com/XSherkey/dual-budget-response-surfaces/releases/tag/v1.0.0) |

For **v2.0.0**, start with the following commands from the repository root. Verification uses the Python standard library.

```sh
cd dynamic-admission
python verify.py
```

Use separate environments for the two versions. The root-level commands below reproduce the fixed-snapshot experiments. The dynamic experiments have their own requirements, inputs, tests and output directory.

---

## Compiling Dual-Budget Response Surfaces for Fixed Multi-Cluster Scheduling Snapshots

This research artifact contains Exact-DP, Approx-Index, comparison methods, frozen benchmark inputs and queries, and the evidence behind the paper's tables. Each compiled query returns a feasible allocation witness under a permit limit and a cost limit.

### Quick start

Verify the frozen source, input, query, and exact-reference checksums with Python 3.11 or later. This command uses only the standard library.

    python reproduce.py verify

The frozen experiment code targets x86-64 Linux. The measured cloud environment used Python 3.14.6, oneTBB, and HiGHS 1.16.0. The package versions are recorded in results/environment.json. Install the runtime and run the exhaustive checks on a machine with at least four available logical CPUs.

    python3.14 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python reproduce.py smoke

If Numba cannot find oneTBB after installation, add the virtual environment's lib directory to LD_LIBRARY_PATH before running the benchmark. Smoke checks exercise the actual merge tree and compare the interval and pointwise kernels against exhaustive objectives over the small test envelopes.

### Code and data

- tpds_major_revision_20261202/exact_ablation.py contains exact local frontier construction and Exact-DP.
- tpds_major_revision_20261202/parallel_index.py contains Approx-Index, row grouping, and dominance pruning.
- tpds_major_revision_20261202/run_revision.py and incremental/increment.py contain the frozen benchmark workers. Sibling source directories contain their local dependencies.
- The baseline experiments directory and incremental/records include the frozen instance and query JSON files. The sibling protocol JSON files describe the suite, job keys, thread counts, and input hashes.
- results/ contains the supplemental analysis, structural checks, desktop summary, and the frozen table sources. The baseline experiments directory contains the main audit and summary, plus the desktop/cloud scaling CSV.
- The source PAI trace is available from [Alibaba PAI GPU Cluster Trace 2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020). The repository includes the derived replay snapshots and request sequences used by the paper. The official task-table archive checksum is cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5. The trace supplies task timing and GPU requests. Placement, costs, capacities, and budget streams are experimental.

The archive directories retain their original names so the frozen imports and protocol paths resolve. The benchmark source files in these directories are byte-for-byte copies.

### Original measurements and offline audit

Extract both archives from the corresponding GitHub Release directly into this repository root. They contain paths such as incremental/records and tpds_major_revision_20261202/experiments.

- tpds-baseline-records.zip includes the 1,675 frozen cloud jobs, their peak RSS records, and the 100 desktop strong-scaling jobs used in the cross-platform plot.
- tpds-supplemental-records.zip includes the 585 supplemental jobs and their peak RSS records.

    python reproduce.py audit

The audit reads archived witnesses and rebuilds the baseline and supplemental summaries using the original checking code. It writes the baseline summary in the baseline experiment directory and writes incremental/analysis.json. It can run on a different CPU configuration from the original benchmark.

The original performance protocol includes up to 32 physical cores and 64 logical processors. Timings are platform dependent. For a single fresh baseline run, use a clean copy of the source package with the frozen inputs present and choose a job key from the baseline protocol. The following one-thread example emits a new record and RSS sample. The worker reuses an existing result when both files for that key are present.

    cd tpds_major_revision_20261202
    python -c "import run_revision as r; p=r.prior.load(r.ROOT/'protocol_revision.json'); r.isolate(next(j for j in p['jobs'] if j['key']=='legacy_regions_naive_1_0'))"

The original full-suite protocol generation uses its original CPU topology and all benchmark prerequisites. The provided frozen inputs allow direct worker runs without rebuilding the protocol.
