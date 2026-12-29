# Dynamic admission with dual budgets

Update a compiled index as tasks change and query an executable allocation under a permit count and a cost cap. VW-Dyn stores numeric tables separately from the links used to reconstruct allocations. When an updated table has identical coordinates, the index can stop propagating values while keeping witnesses current.

[Read the benchmark report](reference/REPORT.md) · [Browse the tables](reference/) · [Download the records](https://github.com/XSherkey/dual-budget-response-surfaces/releases/download/v2.0.0/dynamic-admission-records-v2.0.0.tar.gz)

## Start with the published results

Run all commands below from the `dynamic-admission` directory. The folder is self-contained. The older fixed-snapshot experiments remain available in [v1.0.0](https://github.com/XSherkey/dual-budget-response-surfaces/tree/v1.0.0).

```sh
python verify.py
```

This standard-library check validates the source and input hashes in [bundle_manifest.json](bundle_manifest.json), the published reference files, and the recorded run identity. To regenerate the nine CSVs without a benchmark machine, use Python 3.12 with NumPy 2.4.6 and download the records asset linked above into this directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.6
python verify.py --records dynamic-admission-records-v2.0.0.tar.gz
```

The offline reduction checks the archive hash and the exact set of 1,380 jobs, verifies root comparisons and recorded audit totals, and compares all nine regenerated CSVs byte for byte with the published files. It uses a temporary directory with about 500 MiB of free space. Feasibility checks on actual allocations run during measurement. The archive retains the audit results. To check reconstructed allocations, rerun the benchmark.

To draw the four overview figures from the reference tables, install Matplotlib and run the plotting script.

```sh
python -m pip install matplotlib==3.11.0
python plot_results.py
```

The generated PDFs go to `figures/`.

## Run the algorithms

For the full workflow, use Linux x86-64, CPython 3.12, and an environment with TBB. The recorded run used [Python 3.12.16 and the versions listed here](reference/env_freeze.txt). The smoke check needs at least six available Numba threads for the tests. It uses two threads for timing and skips Linux placement.

```sh
python -m pip install -r requirements-cloud.txt
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:${LD_LIBRARY_PATH:-}"
python benchmarks/run_cloud_v4.py --smoke
```

The smoke command checks the bundle, runs all three Oracle suites, and exercises all five benchmark suites plus isolated memory workers. It uses the first two PAI-5min snapshots, eight requests per order and one repetition. Look for 27 records and zero mismatches or violations in `.cloud_prep/smoke/audit.json`. Smoke timings are for pipeline testing only.

To run just the 55 tests or verify the deterministic 160-domain streams, use the same environment.

```sh
NUMBA_THREADING_LAYER=tbb NUMBA_NUM_THREADS=6 python -m pytest -q tests
python benchmarks/generate_160_streams.py
```

### Reproduce the full benchmark

Provide 32 distinct physical cores, preferably on one NUMA node, at least 64 GiB of RAM, and working `numactl` and `util-linux` tools. Allow memory binding and access to the guest CPU topology. Budget several hours. The reference run took about 5 hours 10 minutes on one Xeon 6982P-C VM. No automatic shutdown is scheduled.

```sh
python benchmarks/run_cloud_v4.py --preflight-only
python benchmarks/run_cloud_v4.py
```

The full command also runs preflight. Keep Python assertions enabled. Each new run verifies the bundle and tests, checks CPU and memory binding on 1, 4, 16 and 32 physical cores, then executes five rotated repetitions after prewarming. It writes atomic records under `results_cloud/runs/` and a report under `results_cloud/`. To resume, repeat the command on the same boot with the same environment, paths, bundle and placement. Use a fresh checkout to start a new independent run. The published [reference directory](reference/) stays separate.

## Find an implementation or experiment

| Public name | Record label | Implementation |
| --- | --- | --- |
| VW-Dyn and VW-Dyn-NoStop | NB-VW and NB-VW-NoStop | [Logical links, epochs and updates](src/vw_decoupled_index.py), [coordinate alignment](src/vw_kernels.py) |
| Coupled-Dyn | NB-Coupled | [Coupled tree](src/dynamic_index.py), [witness identity](src/witness_identity.py) |
| Static-Spine and Static-Bal | FS and FB | [Tree mode selection](src/vw_decoupled_index.py), [static merge kernels](src/static_reference.py) |
| WADC ablation | WB-VW | [Differential kernels](src/wadc_kernels.py) |
| Exact-DP | Exact-DP | [Integer dynamic programming](src/cloud_exact.py) |
| PQ-FPTAS and memoized PQ-FPTAS | Per-Query FPTAS and Memoized Per-Query FPTAS | [Per-query solvers](src/per_query_fptas.py) |
| Memoized Warm Dual | Memoized Warm Dual | [Parallel search](src/phase2_parallel.py), [cache lifetime](benchmarks/cloud_worker.py) |

| Suite | Question | Reference tables |
| --- | --- | --- |
| A | How much time do true updates save, and how much comes from early stopping? | [Updates](reference/updates_cloud.csv), [speedups](reference/speedups_cloud.csv), [attribution](reference/attribution_nostop_cloud.csv) |
| B | When do chronological PAI queries amortize index maintenance? | [Service, exact gaps and crossovers](reference/e2e_cloud.csv) |
| C | How does execution scale under low and high churn? | [Strong scaling](reference/scaling_cloud.csv) |
| D | What do lookup, reconstruction and independent audit cost? | [Latency](reference/latency_cloud_us.csv), [WADC control](reference/wadc_ablation_cloud.csv) |
| E | How does compilation compare with solving each request? | [FPTAS batches](reference/fptas_baseline_cloud.csv) |
| A-Mem and E-Mem | How do logical storage and process peaks differ? | [Memory](reference/memory_cloud.csv) |

### Reading the measurements

- All 32 input streams use the same frozen inputs across paired methods. The tolerance is 5%. The integer optimum provides the quality reference. The independent audit runs outside service timers.
- The PAI cumulative crossover counts initial construction and all subsequent dirty updates. A blank crossover means the index did not retain a lead through the end. Repeated budgets can favor Memoized Warm Dual.
- Suite E charges one immutable build per method and repetition to each order. The 16- and 32-query batches use prefixes of the 1,024-query sequence. Stateless PQ runs row-serpentine and random. Memoized PQ uses Zipf and Repeat.
- Each memory job has its own process. Stateless PQ memory uses 64 strided requests including the joint maximum. Other E-Mem methods use 1,024 requests. Logical storage, 5 ms RSS samples and kernel high-water marks measure different quantities.

## Data and provenance

The six synthetic base instances and two protocols match frozen v1.0.0 inputs. The dynamic workload adds 26 synthetic update streams and six chronological replays derived from the [Alibaba PAI GPU Cluster Trace 2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020). The trace supplies task times and GPU requests. Placement options, capacities, prices, utilities and budget orders are experimental. The original trace archive is excluded. See Weng et al., [MLaaS in the Wild](https://www.usenix.org/conference/nsdi22/presentation/weng), NSDI 2022. Refer to the upstream source for data usage terms.

The [reference manifest](reference/manifest.json) distinguishes the recorded bundle and archive hashes from the public release hashes. Hostname, boot ID and private installation paths are redacted in public metadata and records. The reference report and CSVs retain their original bytes. The public snapshot omits internal planning files and offline development scripts, reads inputs directly from this directory and exposes the original reducer for offline checks. Reproductions generate their own run identity.
