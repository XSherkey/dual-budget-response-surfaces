"""Bounded diagnostic on replicated causal capacity components."""
import sys
sys.dont_write_bytecode = True

import hashlib
import itertools
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "v10_pilot"))
import pilot_core as core
from prepare_inputs import stress
from solver import greedy
from scipy.sparse import csr_matrix

OUT = HERE / "experiments"
OUT.mkdir(exist_ok=True)
METHODS = ("surface", "route_milp", "frontier_milp")
SNAPSHOTS = (1, 4, 8, 16, 32)
REPEATS = 3
LIMIT = 0.6


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def note(message):
    with (HERE / "PROGRESS.md").open("a", encoding="utf-8") as f:
        f.write(f"\n- {message}\n")
    print(message.encode("ascii", "backslashreplace").decode(), flush=True)


def design():
    cases = []
    for regions, seed in itertools.product((4, 16, 40), (710, 911)):
        inst = stress(size=6, seed=seed, clusters=regions)
        n = len(inst.routes)
        reference = inst.meta["B_hat"]
        k_values = sorted({round(n * p / 100) for p in (25, 35, 45, 55, 65, 75, 85, 100)})
        b_values = sorted({round(reference * p / 100) for p in (30, 45, 60, 75, 90, 100, 110, 120)})
        queries = list(itertools.product(k_values, b_values))
        random.Random(20261201 + regions).shuffle(queries)
        cases.append(dict(label=f"regions{regions}_seed{seed}", regions=regions, seed=seed,
                          envelope=[max(k_values), max(b_values)], queries=queries[:max(SNAPSHOTS)]))
    config = dict(cases=cases, snapshots=SNAPSHOTS, repeats=REPEATS, point_limit_seconds=LIMIT,
                  threads=1, generator="v7 stress(size=6, bridge=False), perturbed priorities",
                  cost="one unit per selected reservation and one per contact on its route",
                  query_policy="same fixed randomly ordered distinct budget pairs across methods",
                  outcome="all requested solutions proved optimal and with valid witnesses; compare paired full costs",
                  versions=dict(python=platform.python_version(), highspy=core.highspy.Highs().version(),
                                numpy=core.np.__version__, scipy=core.scipy.__version__),
                  hashes={str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p.relative_to(PAPER)): digest(p)
                          for p in (Path(__file__), PAPER / "v7/experiments/prepare_inputs.py",
                                    PAPER / "v7/experiments/solver.py", PAPER / "v10_pilot/pilot_core.py")})
    path = HERE / "protocol.json"
    if path.exists():
        # JSON arrays round trip as lists.
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(config)), "frozen protocol changed"
    else:
        save(path, config)
        note("Frozen cases, budgets, time limits and code hashes before timing.")
    return cases


class FrontierMILP:
    """Persistent integer master on the same nondominated component options."""

    def __init__(self, inst, k_max, b_max):
        self.inst = inst
        components = core.decomposition(inst)
        frontiers = [core.exact_frontier(inst, component, k_max, b_max)[0] for component in components]
        self.options = [option for frontier in frontiers for option in frontier]
        self.groups = [i for i, frontier in enumerate(frontiers) for _ in frontier]
        self.previous = []
        n = len(self.options)
        m = len(components)
        k, b, v, _ = zip(*self.options)
        col = list(range(n))
        rows = self.groups + [m] * n + [m + 1] * n
        matrix = csr_matrix(([1.0] * n + list(k) + list(b), (rows, col * 3)), shape=(m + 2, n))
        np = core.np
        self.indices = np.arange(n, dtype=np.int32)
        self.budget_rows = np.arange(m, m + 2, dtype=np.int32)
        self.h = core.highspy.Highs()
        for name, value in [("output_flag", False), ("threads", 1), ("random_seed", 0),
                            ("mip_rel_gap", 0.0), ("mip_abs_gap", 0.0), ("time_limit", LIMIT)]:
            self.h.setOptionValue(name, value)
        self.h.addVars(n, np.zeros(n), np.ones(n))
        self.h.changeColsIntegrality(n, self.indices, np.ones(n, dtype=np.uint8))
        self.h.changeColsCost(n, self.indices, -np.asarray(v, dtype=float))
        self.h.addRows(m + 2, np.full(m + 2, -np.inf), np.asarray([1] * m + [k_max, b_max], dtype=float),
                       matrix.nnz, matrix.indptr, matrix.indices, matrix.data)

    def solve(self, k, b):
        np = core.np
        self.h.changeRowsBounds(2, self.budget_rows, np.full(2, -np.inf), np.asarray([k, b], dtype=float))
        if self.previous:
            start = np.zeros(len(self.options))
            k_left, b_left = k, b
            for j in self.previous:
                ki, bi, _, _ = self.options[j]
                if ki <= k_left and bi <= b_left:
                    start[j] = 1
                    k_left -= ki
                    b_left -= bi
            self.h.setSolution(len(start), self.indices, start)
        self.h.run()
        info = self.h.getInfo()
        status = self.h.getModelStatus()
        solution = self.h.getSolution()
        self.previous = [j for j, val in enumerate(solution.col_value) if val > 0.5] if solution.value_valid else []
        assert len({self.groups[j] for j in self.previous}) == len(self.previous)
        routes = {}
        for j in self.previous:
            routes.update(self.options[j][3])
        out = core.checked(self.inst, routes, k, b)
        bound = -float(info.mip_dual_bound)
        out.update(optimal=status == core.highspy.HighsModelStatus.kOptimal, status=str(status),
                   dual_bound=bound if core.np.isfinite(bound) else None)
        return out


def benchmark(inst, setup, method):
    k_max, b_max = setup["envelope"]
    started = time.perf_counter()
    diag = {}
    try:
        if method == "surface":
            surface, diag = core.response_surface(inst, k_max, b_max)
            solve = lambda k, b: core.surface_query(inst, surface, k, b)
        elif method == "route_milp":
            model = core.ReusableMILP(inst)
            solve = lambda k, b: model.solve(k, b, limit=LIMIT)
        else:
            solve = FrontierMILP(inst, k_max, b_max).solve
    except core.Guard as e:
        return dict(guard=str(e), elapsed_ms=(time.perf_counter() - started) * 1000, queries=[])
    pre_ms = (time.perf_counter() - started) * 1000
    if method == "surface":
        # The interface explicitly reports a full exact surface when construction completes.
        diag = {k: diag[k] for k in ("max_beta", "peak_states", "value_and_parent_bytes", "local_ms", "global_ms")}
    answers = []
    for k, b in setup["queries"]:
        t0 = time.perf_counter()
        out = solve(k, b)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        out.setdefault("optimal", True)
        out.setdefault("status", "exact_surface")
        answers.append(dict(k=k, b=b, query_ms=elapsed_ms, cumulative_ms=(time.perf_counter() - started) * 1000,
                            solution=out))
    return dict(precompute_ms=pre_ms, queries=answers, diagnostics=diag)


def check_witness(inst, k, b, sol):
    load = Counter()
    cost = value = 0
    for p, route in sol["assignment"].items():
        assert tuple(route) in inst.routes[p]
        contacts = [inst.contacts[e] for e in route]
        assert contacts[0]["t"] >= inst.meta["recovery_epoch"]
        assert all(a["v"] == z["u"] and a["t"] < z["t"] for a, z in zip(contacts, contacts[1:]))
        load.update(route)
        cost += len(route)
        value += inst.weights[p]
    assert all(total <= inst.rho[e] for e, total in load.items())
    assert (sol["K"], sol["B"], sol["value"]) == (len(sol["assignment"]), cost, value)
    assert sol["K"] <= k and sol["B"] <= b
    if sol.get("optimal") and sol.get("dual_bound") is not None:
        assert abs(sol["dual_bound"] - value) < 1e-5


def check_local_frontiers(inst, envelope):
    """Independent enumeration of raw route choices before dominance."""
    k_max, b_max = envelope
    checks = 0
    for component in core.decomposition(inst):
        outcomes = set()
        for routes in itertools.product(*[(None, *inst.routes[p]) for p in component]):
            load = Counter(e for route in routes if route for e in route)
            k = sum(route is not None for route in routes)
            b = sum(load.values())
            if k <= k_max and b <= b_max and all(q <= inst.rho[e] for e, q in load.items()):
                value = sum(inst.weights[p] for p, route in zip(component, routes) if route)
                outcomes.add((k, b, value))
            checks += 1
        front = {(k, b, v) for k, b, v in outcomes
                 if not any(x <= k and y <= b and z >= v and (x, y, z) != (k, b, v) for x, y, z in outcomes)}
        assert front == {tuple(a[:3]) for a in core.exact_frontier(inst, component, k_max, b_max)[0]}
    return checks


def run_case(case, index):
    path = OUT / f"{case['label']}.json"
    if path.exists():
        return
    inst = stress(size=6, seed=case["seed"], clusters=case["regions"])
    components = core.decomposition(inst)
    assert len(components) == case["regions"] and all(len(c) == 6 for c in components)
    local_checks = check_local_frontiers(inst, case["envelope"])
    input_file = OUT / f"input_{case['label']}.json"
    save(input_file, core.dump(inst))
    runs = []
    for rep in range(REPEATS):
        shift = (index + rep) % len(METHODS)
        order = METHODS[shift:] + METHODS[:shift]
        results = {}
        for method in order:
            results[method] = benchmark(inst, case, method)
            note(f"{case['label']}: repetition {rep + 1}, {method} completed its timed run.")
        runs.append(results)
        save(OUT / f"checkpoint_{case['label']}.json", dict(case=case, runs=runs, finished=False))
    greedy_rows = []
    for k, b in case["queries"]:
        sols = [greedy(inst, k, b, efficiency=eff) for eff in (False, True)]
        for s in sols:
            check_witness(inst, k, b, s)
        greedy_rows.append([s["value"] for s in sols])
    checks = agreements = 0
    for q_index, (k, b) in enumerate(case["queries"]):
        exact_values = set()
        incumbents = []
        bounds = []
        for rep in runs:
            for run in rep.values():
                if not run["queries"]:
                    continue
                q = run["queries"][q_index]
                assert (q["k"], q["b"]) == (k, b)
                sol = q["solution"]
                check_witness(inst, k, b, sol)
                checks += 1
                incumbents.append(sol["value"])
                if sol.get("dual_bound") is not None:
                    bounds.append(sol["dual_bound"])
                if sol["optimal"]:
                    exact_values.add(sol["value"])
        assert len(exact_values) <= 1
        if exact_values:
            exact = next(iter(exact_values))
            assert max([*incumbents, *greedy_rows[q_index]]) <= exact
            assert all(bnd + 1e-5 >= exact for bnd in bounds)
            agreements += 1
    save(path, dict(case=case, n=len(inst.routes), n_columns=sum(map(len, inst.routes.values())),
                    component_sizes=list(map(len, components)), runs=runs, greedy_values=greedy_rows,
                    audit=dict(enumerated_local_choices=local_checks, checked_witnesses=checks,
                               points_with_exact_certificate_or_surface=agreements, input_sha256=digest(input_file))))
    note(f"{case['label']}: saved all results and witness audit.")


if __name__ == "__main__":
    cases = design()
    # Untimed warmup on a separate, smaller instance so environment setup is not charged to one method.
    warmup = dict(envelope=[4, 10], queries=[(4, 10)])
    tiny = stress(size=3, seed=0, clusters=1)
    for method in METHODS:
        benchmark(tiny, warmup, method)
    for index, case in enumerate(cases):
        run_case(case, index)
