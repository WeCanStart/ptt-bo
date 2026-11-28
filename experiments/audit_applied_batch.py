"""Audit completed trajectories against a batch manifest and shared initial design."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    groups = [(p, manifest["methods"]) for p in manifest["problems"]]
    groups += [("olympus_" + p, manifest["pool_methods"]) for p in manifest["pools"]]
    errors = []
    missing = []
    missing_tests = []
    checked = 0
    checked_tests = 0
    heldout_problems = {"lasso_diabetes", "lasso_breast", "hgb_breast", "hgb_digits",
                        "pendulum", "lassobench_diabetes", "lassobench_breast"}
    for problem, methods in groups:
        for seed in manifest["seeds"]:
            folder = args.batch / problem / str(seed)
            pool = problem.startswith("olympus_")
            design = None if pool else json.loads((folder / "design.json").read_text(encoding="utf-8"))
            first_x = None
            first_y = None
            for method in methods:
                path = folder / (method + ".json")
                if not path.exists():
                    missing.append(str(path))
                    continue
                result = json.loads(path.read_text(encoding="utf-8"))
                checked += 1
                x, y = result["X"], result["y"]
                prefix = f"{problem}/{seed}/{method}"
                if result["problem"] != problem or result["seed"] != seed or result["method"] != method:
                    errors.append(f"{prefix}: identity mismatch")
                if len(x) != manifest["budget"] or len(y) != manifest["budget"]:
                    errors.append(f"{prefix}: incorrect budget")
                initial_x = x[:manifest["n_init"]]
                if not pool and initial_x != design["X"]:
                    errors.append(f"{prefix}: initial design differs from saved design")
                if first_x is None:
                    first_x = initial_x
                elif initial_x != first_x:
                    errors.append(f"{prefix}: initial design differs across methods")
                if pool and len(set(result["selected_indices"])) != len(result["selected_indices"]):
                    errors.append(f"{prefix}: repeated pool candidate")
                if not all(math.isfinite(float(v)) for row in x for v in row):
                    errors.append(f"{prefix}: nonfinite input")
                if not all(0 <= float(v) <= 1 for row in x for v in row):
                    errors.append(f"{prefix}: input outside unit box")
                if not all(math.isfinite(float(v)) for v in y):
                    errors.append(f"{prefix}: nonfinite objective")
                if problem in heldout_problems:
                    testpath = folder / (method + "_test.json")
                    if not testpath.exists():
                        missing_tests.append(str(testpath))
                    else:
                        heldout = json.loads(testpath.read_text(encoding="utf-8"))
                        checked_tests += 1
                        if (heldout["problem"], heldout["seed"], heldout["method"]) != (problem, seed, method):
                            errors.append(f"{prefix}: heldout identity mismatch")
                        index = heldout["selected_index"]
                        if not 0 <= index < len(y) or y[index] != min(y):
                            errors.append(f"{prefix}: heldout point not selected by validation")
                        elif not math.isclose(float(heldout["validation_loss"]), float(y[index]),
                                              rel_tol=1e-9, abs_tol=1e-9):
                            errors.append(f"{prefix}: heldout validation value mismatch")
                        if not math.isfinite(float(heldout["test_loss"])):
                            errors.append(f"{prefix}: nonfinite heldout objective")
                initial_y = y[:manifest["n_init"]]
                if first_y is None:
                    first_y = initial_y
                elif any(not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
                         for a, b in zip(first_y, initial_y)):
                    errors.append(f"{prefix}: initial objective differs across methods")
    print(f"Checked {checked} trajectories and {checked_tests} heldout evaluations; "
          f"{len(missing)} trajectories and {len(missing_tests)} heldout evaluations not yet present.")
    if errors:
        raise SystemExit("\n".join(errors))
    if missing and not args.allow_incomplete:
        raise SystemExit("Missing trajectories:\n" + "\n".join(missing))
    if missing_tests and not args.allow_incomplete:
        raise SystemExit("Missing heldout evaluations:\n" + "\n".join(missing_tests))
    print("Trajectory checks passed.")


if __name__ == "__main__":
    main()
