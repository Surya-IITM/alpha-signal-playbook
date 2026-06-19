import sys
import importlib.util
from datetime import datetime
from pathlib import Path
from backtester import run_backtest


def load_module(filepath):
    spec = importlib.util.spec_from_file_location("strategy_module", filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_unique_verbose_csv_path(base_path=None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if base_path:
        path = Path(base_path)
        suffix = path.suffix if path.suffix else ".csv"
        stem = path.stem if path.suffix else path.name
        parent = path.parent if str(path.parent) != "." else Path.cwd()
    else:
        parent = Path.cwd()
        stem = "verbose_output"
        suffix = ".csv"

    candidate = parent / f"{stem}_{timestamp}{suffix}"
    counter = 1
    while candidate.exists():
        candidate = parent / f"{stem}_{timestamp}_{counter}{suffix}"
        counter += 1

    return str(candidate)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python runner.py <dataset.csv> <strategy.py> [--verbose] [--verbose-csv <output.csv>]")
        sys.exit(1)

    dataset_path  = sys.argv[1]
    strategy_path = sys.argv[2]
    verbose = "--verbose" in sys.argv
    verbose_csv_path = None

    if "--verbose-csv" in sys.argv:
        csv_flag_index = sys.argv.index("--verbose-csv")
        if csv_flag_index + 1 >= len(sys.argv):
            print("Error: --verbose-csv requires an output file path.")
            sys.exit(1)
        verbose_csv_path = make_unique_verbose_csv_path(sys.argv[csv_flag_index + 1])
    elif verbose:
        verbose_csv_path = make_unique_verbose_csv_path()

    print("Dataset :", dataset_path)
    print("Strategy:", strategy_path)
    if verbose_csv_path:
        print("Verbose CSV:", verbose_csv_path)

    module = load_module(strategy_path)

    results = run_backtest(
        module,
        dataset_path,
        verbose=verbose,
        verbose_csv_path=verbose_csv_path,
    )

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Composite Return : {results['total_return']:.4f}%")
    print(f"  Avg Sharpe Ratio : {results['sharpe_ratio']:.4f}")
    print(f"  Total Trades     : {results['total_trades']}")
    print(f"  Net P&L          : ${results['final_value']:.2f}")
    print("-" * 60)
    print(f"  {'Dataset':<25} {'Return%':>8}  {'Sharpe':>8}  {'Trades':>7}  {'Net P&L':>10}")
    print(f"  {'-'*25} {'-'*8}  {'-'*8}  {'-'*7}  {'-'*10}")
    for name, r in results["per_dataset"].items():
        print(f"  {name:<25} {r['total_return']:>8.4f}  {r['sharpe_ratio']:>8.4f}  {r['total_trades']:>7}  ${r['final_value']:>9.2f}")
    print("=" * 60)
