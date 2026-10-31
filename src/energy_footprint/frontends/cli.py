"""Standalone runner: measure any Python workload on this machine and write the three report files.

    energy-footprint measure examples/sklearn_batch_sizes.py:variants --seconds 30 --out reports/

TARGET is `path/to/file.py:function` or `package.module:function`. The function takes no arguments
and returns the variants to compare, e.g. a list of `CallableVariant`s. TARGET is imported and run as
ordinary Python code, like `python file.py`, so only point it at code you trust.

Carbon intensity: --intensity, else live Electricity Maps data when ELECTRICITY_MAPS_API_TOKEN and
ELECTRICITY_MAPS_ZONE are set, else the yearly average for --country.
"""

import argparse
import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core import EvaluationOutput, TrackerSettings, Variant, interpret, report_json, resolve_intensity, summary_csv
from ..core.report import plural
from ..core.result import CONTENTION_THRESHOLD_PCT
from ..core.run import measure_variants

TOKEN_ENV = "ELECTRICITY_MAPS_API_TOKEN"
ZONE_ENV = "ELECTRICITY_MAPS_ZONE"


@dataclass(frozen=True, slots=True)
class CliConfig:
    """The settings this run used, as the interpretation's "Settings used" section reads them."""

    warmup_runs: int
    repetitions: int
    min_duration_seconds: float
    contention_threshold_pct: float
    tracking_mode: str = "process"


def load_target(target: str) -> Any:
    """The function named by `file.py:function` or `package.module:function`."""
    location, sep, name = target.rpartition(":")
    if not sep or not location or not name:
        raise ValueError(f"TARGET must look like 'file.py:function' or 'package.module:function', got '{target}'")
    if location.endswith(".py"):
        path = Path(location).resolve()
        if not path.is_file():
            raise ValueError(f"No such file: {location}")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        # The file's folder is importable, as when running `python file.py`
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    if not hasattr(module, name):
        raise ValueError(f"'{location}' has no '{name}'")
    return getattr(module, name)


def load_variants(target: str) -> list[Variant]:
    variants = list(load_target(target)())
    if not variants:
        raise ValueError(f"'{target}' returned no variants")
    for v in variants:
        if not isinstance(v, Variant):
            raise TypeError(f"'{target}' returned {type(v).__name__}, which is not a Variant (needs name and build())")
    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise ValueError(f"Variant names must be unique, got {names}")
    return variants


def _print_table(output: EvaluationOutput) -> None:
    unit = output.variants[0].measurement.unit
    rows = [
        (f"Energy per {unit} (µJ)", lambda m: m.energy_uj_per_inference),
        (f"Emissions per {unit} (ng CO2eq)", lambda m: m.emissions_ng_per_inference),
        ("Mean latency per batch (ms)", lambda m: m.mean_latency_ms),
        (f"Throughput ({plural(unit)}/s)", lambda m: m.throughput),
        ("Background CPU load (%)", lambda m: m.background_cpu_pct),
    ]
    names = [v.measurement.variant for v in output.variants]
    width = max(14, *(len(n) + 2 for n in names))
    print(f"\n{'':<32}" + "".join(f"{n:>{width}}" for n in names))
    for label, value in rows:
        print(f"{label:<32}" + "".join(f"{value(v.measurement):>{width}.4g}" for v in output.variants))
    unreliable = [v.measurement for v in output.variants if v.measurement.contention]
    for m in unreliable:
        print(
            f"\n! {m.variant}: other work used {m.background_cpu_pct:.0f}% of the machine's CPU while measuring "
            f"(threshold {m.contention_threshold_pct:.0f}%), so its results are not reliable. Re-run with "
            "nothing else running."
        )


def measure_command(args: argparse.Namespace) -> int:
    try:
        variants = load_variants(args.target)
    except Exception as e:  # noqa: BLE001 - any failure in the user's code is reported, not raised
        print(f"error: {e}", file=sys.stderr)
        return 2

    intensity = resolve_intensity(
        user_value=args.intensity, api_token=os.environ.get(TOKEN_ENV), zone=os.environ.get(ZONE_ENV)
    )
    settings = TrackerSettings(
        country_iso_code=args.country.upper(),
        pue=args.pue,
        carbon_intensity_g_per_kwh=intensity.forced_g_per_kwh,
        cpu_power_watts=args.cpu_power,
    )
    config = CliConfig(args.warmup, args.repetitions, args.seconds, args.contention_threshold)

    def on_pass(index: int, name: str, passes: int, elapsed: float) -> None:
        print(f"\r  measuring {name} ({index + 1}/{len(variants)}): {passes:,} passes, {elapsed:.1f} s", end="")
        print(" " * 8, end="", flush=True)

    results = measure_variants(
        variants,
        settings,
        warmup_runs=config.warmup_runs,
        repetitions=config.repetitions,
        min_duration_s=config.min_duration_seconds,
        contention_threshold_pct=config.contention_threshold_pct,
        on_pass=None if args.quiet else on_pass,
    )
    output = EvaluationOutput(intensity, results, config, settings)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results_interpretation.md").write_text(interpret(output, charts=False))
    (args.out / "energy_summary.csv").write_bytes(summary_csv(output))
    (args.out / "energy_report.json").write_bytes(report_json(output))

    if not args.quiet:
        print()
    _print_table(output)
    print(f"\nCarbon intensity: {output.intensity.source.value}. Reports written to {args.out.resolve()}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="energy-footprint", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("measure", help="Measure the variants a Python function returns")
    m.add_argument("target", help="file.py:function or package.module:function returning the variants")
    m.add_argument("--seconds", type=float, default=5.0, help="Minimum measurement time per variant (default 5)")
    m.add_argument("--repetitions", type=int, default=10, help="Minimum measured passes per variant (default 10)")
    m.add_argument("--warmup", type=int, default=3, help="Passes before measuring starts (default 3)")
    m.add_argument(
        "--contention-threshold",
        type=float,
        default=CONTENTION_THRESHOLD_PCT,
        help="Background CPU %% above which results are unreliable (default 10; 20-30 on a busy desktop)",
    )
    m.add_argument("--country", default="LUX", help="ISO 3-letter country for the carbon intensity (default LUX)")
    m.add_argument("--intensity", type=float, help="Your grid's carbon intensity in gCO2eq/kWh")
    m.add_argument("--pue", type=float, default=1.0, help="Data-centre PUE (default 1.0)")
    m.add_argument("--cpu-power", type=float, help="CPU power in watts, for estimates without hardware meters")
    m.add_argument("--out", type=Path, default=Path("reports"), help="Folder for the reports (default reports/)")
    m.add_argument("--quiet", action="store_true", help="No progress line")
    m.set_defaults(func=measure_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
