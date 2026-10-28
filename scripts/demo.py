"""Demo of the plugin in three stages, without AISC.

1. Clean comparison: FP32 vs INT8 energy, speed and quality, with the plugin's verdict.
2. The same run while other work loads the CPU: the numbers change, and the plugin flags them.
3. Carbon intensity: the same energy turns into different emissions depending on the grid.

Usage:
    uv run python scripts/demo.py [--seconds 5] [--out output/demo] [--skip-contention] [--live]

With --live, stage 3 also uses live Electricity Maps data. Set these first:
    export ELECTRICITY_MAPS_API_TOKEN=...   # from https://portal.electricitymaps.com
    export ELECTRICITY_MAPS_ZONE=GR
"""

import argparse
import logging
import multiprocessing
import os
import time
import warnings
from pathlib import Path

from aisc_plugin_interface import Measure
from make_sample_data import make_classification_sample

from energy_footprint import InferenceEnergyPlugin

# Native runs see the whole desktop, whose idle load is often 10-25%; AISC uses the default 10%
DEMO_THRESHOLD_PCT = 30.0
PER_BILLION = 1_000_000_000
TOKEN_ENV = "ELECTRICITY_MAPS_API_TOKEN"
ZONE_ENV = "ELECTRICITY_MAPS_ZONE"
SECRET_ENV = "AISC_SECRET_ELECTRICITY_MAPS_API_TOKEN"


def run_plugin(
    model: bytes,
    dataset: bytes,
    config: dict,
    out: Path | None = None,
    project_settings: dict | None = None,
) -> tuple[list[Measure], str]:
    """Run the plugin like the eval worker does; return its measures and the interpretation report."""
    artifacts: dict[str, bytes] = {}
    plugin = InferenceEnergyPlugin()
    plugin._set_artifact_callback(lambda name, content: artifacts.update({name: content}))
    plugin._set_progress_callback(
        lambda p: print(f"\r  {p.extra.get('desc', '')}: {p.progress:6.1%}", end="", flush=True)
    )
    plugin._set_project_settings(project_settings or {})
    plugin.set_input_content("model", model)
    plugin.set_input_content("test-dataset", dataset)
    measures = plugin.export_metrics(plugin.evaluate(config))
    print("\r" + " " * 40 + "\r", end="")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, content in artifacts.items():
            (out / name).write_bytes(content)
    return measures, artifacts["results_interpretation.md"].decode()


def _burn_cpu(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def score(measures: list[Measure], name: str, variant: str | None = None) -> float | None:
    for m in measures:
        if m.name == name and (variant is None or m.dimensions.get("variant") == variant):
            return m.score
    return None


def verdict(report: str) -> str:
    line = next((line for line in report.splitlines() if "erdict" in line and line.startswith("**")), "")
    return line.split("**")[1] if line else "no verdict (INT8 not compared)"


def heading(title: str, notice: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}\n{notice}\n")


def print_table(measures: list[Measure]) -> None:
    rows = [
        ("Energy per Inference", "µJ"),
        ("Mean Latency", "ms"),
        ("Throughput", "rows/s"),
        ("Model Quality", ""),
        ("Background CPU Load", "%"),
    ]
    print(f"  {'':<24}{'fp32':>14}{'int8':>14}")
    for name, unit in rows:
        cells = "".join(
            f"{value:>14,.4g}" if (value := score(measures, name, v)) is not None else f"{'—':>14}"
            for v in ("fp32", "int8")
        )
        print(f"  {name + (f' ({unit})' if unit else ''):<24}{cells}")
    savings = score(measures, "Energy Savings vs FP32")
    reliable = score(measures, "Reliable Measurements")
    if savings is not None:
        print(f"\n  INT8 energy savings:   {savings:+.1f}%")
    if reliable is not None:
        print(f"  Reliable measurements: {reliable:.0%}")
    errors = list(dict.fromkeys(m.error for m in measures if m.error))
    for error in errors:
        print(f"  ! {error}")


def stage_clean(model: bytes, dataset: bytes, base: dict, out: Path) -> tuple[list[Measure], str]:
    heading(
        "1. Clean comparison: FP32 vs INT8",
        "Notice: energy per inference, speed and quality side by side, and the verdict the plugin draws.",
    )
    measures, report = run_plugin(model, dataset, base, out / "1-clean")
    print_table(measures)
    print(f"\n  {verdict(report)}")
    return measures, report


def stage_contention(model: bytes, dataset: bytes, base: dict, out: Path, clean: tuple[list[Measure], str]) -> None:
    cores = os.cpu_count() or 2
    burners = max(1, cores - 1)
    heading(
        "2. The same run while other work uses the CPU",
        f"Simulates another evaluation running in parallel: {burners} busy processes on {cores} cores.\n"
        "Notice: the numbers change, and the plugin marks them unreliable instead of reporting them silently.",
    )
    processes = [multiprocessing.Process(target=_burn_cpu, args=(3600,), daemon=True) for _ in range(burners)]
    for p in processes:
        p.start()
    try:
        measures, report = run_plugin(model, dataset, base, out / "2-contention")
    finally:
        for p in processes:
            p.terminate()
            p.join()
    print_table(measures)

    clean_measures, clean_report = clean
    print(f"\n  {'':<22}{'clean':>16}{'under load':>16}")
    for label, name in (("INT8 energy savings", "Energy Savings vs FP32"), ("Reliable", "Reliable Measurements")):
        before, after = score(clean_measures, name), score(measures, name)
        fmt = (lambda v: f"{v:+.1f}%") if name.startswith("Energy") else (lambda v: f"{v:.0%}")
        print(f"  {label:<22}{fmt(before):>16}{fmt(after):>16}")
    print(f"\n  Clean:      {verdict(clean_report)}")
    print(f"  Under load: {verdict(report)}")


def stage_intensity(model: bytes, dataset: bytes, base: dict, live: bool) -> None:
    heading(
        "3. Carbon intensity: same energy, different grids",
        "FP32 only. Notice: emissions follow the grid's carbon intensity, not the model.\n"
        "(Each row is a new measurement, so energy also varies a little between rows.)",
    )
    config = {**base, "compare_int8": False, "min_duration_seconds": min(base["min_duration_seconds"], 2.0)}
    runs: list[tuple[str, dict, dict]] = [
        ("Luxembourg, country average", {**config, "country_iso_code": "LUX"}, {}),
        ("Greece, country average", {**config, "country_iso_code": "GRC"}, {}),
    ]
    if live:
        token, zone = os.environ.get(TOKEN_ENV), os.environ.get(ZONE_ENV)
        if token and zone:
            runs.append((f"Electricity Maps live, zone {zone}", config, {"electricity_maps_zone": zone}))
        else:
            print(f"  --live needs {TOKEN_ENV} and {ZONE_ENV}; skipping the live value.\n")

    print(f"  {'Grid':<36}{'Source':<24}{'gCO2eq/kWh':>11}{'g CO2 per 1B':>14}")
    for label, run_config, settings in runs:
        if settings:
            # Where BaseEvaluationPlugin.get_secret reads the project secret; only for the live row
            os.environ[SECRET_ENV] = os.environ[TOKEN_ENV]
        try:
            measures, _ = run_plugin(model, dataset, run_config, project_settings=settings)
        finally:
            os.environ.pop(SECRET_ENV, None)
        source = next(m.dimensions["intensity_source"] for m in measures if "intensity_source" in m.dimensions)
        intensity = score(measures, "Carbon Intensity", "fp32")
        emissions_g = score(measures, "Emissions per Inference", "fp32") * PER_BILLION / 1e9
        print(f"  {label:<36}{source:<24}{intensity:>11.0f}{emissions_g:>14.3g}")
        if settings and source != "electricity-maps-live":
            print("  ! The live lookup failed (warning above), so the plugin fell back to the LUX country average.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0, help="Minimum measurement time per variant")
    parser.add_argument("--out", type=Path, default=Path("output/demo"))
    parser.add_argument("--skip-contention", action="store_true", help="Skip stage 2")
    parser.add_argument("--live", action="store_true", help=f"Stage 3 also uses {TOKEN_ENV} and {ZONE_ENV}")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR, format="  %(levelname)s %(name)s: %(message)s")
    # Show why a live lookup failed
    logging.getLogger("energy_footprint.carbon_intensity").setLevel(logging.WARNING)

    print("Building a sample classification model (MLP, 12 features) and a 2,000-row test set...")
    with warnings.catch_warnings():
        # The sample MLP stops before full convergence on purpose (fast to build, accurate enough)
        warnings.simplefilter("ignore")
        model, df = make_classification_sample()
    dataset = df.to_csv(index=False).encode()
    base = {
        "target_feature": "target",
        "min_duration_seconds": args.seconds,
        "contention_threshold_pct": DEMO_THRESHOLD_PCT,
    }
    print(f"Contention threshold: {DEMO_THRESHOLD_PCT:.0f}% (a desktop's own idle load counts here; AISC uses 10%).")

    clean = stage_clean(model, dataset, base, args.out)
    if not args.skip_contention:
        stage_contention(model, dataset, base, args.out, clean)
    stage_intensity(model, dataset, base, args.live)

    print(f"\nReports written to {args.out.resolve()}/")
    print(f"Open {args.out / '1-clean' / 'results_interpretation.md'} for the full explanation of stage 1.")


if __name__ == "__main__":
    main()
