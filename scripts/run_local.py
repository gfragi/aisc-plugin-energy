"""Run the plugin locally, the way the AISC eval worker does, and print the results.

Usage:
    uv run python scripts/run_local.py MODEL.onnx DATASET.csv [--target COLUMN] [--no-int8]
        [--country LUX] [--intensity G_PER_KWH] [--seconds 5] [--out output/]

Artifacts (energy_summary.csv, energy_report.json) and measures.json are written to --out.
"""

import argparse
import json
import logging
from pathlib import Path

from aisc_plugin_energy import InferenceEnergyPlugin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--target", help="Ground-truth column (enables the quality metric)")
    parser.add_argument("--no-int8", action="store_true", help="Skip the INT8 comparison")
    parser.add_argument("--country", help="ISO alpha-3 country for the carbon intensity, e.g. GRC")
    parser.add_argument("--intensity", type=float, help="Carbon intensity override in gCO2eq/kWh")
    parser.add_argument("--seconds", type=float, default=5.0, help="Minimum measurement time per variant")
    parser.add_argument(
        "--contention-threshold", type=float, default=10.0, help="Background CPU %% that flags contention"
    )
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    plugin = InferenceEnergyPlugin()
    plugin._set_artifact_callback(lambda name, content: (args.out / name).write_bytes(content))
    plugin._set_progress_callback(
        lambda p: print(f"\r  progress {p.progress:6.1%}  {p.extra.get('desc', '')}", end="", flush=True)
    )
    plugin.set_input_content("model", args.model.read_bytes())
    plugin.set_input_content("test-dataset", args.dataset.read_bytes())

    config = {
        "target_feature": args.target,
        "compare_int8": not args.no_int8,
        "min_duration_seconds": args.seconds,
        "country_iso_code": args.country,
        "carbon_intensity_g_per_kwh": args.intensity,
        "contention_threshold_pct": args.contention_threshold,
    }
    output = plugin.evaluate(config)
    print()
    measures = plugin.export_metrics(output)
    (args.out / "measures.json").write_text(json.dumps([m.model_dump(mode="json") for m in measures], indent=2))

    per_variant = [m for m in measures if "variant" in m.dimensions]
    variants = list(dict.fromkeys(m.dimensions["variant"] for m in per_variant))
    first = measures[0].dimensions
    print(
        f"\nmeasurement_mode={first['measurement_mode']}  intensity_source={first['intensity_source']}  "
        f"contention={first['contention']}"
    )
    print(f"\n{'Metric':<30}{'Unit':<14}" + "".join(f"{v:>16}" for v in variants))
    print("-" * (44 + 16 * len(variants)))
    for name in plugin.get_metrics():
        row = {m.dimensions["variant"]: m for m in per_variant if m.name == name}
        if not row:
            continue
        unit = next(iter(row.values())).unit or next(iter(row.values())).description or ""
        cells = "".join(f"{row[v].score:>16.6g}" if v in row else f"{'':>16}" for v in variants)
        print(f"{name:<30}{unit:<14}{cells}")

    for m in measures:
        if "variant" not in m.dimensions:
            print(f"\n{m.name}: {m.score:.0%} ({m.description})")
    errors = list(dict.fromkeys(m.error for m in measures if m.error))
    if errors:
        print(f"\n{sum(bool(m.error) for m in measures)} results are marked unreliable:")
        for error in errors:
            print(f"  - {error}")
    print(f"\nFiles written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
