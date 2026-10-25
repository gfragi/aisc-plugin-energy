"""Report which power meters the energy-footprint plugin can use on this machine or container.

Standard library only, so it runs with any Python 3, e.g. inside the AISC eval worker:
    docker compose ... exec aisc-eval-worker python /app/plugins/aisc-plugin-energy/scripts/check_power_meters.py
"""

import glob
import os
import platform
import shutil
import time

RAPL_ENERGY_FILES = "/sys/class/powercap/intel-rapl*/energy_uj"


def read_uj(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


def powercap_masked() -> bool:
    """Whether Docker's default masking of /sys/devices/virtual/powercap is in effect."""
    try:
        with open("/proc/self/mountinfo") as f:
            return any(" /sys/devices/virtual/powercap " in line for line in f)
    except OSError:
        return False


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    model = cpu_model()
    print(f"System:       {platform.system()} {platform.machine()}, CPU: {model}")
    if "VirtualApple" in model or ("Apple" in model and platform.machine() == "x86_64"):
        print("  ! x86 emulation on Apple Silicon: inference is slower and energy is not representative")

    # CPU energy (RAPL)
    files = sorted(glob.glob(RAPL_ENERGY_FILES))
    readable = [(path, value) for path in files if (value := read_uj(path)) is not None]
    cpu_mode = "estimated-tdp"
    if readable:
        time.sleep(1.0)
        print("CPU (RAPL):   readable")
        for path, before in readable:
            after = read_uj(path)
            watts = (after - before) / 1e6 if after is not None and after >= before else float("nan")
            print(f"  {path}: ~{watts:.1f} W right now")
        cpu_mode = "measured-rapl"
    elif files:
        print("CPU (RAPL):   counters present but not readable (needs root)")
    elif powercap_masked():
        print("CPU (RAPL):   hidden by Docker; add deploy/docker-compose.energy.yml (Linux hosts only)")
    elif os.path.isdir("/sys/class/powercap"):
        print("CPU (RAPL):   no RAPL counters on this machine")
    else:
        print("CPU (RAPL):   not available (no /sys/class/powercap; e.g. Docker Desktop VM, macOS, Windows)")

    # GPU energy (NVML)
    if os.path.exists("/dev/nvidia0") or shutil.which("nvidia-smi"):
        print("GPU (NVML):   NVIDIA GPU visible, GPU energy will be measured")
    else:
        print("GPU (NVML):   no NVIDIA GPU visible")

    print(f"\nExpected measurement_mode: {cpu_mode}")


if __name__ == "__main__":
    main()
