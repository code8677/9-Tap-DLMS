"""Automated open-source FPGA synthesis and timing analysis (Phases 6 & 7).

Uses OSS CAD Suite tools (Yosys + nextpnr-ecp5) to collect REAL, reproducible:
- Xilinx 7-series (Artix-7) synthesized resource estimates via `yosys synth_xilinx -family xc7`
  (LUT, FF, DSP48E1, CARRY4, BRAM — clearly labeled as Yosys Xilinx synthesis, not Vivado)
- Lattice ECP5 (LFE5U-85F-CABGA756) full synthesis + place-and-route + static timing analysis
  via `yosys synth_ecp5` + `nextpnr-ecp5`, giving real routed LUT4, FF, MULT18X18D,
  critical path delay (ns), Fmax (MHz), and sustained throughput (MSPS).

Configurations compared:
1. LMS_D0_Q3.13_extW24   : Non-pipelined LMS (D=0, L_out=0, 16b Q3.13 + W24 acc)
2. DLMS_D1_Q3.13_extW24  : Basic delayed LMS (D=1, L_out=0, 16b Q3.13 + W24 acc)
3. DLMS_D6_Q3.13_direct  : Pipelined DLMS (D=6, L_out=3, 16b Q3.13 direct w_acc=16)
4. DLMS_D6_Q3.13_extW24  : Pipelined DLMS (D=6, L_out=3, 16b Q3.13 + W24 acc)  [Primary]
5. DLMS_D8_Q3.13_extW24  : Pipelined DLMS (D=8, L_out=3, 16b Q3.13 + W24 acc)
6. DLMS_D6_Q3.21_24b     : Pipelined DLMS (D=6, L_out=3, 24b Q3.21 full datapath)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RTL_FILES = [
    "rtl/input_delay_line.v",
    "rtl/fixed_point_multiplier.v",
    "rtl/mac_unit.v",
    "rtl/error_calculator.v",
    "rtl/coefficient_update.v",
    "rtl/dlms_controller.v",
    "rtl/dlms_equalizer_9tap.v",
    "rtl/dlms_equalizer_top.v",
]


@dataclass(frozen=True)
class SynthConfig:
    tag: str
    data_w: int
    frac_w: int
    mu_w: int
    mu_frac: int
    extra_w_frac: int
    g_w: int
    g_frac: int
    pipelined: int
    extra_delay: int
    latency_y: int
    adapt_delay: int
    run_pnr: bool = True


def _get_eda_env() -> tuple[str, str, dict[str, str]]:
    env = os.environ.copy()
    oss_root = Path(r"C:\oss-cad-suite")
    oss_bin = oss_root / "bin"
    oss_lib = oss_root / "lib"
    if oss_bin.exists():
        env["PATH"] = f"{oss_bin};{oss_lib};{env.get('PATH', '')}"
        env["YOSYSHQ_ROOT"] = str(oss_root)
    yosys = shutil.which("yosys", path=env["PATH"])
    nextpnr = shutil.which("nextpnr-ecp5", path=env["PATH"])
    if not yosys or not nextpnr:
        raise FileNotFoundError("yosys or nextpnr-ecp5 not found")
    return yosys, nextpnr, env


def _parse_yosys_cells(text: str, prefer_submodules: bool = True) -> dict[str, int]:
    """Extract cell counts from Yosys 0.72 `stat` output (`<count>  <CELL>`)."""
    if prefer_submodules and "Count including submodules." in text:
        sec = text.split("Count including submodules.")[-1]
    elif "=== dlms_equalizer_top ===" in text:
        sec = text.split("=== dlms_equalizer_top ===")[-1]
    else:
        sec = text

    cells: dict[str, int] = {}
    for line in sec.splitlines():
        m = re.match(r"^\s*(\d+)\s+([A-Z][A-Z0-9_]*)\s*$", line)
        if m:
            cells[m.group(2)] = int(m.group(1))
        elif cells and ("submodules" in line or "Warnings:" in line or "End of script" in line):
            break
    return cells


def _parse_xilinx_stat(text: str) -> dict[str, int]:
    """Extract real cell counts from Yosys `stat` section for synth_xilinx."""
    cells = _parse_yosys_cells(text, prefer_submodules=True)
    luts = sum(v for k, v in cells.items() if k.startswith("LUT"))
    ffs = sum(v for k, v in cells.items() if k.startswith("FD"))
    dsps = cells.get("DSP48E1", 0) + cells.get("DSP48E2", 0)
    carries = cells.get("CARRY4", 0)
    brams = sum(v for k, v in cells.items() if k.startswith("RAMB"))
    muxes = sum(v for k, v in cells.items() if k.startswith("MUXF"))
    return {
        "lut": luts,
        "ff": ffs,
        "dsp48e1": dsps,
        "carry4": carries,
        "bram": brams,
        "muxf": muxes,
        "raw_cells": cells,
    }


def _parse_ecp5_stat(text: str) -> dict[str, int]:
    """Extract cell counts from Yosys `stat` section for synth_ecp5."""
    sec = text.split("=== dlms_equalizer_top ===")[-1] if "=== dlms_equalizer_top ===" in text else text
    cells: dict[str, int] = {}
    for line in sec.splitlines():
        m = re.match(r"^\s*(\d+)\s+([A-Z][A-Z0-9_]*)\s*$", line)
        if m:
            cells[m.group(2)] = int(m.group(1))
        elif cells and ("Warnings:" in line or "End of script" in line):
            break
    return {
        "lut4": cells.get("LUT4", 0),
        "ff": cells.get("TRELLIS_FF", 0),
        "mult18x18d": cells.get("MULT18X18D", 0),
        "ccu2c": cells.get("CCU2C", 0),
        "dp16kd": cells.get("DP16KD", 0),
    }


def _parse_nextpnr_timing(text: str) -> dict[str, float | None]:
    """Parse routed Fmax and worst slack/critical path from nextpnr-ecp5 report."""
    # Example: "Info: Max frequency for clock '...': 67.13 MHz (PASS at 50.00 MHz)"
    # Also captures FAIL lines: "... 16.74 MHz (FAIL at 50.00 MHz)"
    fmax_matches = re.findall(
        r"Max frequency for clock '[^']+':\s+([0-9]+(?:\.[0-9]+)?)\s+MHz", text
    )
    fmax_mhz = min(float(x) for x in fmax_matches) if fmax_matches else None
    crit_ns = (1000.0 / fmax_mhz) if (fmax_mhz and fmax_mhz > 0) else None
    timing_met = bool("PASS at" in text and "FAIL at" not in text)
    return {"fmax_mhz": fmax_mhz, "crit_path_ns": crit_ns, "timing_met_50mhz": timing_met}


def _run_one(cfg: SynthConfig, root: Path, yosys: str, nextpnr: str, env: dict[str, str]) -> dict[str, Any]:
    syn_dir = root / "results" / "synthesis"
    tim_dir = root / "results" / "timing"
    syn_dir.mkdir(parents=True, exist_ok=True)
    tim_dir.mkdir(parents=True, exist_ok=True)

    param_cmds = " ".join(
        [
            f"chparam -set DATA_W {cfg.data_w} dlms_equalizer_top;",
            f"chparam -set FRAC_W {cfg.frac_w} dlms_equalizer_top;",
            f"chparam -set MU_W {cfg.mu_w} dlms_equalizer_top;",
            f"chparam -set MU_FRAC {cfg.mu_frac} dlms_equalizer_top;",
            f"chparam -set EXTRA_W_FRAC {cfg.extra_w_frac} dlms_equalizer_top;",
            f"chparam -set G_W {cfg.g_w} dlms_equalizer_top;",
            f"chparam -set G_FRAC {cfg.g_frac} dlms_equalizer_top;",
            f"chparam -set PIPELINED {cfg.pipelined} dlms_equalizer_top;",
            f"chparam -set EXTRA_DELAY {cfg.extra_delay} dlms_equalizer_top;",
        ]
    )
    read_cmd = "read_verilog " + " ".join(RTL_FILES) + ";"

    # 1. Yosys Xilinx 7-series synthesis (real resource mapping).
    xil_script = (
        f"{read_cmd} {param_cmds} "
        "hierarchy -check -top dlms_equalizer_top; "
        "synth_xilinx -family xc7 -top dlms_equalizer_top -nodsp 0; "
        "stat"
    ).replace(" -nodsp 0", "")
    # Note: synth_xilinx enables DSP48E1 inference by default.
    xil_proc = subprocess.run(
        [yosys, "-p", xil_script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    xil_log = xil_proc.stdout + "\n" + xil_proc.stderr
    (syn_dir / f"{cfg.tag}_xilinx_yosys.log").write_text(xil_log, encoding="utf-8")
    xil_stats = _parse_xilinx_stat(xil_proc.stdout)

    # 2. Yosys ECP5 synthesis + JSON netlist.
    json_path = syn_dir / f"{cfg.tag}_ecp5.json"
    ecp5_script = (
        f"{read_cmd} {param_cmds} "
        "hierarchy -check -top dlms_equalizer_top; "
        f"synth_ecp5 -top dlms_equalizer_top -json {json_path.relative_to(root).as_posix()}; "
        "stat"
    )
    ecp5_proc = subprocess.run(
        [yosys, "-p", ecp5_script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    ecp5_log = ecp5_proc.stdout + "\n" + ecp5_proc.stderr
    (syn_dir / f"{cfg.tag}_ecp5_yosys.log").write_text(ecp5_log, encoding="utf-8")
    ecp5_stats = _parse_ecp5_stat(ecp5_proc.stdout)

    # 3. nextpnr-ecp5 Place-and-Route + Static Timing Analysis (LFE5U-85F-CABGA756).
    pnr_timing: dict[str, float | None] = {"fmax_mhz": None, "crit_path_ns": None}
    pnr_ok = False
    if cfg.run_pnr:
        pnr_proc = subprocess.run(
            [
                nextpnr,
                "--85k",
                "--package",
                "CABGA756",
                "--speed",
                "6",
                "--json",
                str(json_path),
                "--lpf-allow-unconstrained",
                "--ignore-loops",
                "--freq",
                "50",
                "--seed",
                "1",
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        pnr_log = pnr_proc.stdout + "\n" + pnr_proc.stderr
        (tim_dir / f"{cfg.tag}_nextpnr_ecp5.log").write_text(pnr_log, encoding="utf-8")
        if pnr_proc.returncode == 0:
            pnr_ok = True
            pnr_timing = _parse_nextpnr_timing(pnr_log)

    fmax = pnr_timing["fmax_mhz"]
    return {
        "tag": cfg.tag,
        "data_w": cfg.data_w,
        "extra_w_frac": cfg.extra_w_frac,
        "pipelined": bool(cfg.pipelined),
        "output_latency_cycles": cfg.latency_y,
        "adaptation_delay_D": cfg.adapt_delay,
        "xilinx_xc7_yosys": {k: v for k, v in xil_stats.items() if k != "raw_cells"},
        "ecp5_yosys": ecp5_stats,
        "ecp5_pnr_ok": pnr_ok,
        "fmax_mhz_ecp5": fmax,
        "critical_path_ns_ecp5": pnr_timing["crit_path_ns"],
        "throughput_msps_ecp5": fmax,  # 1 sample/clock sustained throughput
    }


def _generate_plot(rows: list[dict[str, Any]], tim_dir: Path) -> Path:
    plt.rcParams.update(
        {"figure.dpi": 150, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3, "font.size": 8.5}
    )
    labels = [
        r["tag"]
        .replace("_extW24", "\nW24")
        .replace("_direct", "\nW16")
        .replace("_Q3.13", "")
        .replace("_Q3.21_", "\n")
        .replace("DLMS_", "")
        .replace("LMS_", "LMS\n")
        .replace("D0\nW24", "D0\nW24")
        .strip("_")
        for r in rows
    ]
    x = np.arange(len(rows))
    w = 0.38

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 11a: Xilinx 7-series (Yosys) LUTs & FFs.
    luts = [r["xilinx_xc7_yosys"]["lut"] for r in rows]
    ffs = [r["xilinx_xc7_yosys"]["ff"] for r in rows]
    axes[0].bar(x - w / 2, luts, width=w, color="#1f77b4", label="LUTs (xc7)")
    axes[0].bar(x + w / 2, ffs, width=w, color="#2ca02c", label="Flip-Flops (xc7)")
    axes[0].set_title("11a. Yosys Xilinx 7-Series LUT & FF")
    axes[0].set_ylabel("Primitive Count")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].legend(loc="upper left")

    # 11b: DSP48E1 slices.
    dsps = [r["xilinx_xc7_yosys"]["dsp48e1"] for r in rows]
    bars = axes[1].bar(x, dsps, width=0.55, color="#ff7f0e")
    for b, val in zip(bars, dsps):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.5, str(val), ha="center", va="bottom", fontsize=8)
    axes[1].set_title("11b. DSP48E1 Utilization (Yosys xc7)")
    axes[1].set_ylabel("DSP48E1 Count")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.5)
    axes[1].set_ylim(0, max(dsps + [10]) * 1.18)

    # 11c: Routed Fmax & Throughput (nextpnr-ecp5 LFE5U-85F-6).
    fmax_vals = [r["fmax_mhz_ecp5"] if r["fmax_mhz_ecp5"] is not None else 0.0 for r in rows]
    bar_cols = ["#d62728" if not r["pipelined"] else "#1f77b4" for r in rows]
    bars2 = axes[2].bar(x, fmax_vals, width=0.55, color=bar_cols)
    for b, val in zip(bars2, fmax_vals):
        if val > 0:
            axes[2].text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_title("11c. Routed Fmax / Throughput (nextpnr-ecp5)")
    axes[2].set_ylabel("Fmax (MHz) = Sustained MSPS")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.5)
    axes[2].set_ylim(0, max(fmax_vals + [10.0]) * 1.22)
    axes[2].axhline(50.0, color="gray", ls="--", lw=1.0, label="50 MHz target")
    axes[2].legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    out_png = tim_dir / "11_fpga_resource_and_timing.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def _default_configs() -> list[SynthConfig]:
    return [
        SynthConfig("LMS_D0_Q3.13_extW24",  16, 13, 16, 15, 8, 24, 21, 0, 0, 0, 0),
        SynthConfig("DLMS_D1_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 0, 1, 0, 1),
        SynthConfig("DLMS_D6_Q3.13_direct", 16, 13, 16, 15, 0, 16, 13, 1, 0, 3, 6),
        SynthConfig("DLMS_D6_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 1, 0, 3, 6),
        SynthConfig("DLMS_D8_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 1, 2, 3, 8),
        SynthConfig("DLMS_D6_Q3.21_24b",    24, 21, 24, 23, 0, 24, 21, 1, 0, 3, 6),
    ]


def reparse_existing_logs(output_root: Path | str | None = None) -> dict[str, Any]:
    """Re-parse saved Yosys and nextpnr-ecp5 logs without re-running synthesis."""
    root = Path(output_root) if output_root is not None else Path(__file__).resolve().parent.parent
    syn_dir = root / "results" / "synthesis"
    tim_dir = root / "results" / "timing"
    results: list[dict[str, Any]] = []
    for cfg in _default_configs():
        xil_txt = (syn_dir / f"{cfg.tag}_xilinx_yosys.log").read_text(encoding="utf-8")
        ecp_txt = (syn_dir / f"{cfg.tag}_ecp5_yosys.log").read_text(encoding="utf-8")
        pnr_txt = (tim_dir / f"{cfg.tag}_nextpnr_ecp5.log").read_text(encoding="utf-8")
        xil_stats = _parse_xilinx_stat(xil_txt)
        ecp_stats = _parse_ecp5_stat(ecp_txt)
        pnr_timing = _parse_nextpnr_timing(pnr_txt)
        fmax = pnr_timing["fmax_mhz"]
        results.append(
            {
                "tag": cfg.tag,
                "data_w": cfg.data_w,
                "extra_w_frac": cfg.extra_w_frac,
                "pipelined": bool(cfg.pipelined),
                "output_latency_cycles": cfg.latency_y,
                "adaptation_delay_D": cfg.adapt_delay,
                "xilinx_xc7_yosys": {k: v for k, v in xil_stats.items() if k != "raw_cells"},
                "ecp5_yosys": ecp_stats,
                "ecp5_pnr_completed": "Program finished normally." in pnr_txt,
                "timing_met_50mhz": pnr_timing["timing_met_50mhz"],
                "fmax_mhz_ecp5": fmax,
                "critical_path_ns_ecp5": pnr_timing["crit_path_ns"],
                "throughput_msps_ecp5": fmax,
            }
        )
    plot_path = _generate_plot(results, tim_dir)
    summary = {
        "tools": {
            "xilinx_synthesis": "Yosys 0.72 synth_xilinx -family xc7 (Vivado not installed on host)",
            "ecp5_pnr_timing": "Yosys 0.72 synth_ecp5 + nextpnr-ecp5 (LFE5U-85F-CABGA756-6)",
            "power_note": "Power is not estimated or measured (Vivado Power Analyzer / hardware board unavailable).",
        },
        "configurations": results,
        "plot_path": str(plot_path),
    }
    with (syn_dir / "synthesis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_all_synthesis(output_root: Path | str | None = None) -> dict[str, Any]:
    root = Path(output_root) if output_root is not None else Path(__file__).resolve().parent.parent
    yosys, nextpnr, env = _get_eda_env()

    configs = [
        SynthConfig("LMS_D0_Q3.13_extW24",  16, 13, 16, 15, 8, 24, 21, 0, 0, 0, 0),
        SynthConfig("DLMS_D1_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 0, 1, 0, 1),
        SynthConfig("DLMS_D6_Q3.13_direct", 16, 13, 16, 15, 0, 16, 13, 1, 0, 3, 6),
        SynthConfig("DLMS_D6_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 1, 0, 3, 6),
        SynthConfig("DLMS_D8_Q3.13_extW24", 16, 13, 16, 15, 8, 24, 21, 1, 2, 3, 8),
        SynthConfig("DLMS_D6_Q3.21_24b",    24, 21, 24, 23, 0, 24, 21, 1, 0, 3, 6),
    ]

    results: list[dict[str, Any]] = []
    for cfg in configs:
        print(f"Synthesizing {cfg.tag} ...")
        row = _run_one(cfg, root, yosys, nextpnr, env)
        results.append(row)
        print(
            f"  xc7: LUT={row['xilinx_xc7_yosys']['lut']}, FF={row['xilinx_xc7_yosys']['ff']}, "
            f"DSP={row['xilinx_xc7_yosys']['dsp48e1']} | "
            f"ecp5 PnR: ok={row['ecp5_pnr_ok']}, Fmax={row['fmax_mhz_ecp5']} MHz"
        )

    plot_path = _generate_plot(results, root / "results" / "timing")
    summary = {
        "tools": {
            "xilinx_synthesis": "Yosys synth_xilinx -family xc7 (Vivado not installed on host)",
            "ecp5_pnr_timing": "Yosys synth_ecp5 + nextpnr-ecp5 (LFE5U-85F-CABGA756-6)",
            "power_note": "Power is not estimated or measured (Vivado Power Analyzer / hardware board unavailable).",
        },
        "configurations": results,
        "plot_path": str(plot_path),
    }
    with (root / "results" / "synthesis" / "synthesis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys

    out = reparse_existing_logs() if "--reparse" in sys.argv else run_all_synthesis()
    print(json.dumps(out, indent=2))
