"""Python-vs-RTL bit-exact co-simulation and verification suite (Phase 5).

Exports reproducible fixed-point stimulus and expected reference vectors into:
    simulation/input_vectors/
    simulation/expected_outputs/
Compiles and simulates Verilog RTL via Icarus Verilog (iverilog/vvp), captures
RTL outputs in simulation/rtl_outputs/, reads them back into Python, and verifies:
    - Equalizer output y(n) bit-for-bit across all samples
    - Error signal e(n) bit-for-bit across all samples
    - Final converged weights w_0..w_8 bit-for-bit
    - Exact output latency L_out and valid-signal alignment
    - Zero overflow flags
    - Bubble-gap streaming tolerance (in_valid gaps)

Tests all 6 architecture configurations:
    1. D=0  non-pipelined LMS       (Q3.13 + extW24)
    2. D=1  basic delayed LMS       (Q3.13 + extW24)
    3. D=6  pipelined DLMS          (Q3.13 + extW24)  [Primary + VCD dump]
    4. D=8  pipelined DLMS          (Q3.13 + extW24)  [Configurable larger D]
    5. D=6  pipelined DLMS direct   (Q3.13, w_acc=16)
    6. D=6  pipelined DLMS 24-bit   (Q3.21, 52-bit acc)
    + D=6 bubble-gap streaming test
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .awgn_channel import add_awgn
from .channel_model import DEFAULT_CHANNEL, apply_channel, channel_power
from .fixed_point_model import (
    CFG_Q3_13_DIRECT,
    CFG_Q3_13_EXT_ACC,
    CFG_Q3_21_24B,
    FixedPointConfig,
    fixed_to_float,
    float_to_fixed_array,
    float_to_fixed_scalar,
    fx_error_calc,
    fx_mac_9tap,
    fx_mul_full,
    round_right_shift,
    run_fixed_point_dlms,
    saturate_signed,
)
from .signal_generator import build_desired_signal, generate_symbols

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
class VerifCase:
    tag: str
    cfg: FixedPointConfig
    pipelined: int
    extra_delay: int
    delay_total: int
    num_samples: int = 2000
    mu: float = 0.02
    gap_every: int = 0
    dump_vcd: bool = False


def _find_eda_bin() -> tuple[str, str, dict[str, str]]:
    """Locate iverilog and vvp (PATH or C:\\oss-cad-suite\\bin)."""
    env = os.environ.copy()
    oss_bin = Path(r"C:\oss-cad-suite\bin")
    oss_lib = Path(r"C:\oss-cad-suite\lib")
    if oss_bin.exists():
        env["PATH"] = f"{oss_bin};{oss_lib};{env.get('PATH', '')}"
    iverilog = shutil.which("iverilog", path=env["PATH"])
    vvp = shutil.which("vvp", path=env["PATH"])
    if not iverilog or not vvp:
        raise FileNotFoundError("Could not locate iverilog/vvp on PATH or C:\\oss-cad-suite\\bin")
    return iverilog, vvp, env


def _write_vectors(
    case: VerifCase,
    res_x_q: np.ndarray,
    res_d_q: np.ndarray,
    res_y_q: np.ndarray,
    res_e_q: np.ndarray,
    res_w_final_q: np.ndarray,
    root: Path,
) -> dict[str, Path]:
    in_dir = root / "simulation" / "input_vectors"
    exp_dir = root / "simulation" / "expected_outputs"
    out_dir = root / "simulation" / "rtl_outputs"
    wav_dir = root / "simulation" / "waveforms"
    for d in (in_dir, exp_dir, out_dir, wav_dir):
        d.mkdir(parents=True, exist_ok=True)

    paths = {
        "stim": in_dir / f"{case.tag}_stim.txt",
        "exp_y": exp_dir / f"{case.tag}_exp_y.txt",
        "exp_e": exp_dir / f"{case.tag}_exp_e.txt",
        "exp_w": exp_dir / f"{case.tag}_exp_w.txt",
        "rtl_out": out_dir / f"{case.tag}_rtl_out.txt",
        "vvp": wav_dir / f"{case.tag}.vvp",
        "vcd": wav_dir / f"{case.tag}.vcd",
    }

    with paths["stim"].open("w", encoding="utf-8") as f:
        for x_val, d_val in zip(res_x_q, res_d_q):
            f.write(f"{int(x_val)} {int(d_val)}\n")
    with paths["exp_y"].open("w", encoding="utf-8") as f:
        for val in res_y_q:
            f.write(f"{int(val)}\n")
    with paths["exp_e"].open("w", encoding="utf-8") as f:
        for val in res_e_q:
            f.write(f"{int(val)}\n")
    with paths["exp_w"].open("w", encoding="utf-8") as f:
        for val in res_w_final_q:
            f.write(f"{int(val)}\n")

    return paths


def _parse_rtl_output(path: Path, num_samples: int, num_taps: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    y_rtl = np.zeros(num_samples, dtype=np.int64)
    e_rtl = np.zeros(num_samples, dtype=np.int64)
    w_rtl = np.zeros(num_taps, dtype=np.int64)
    meta: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "Y":
                y_rtl[int(parts[1])] = int(parts[2])
            elif parts[0] == "E":
                e_rtl[int(parts[1])] = int(parts[2])
            elif parts[0] == "W":
                w_rtl[int(parts[1])] = int(parts[2])
            elif parts[0] == "META":
                for kv in parts[1:]:
                    k, v = kv.split("=")
                    meta[k] = int(v)
    return y_rtl, e_rtl, w_rtl, meta


def _cycle_accurate_gapped_ref(
    x: np.ndarray,
    symbols: np.ndarray,
    mu: float,
    training_delay: int,
    cfg: FixedPointConfig,
    gap_every: int,
    delay_cycles: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Cycle-accurate model for a free-running pipelined DLMS with in_valid gaps."""
    d_raw = build_desired_signal(symbols, training_delay)
    x_q, _ = float_to_fixed_array(x * cfg.input_scale, cfg.data_width, cfg.frac_bits, cfg.rounding)
    d_q, _ = float_to_fixed_array(d_raw * cfg.desired_scale, cfg.data_width, cfg.frac_bits, cfg.rounding)
    mu_q, _ = float_to_fixed_scalar(mu, cfg.mu_width, cfg.mu_frac, cfg.rounding)
    n_samples = x_q.size

    w_acc = [0] * cfg.num_taps
    w_init_q, _ = float_to_fixed_scalar(
        cfg.desired_scale / cfg.input_scale, cfg.w_acc_width, cfg.w_acc_frac, cfg.rounding
    )
    w_acc[cfg.num_taps // 2] = w_init_q
    x_buf = [0] * cfg.num_taps
    pending: dict[int, tuple[int, list[int]]] = {}  # commit_cycle -> (e_q, x_vec)
    y_out: list[int] = []
    e_out: list[int] = []

    g_shift = (cfg.mu_frac + cfg.frac_bits) - cfg.eff_g_frac
    dw_shift = (cfg.eff_g_frac + cfg.frac_bits) - cfg.w_acc_frac

    def _vis_w() -> list[int]:
        if cfg.extra_weight_frac == 0:
            return list(w_acc)
        return [
            saturate_signed(round_right_shift(v, cfg.extra_weight_frac, cfg.rounding), cfg.data_width)[0]
            for v in w_acc
        ]

    sent = 0
    cyc = 0
    while sent < n_samples or pending:
        is_gap = (sent >= n_samples) or (gap_every > 0 and sent > 0 and (cyc % gap_every) == (gap_every - 1))
        if not is_gap:
            x_buf = [int(x_q[sent])] + x_buf[:-1]
            y_n, _, _ = fx_mac_9tap(_vis_w(), x_buf, cfg)
            e_n, _ = fx_error_calc(int(d_q[sent]), y_n, cfg)
            y_out.append(y_n)
            e_out.append(e_n)
            if sent >= training_delay:
                pending[cyc + delay_cycles] = (e_n, list(x_buf))
            sent += 1

        if cyc in pending:
            e_src, x_src = pending.pop(cyc)
            g_q, _ = saturate_signed(
                round_right_shift(fx_mul_full(mu_q, e_src), g_shift, cfg.rounding),
                cfg.eff_g_width,
            )
            for k in range(cfg.num_taps):
                dw_q, _ = saturate_signed(
                    round_right_shift(fx_mul_full(g_q, x_src[k]), dw_shift, cfg.rounding),
                    cfg.w_acc_width,
                )
                w_acc[k], _ = saturate_signed(w_acc[k] + dw_q, cfg.w_acc_width)
        cyc += 1

    return (
        x_q,
        d_q,
        np.array(y_out, dtype=np.int64),
        np.array(e_out, dtype=np.int64),
        np.array(_vis_w(), dtype=np.int64),
        mu_q,
    )


def run_verification_suite(output_root: Path | str | None = None) -> dict[str, Any]:
    """Execute full Python-vs-RTL bit-exact verification across all configurations."""
    root = Path(output_root) if output_root is not None else Path(__file__).resolve().parent.parent
    iverilog, vvp, env = _find_eda_bin()

    # Fixed reproducible stimulus (2000 BPSK symbols, h=[0.9,0.5,0.3,0.1], 20 dB AWGN).
    num_samples = 2000
    training_delay = 4
    _, syms = generate_symbols(num_samples, modulation="bpsk", seed=42)
    x_noisy, _, _ = add_awgn(
        apply_channel(syms, DEFAULT_CHANNEL),
        snr_db=20.0,
        seed=101,
        signal_power=channel_power(DEFAULT_CHANNEL),
    )

    cases = [
        VerifCase("d0_lms_q3_13_extW24", CFG_Q3_13_EXT_ACC, pipelined=0, extra_delay=0, delay_total=0),
        VerifCase("d1_dlms_q3_13_extW24", CFG_Q3_13_EXT_ACC, pipelined=0, extra_delay=1, delay_total=1),
        VerifCase("d6_pipe_q3_13_extW24", CFG_Q3_13_EXT_ACC, pipelined=1, extra_delay=0, delay_total=6, dump_vcd=True),
        VerifCase("d8_pipe_q3_13_extW24", CFG_Q3_13_EXT_ACC, pipelined=1, extra_delay=2, delay_total=8),
        VerifCase("d6_pipe_q3_13_direct", CFG_Q3_13_DIRECT, pipelined=1, extra_delay=0, delay_total=6),
        VerifCase("d6_pipe_q3_21_24bit", CFG_Q3_21_24B, pipelined=1, extra_delay=0, delay_total=6),
        VerifCase("d6_pipe_gap_stream", CFG_Q3_13_EXT_ACC, pipelined=1, extra_delay=0, delay_total=6, num_samples=500, gap_every=4),
    ]

    results: list[dict[str, Any]] = []
    all_pass = True

    for case in cases:
        x_slice = x_noisy[: case.num_samples]
        s_slice = syms[: case.num_samples]
        if case.gap_every > 0:
            x_q, d_q, exp_y_ref, exp_e_ref, exp_w_ref, mu_q = _cycle_accurate_gapped_ref(
                x_slice,
                s_slice,
                mu=case.mu,
                training_delay=training_delay,
                cfg=case.cfg,
                gap_every=case.gap_every,
                delay_cycles=case.delay_total,
            )
        else:
            fx = run_fixed_point_dlms(
                x_slice,
                s_slice,
                mu=case.mu,
                delay=case.delay_total,
                training_delay=training_delay,
                cfg=case.cfg,
            )
            x_q, d_q, exp_y_ref, exp_e_ref = fx.x_q, fx.d_q, fx.y_q, fx.e_q
            exp_w_ref = fx.w_flushed_q if fx.w_flushed_q is not None else fx.w_final_q
            mu_q = fx.mu_q

        paths = _write_vectors(case, x_q, d_q, exp_y_ref, exp_e_ref, exp_w_ref, root)

        # Compile TB with exact architecture parameters matching Python FixedPointConfig.
        compile_cmd = [
            iverilog,
            "-g2005",
            "-o",
            paths["vvp"].relative_to(root).as_posix(),
            f"-Ptb_dlms_equalizer.DATA_W={case.cfg.data_width}",
            f"-Ptb_dlms_equalizer.FRAC_W={case.cfg.frac_bits}",
            f"-Ptb_dlms_equalizer.MU_W={case.cfg.mu_width}",
            f"-Ptb_dlms_equalizer.MU_FRAC={case.cfg.mu_frac}",
            f"-Ptb_dlms_equalizer.EXTRA_W_FRAC={case.cfg.extra_weight_frac}",
            f"-Ptb_dlms_equalizer.G_W={case.cfg.eff_g_width}",
            f"-Ptb_dlms_equalizer.G_FRAC={case.cfg.eff_g_frac}",
            f"-Ptb_dlms_equalizer.NUM_TAPS={case.cfg.num_taps}",
            f"-Ptb_dlms_equalizer.GUARD_W={case.cfg.guard_bits}",
            f"-Ptb_dlms_equalizer.PIPELINED={case.pipelined}",
            f"-Ptb_dlms_equalizer.EXTRA_DELAY={case.extra_delay}",
            *RTL_FILES,
            "testbench/tb_dlms_equalizer.v",
        ]
        subprocess.run(compile_cmd, cwd=root, env=env, check=True, capture_output=True, text=True)

        sim_cmd = [
            vvp,
            paths["vvp"].relative_to(root).as_posix(),
            f"+TAG={case.tag}",
            f"+NUM_SAMPLES={case.num_samples}",
            f"+TRAIN_DELAY={training_delay}",
            f"+MU_Q={mu_q}",
            f"+GAP_EVERY={case.gap_every}",
            f"+STIM_FILE={paths['stim'].relative_to(root).as_posix()}",
            f"+EXP_Y_FILE={paths['exp_y'].relative_to(root).as_posix()}",
            f"+EXP_E_FILE={paths['exp_e'].relative_to(root).as_posix()}",
            f"+EXP_W_FILE={paths['exp_w'].relative_to(root).as_posix()}",
            f"+OUT_FILE={paths['rtl_out'].relative_to(root).as_posix()}",
        ]
        if case.dump_vcd:
            sim_cmd.append(f"+VCD_FILE={paths['vcd'].relative_to(root).as_posix()}")

        sim_proc = subprocess.run(sim_cmd, cwd=root, env=env, check=True, capture_output=True, text=True)
        stdout_line = sim_proc.stdout.strip().splitlines()[-1] if sim_proc.stdout.strip() else ""

        y_rtl, e_rtl, w_rtl, meta = _parse_rtl_output(paths["rtl_out"], case.num_samples, case.cfg.num_taps)
        y_diff_q = y_rtl - exp_y_ref
        e_diff_q = e_rtl - exp_e_ref
        w_diff_q = w_rtl - exp_w_ref

        y_match = int(np.sum(y_diff_q == 0))
        e_match = int(np.sum(e_diff_q == 0))
        w_match = int(np.sum(w_diff_q == 0))

        y_diff_f = fixed_to_float(y_diff_q, case.cfg.frac_bits)
        e_diff_f = fixed_to_float(e_diff_q, case.cfg.frac_bits)
        case_pass = (
            y_match == case.num_samples
            and e_match == case.num_samples
            and w_match == case.cfg.num_taps
            and meta.get("ovf_sticky", 1) == 0
            and meta.get("errors", 1) == 0
        )
        all_pass = all_pass and case_pass

        results.append(
            {
                "tag": case.tag,
                "config": case.cfg.name,
                "pipelined": bool(case.pipelined),
                "adaptation_delay_D": case.delay_total,
                "output_latency_cycles": meta.get("lat_y", -1),
                "gap_every": case.gap_every,
                "total_samples": case.num_samples,
                "y_matching_samples": y_match,
                "e_matching_samples": e_match,
                "w_matching_taps": w_match,
                "y_max_abs_err_lsb": int(np.max(np.abs(y_diff_q))),
                "y_max_abs_err_real": float(np.max(np.abs(y_diff_f))),
                "y_mse_vs_python_fx": float(np.mean(y_diff_f**2)),
                "e_max_abs_err_lsb": int(np.max(np.abs(e_diff_q))),
                "e_mse_vs_python_fx": float(np.mean(e_diff_f**2)),
                "overflow_sticky": meta.get("ovf_sticky", -1),
                "status": "PASS" if case_pass else "FAIL",
                "vvp_message": stdout_line,
            }
        )

    report = {
        "overall_status": "PASS" if all_pass else "FAIL",
        "cases": results,
    }

    acc_dir = root / "results" / "accuracy"
    acc_dir.mkdir(parents=True, exist_ok=True)
    with (acc_dir / "python_vs_rtl_verification.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_verification_suite()
    print(json.dumps(rep, indent=2))
