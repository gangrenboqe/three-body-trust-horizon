"""阶段 4：trust-horizon 寿命谱的系综向量化版（40 号工单）。

与 experiment_stage3.py（CPU 逐条版）的关系：
  - 物理模型、积分器系数、采样口径、判据（首次 sep>tol 的步时刻）、右删失定义**零改动**；
  - 差别只有一条：把「一次积分一条轨道」改成「一次积分 M 条轨道」（numpy 广播 / 可选 cupy）。
  - 原版保留作为对照：--check-cpu 模式下同初值同参数逐条重跑并比对 T 与 final_sep。

一致性约定（验收线 <1e-6）：
  batch 版与逐条版的每一步都是同一批逐元素浮点运算（广播只是把循环摊平），
  预期逐位一致或差异在机器精度量级（~1e-16）；实测值写进 consistency_report。

口径提醒（沿袭 stage3 的诚实声明）：
  T = 首次 |q_perturbed - q_nominal|_F > tol 的步时刻（(i+1)*dt，与逐条版同口径）；
  final_sep = 已越界条取越界时刻的 sep，右删失条取最后一个对齐采样点的 sep；
  到预算未超 = 右删失，不是「永不」。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from initial_conditions import FIGURE8_PERIOD, figure8_state
from integrators import forest_ruth_step, forest_ruth_step_batch
from systems import three_body_accel, three_body_accel_batch, three_body_accel_pair

DEFAULT_EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]

# accel 实现选择：pair=牛顿第三定律恒等变形（快 ~2×，默认）；full=全矩阵广播（与逐条版求和序最接近）
ACCEL_IMPL = {"pair": three_body_accel_pair, "full": three_body_accel_batch}


def pick_xp(engine: str) -> tuple[ModuleType, str]:
    """--engine auto|numpy|cupy：cupy 不可用就退化 numpy，不报错（40 号要求）。"""
    if engine == "numpy":
        return np, "numpy(CPU)"
    try:
        import cupy as cp
        return cp, f"cupy(GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()})"
    except Exception as e:
        if engine == "cupy":
            print(f"  cupy 不可用（{e.__class__.__name__}: {e}），退化为 numpy(CPU)", flush=True)
        return np, "numpy(CPU)"


def nominal_trajectory(dt: float, n_steps: int, sample_every: int) -> list[np.ndarray]:
    """名义轨道（ε=0）与逐条版同源同参——保证对照公平。"""
    state = figure8_state(eps=0.0)
    traj = [state[0].copy()]
    for i in range(n_steps):
        state = forest_ruth_step(state, three_body_accel, dt)
        if (i + 1) % sample_every == 0:
            traj.append(state[0].copy())
    return traj


def measure_horizon_batch(seeds: list[int], eps: float, dt: float, n_steps: int,
                          sample_every: int, nominal: list[np.ndarray], tol: float,
                          xp: ModuleType, accel_impl: str = "pair") -> tuple[np.ndarray, np.ndarray]:
    """M 条受扰轨道一次积分（batch 版 measure_horizon）。

    返回 (T[M], final_sep[M])（numpy 数组；T 中右删失 = NaN），判定口径与逐条版一致。
    """
    M = len(seeds)
    nominal_x = xp.asarray(np.stack(nominal))               # (K, 3, 2) 一次性拷入
    # figure8_state 返回 [q(3,2), v(3,2)]；M 条堆叠在 axis=1 → state=[q(M,3,2), v(M,3,2)]
    state0 = xp.stack([xp.asarray(figure8_state(eps=eps, seed=s)) for s in seeds], axis=1)
    state = (state0[0], state0[1])                          # step_batch 返回元组，不 stack
    final_sep = xp.zeros(M)
    T = xp.full(M, xp.nan)
    alive = xp.ones(M, dtype=bool)

    k = 0
    accel_fn = ACCEL_IMPL[accel_impl]
    for i in range(n_steps):
        state = forest_ruth_step_batch(
            state, lambda q: accel_fn(q, xp=xp), dt, xp=xp)
        if (i + 1) % sample_every == 0:
            k += 1
            ref = nominal_x[min(k, len(nominal) - 1)]              # (3,2)
            sep = xp.sqrt(xp.sum((state[0] - ref) ** 2, axis=(1, 2)))  # (M,)
            cross = alive & (sep > tol)
            alive = alive & ~cross
            final_sep = xp.where(cross, sep, final_sep)            # 越界条记录越界时刻 sep
            T = xp.where(cross, (i + 1) * dt, T)
            # 活条的 final_sep 持续更新到最后一拍（右删失条 = 最后采样点 sep）
            final_sep = xp.where(alive, sep, final_sep)
    return (None if T is None else np.asarray(T.get() if hasattr(T, "get") else T),
            np.asarray(final_sep.get() if hasattr(final_sep, "get") else final_sep))


def check_against_cpu(seeds: list[int], eps: float, dt: float, n_steps: int,
                      sample_every: int, nominal: list[np.ndarray], tol: float,
                      T_batch: np.ndarray, sep_batch: np.ndarray) -> dict:
    """同初值同参数，用原版 measure_horizon 逐条重跑，比对 T 与 final_sep。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from experiment_stage3 import measure_horizon  # 原版，不改

    n = len(seeds)
    dT_max, dsep_max = 0.0, 0.0
    mismatch = []
    for m, seed in enumerate(seeds):
        t_cpu, sep_cpu = measure_horizon(seed, eps, dt, n_steps, sample_every, nominal, tol)
        t_bat = None if np.isnan(T_batch[m]) else float(T_batch[m])
        d_t = 0.0 if (t_cpu is None) == (t_bat is None) else float("inf")
        if t_cpu is not None and t_bat is not None:
            d_t = abs(t_cpu - t_bat)
        d_s = abs(sep_cpu - float(sep_batch[m]))
        dT_max = max(dT_max, d_t)
        dsep_max = max(dsep_max, d_s)
        if d_t > 1e-6 or d_s > 1e-6:
            mismatch.append({"seed": seed, "T_cpu": t_cpu, "T_batch": t_bat,
                             "dT": d_t, "dsep": d_s})
    return {"n_checked": n, "max_abs_dT": dT_max, "max_abs_dsep": dsep_max,
            "within_1e-6": dT_max < 1e-6 and dsep_max < 1e-6, "mismatches": mismatch[:10]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="figure-8 可信时界寿命谱（阶段 4，系综向量化）")
    p.add_argument("--ensemble-size", type=int, default=10000,
                   help="每档 ε 的轨道条数（规模参数：1000 / 10000 / 100000）")
    p.add_argument("--eps-list", type=str, default=",".join(str(e) for e in DEFAULT_EPS))
    p.add_argument("--engine", type=str, default="auto", choices=["auto", "numpy", "cupy"])
    p.add_argument("--accel", type=str, default="pair", choices=["pair", "full"],
                   help="pair=牛顿第三定律对实现（快约 2×）；full=全矩阵广播（求和序最接近逐条版）")
    p.add_argument("--check-cpu", action="store_true",
                   help="同初值用原版逐条重跑 min(size,30) 条做一致性对照（写 consistency_report.json）")
    p.add_argument("--max-periods", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=2e-3)
    p.add_argument("--sample-every", type=int, default=20)
    p.add_argument("--tol", type=float, default=0.1)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--out", type=str, default=None,
                   help="产物目录（挂机跑请指到 %TEMP% 下的可写路径）")
    args = p.parse_args(argv)

    out_dir = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "benchmarks" / "stage4_batch")
    out_dir.mkdir(parents=True, exist_ok=True)
    eps_list = [float(e) for e in args.eps_list.split(",")]
    dt = args.dt
    n_steps = int(round(args.max_periods * FIGURE8_PERIOD / dt))
    budget = args.max_periods * FIGURE8_PERIOD

    xp, engine_desc = pick_xp(args.engine)
    print(f"配置：engine={engine_desc}, dt={dt}, n_steps={n_steps}（≈{args.max_periods:g} 周期），"
          f"{len(eps_list)} 档 × {args.ensemble_size} 条，tol={args.tol}", flush=True)

    print("积分名义轨道（ε=0，CPU 单条，与逐条版同源）……", flush=True)
    t0 = time.perf_counter()
    nominal = nominal_trajectory(dt, n_steps, args.sample_every)
    print(f"名义轨道完成（{len(nominal)} 点，{time.perf_counter() - t0:.1f}s）", flush=True)

    rows, engine_wall = [], 0.0
    for eps in eps_list:
        seeds = [args.seed_base + j for j in range(args.ensemble_size)]
        t0 = time.perf_counter()
        T, final_sep = measure_horizon_batch(
            seeds, eps, dt, n_steps, args.sample_every, nominal, args.tol, xp,
            accel_impl=args.accel)
        wall = time.perf_counter() - t0
        engine_wall += wall
        censored = int(np.isnan(T).sum())
        ts = T[~np.isnan(T)]
        print(f"ε={eps:g}: 越界 {len(ts)}/{args.ensemble_size}（删失 {censored}）"
              + (f"，中位 T={statistics.median(ts):.3f}" if len(ts) else "，本预算内无一越界")
              + f"，耗时 {wall:.1f}s", flush=True)
        for j, seed in enumerate(seeds):
            rows.append({"eps": eps, "seed": seed,
                         "T": "" if np.isnan(T[j]) else float(T[j]),
                         "censored": int(np.isnan(T[j])), "final_sep": float(final_sep[j])})

    csv_path = out_dir / "lifetime.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["eps", "seed", "T", "censored", "final_sep"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "definition": "T = 首次 sep>tol 的步时刻；到预算未超 = 右删失（口径与 stage3 逐条版一致）",
        "config": {"engine": engine_desc, "accel": args.accel, "ensemble_size": args.ensemble_size,
                   "dt": dt, "n_steps": n_steps, "max_periods": args.max_periods,
                   "sample_every": args.sample_every, "tol_position": args.tol,
                   "integrator": "Forest-Ruth 4 阶（batch 版）", "softening": 1e-6},
        "wall_seconds": {"ensemble_total": round(engine_wall, 1)},
        "per_eps": {},
    }
    for eps in eps_list:
        sub = [r for r in rows if r["eps"] == eps]
        ts = [r["T"] for r in sub if not r["censored"]]
        summary["per_eps"][f"{eps:g}"] = {
            "n": len(sub), "crossed": len(ts), "censored": len(sub) - len(ts),
            "T_median": statistics.median(ts) if ts else None,
            "censored_fraction": (len(sub) - len(ts)) / len(sub),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.check_cpu:
        n_check = min(args.ensemble_size, 30)
        print(f"一致性对照：前 {n_check} 条（ε=1e-3 档）用原版逐条重跑……", flush=True)
        eps_check = 1e-3
        seeds = [args.seed_base + j for j in range(n_check)]
        T_c, sep_c = measure_horizon_batch(seeds, eps_check, dt, n_steps,
                                           args.sample_every, nominal, args.tol, xp,
                                           accel_impl=args.accel)
        report = check_against_cpu(seeds, eps_check, dt, n_steps, args.sample_every,
                                   nominal, args.tol, T_c, sep_c)
        (out_dir / "consistency_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"一致性：max|ΔT|={report['max_abs_dT']:.3e}, max|Δsep|={report['max_abs_dsep']:.3e}, "
              f"通过 1e-6 线 = {report['within_1e-6']}", flush=True)

    print(f"\n产物：\n  {csv_path}\n  {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
