"""系综向量化一致性测试（40 号）：batch 版 vs CPU 逐条版，同初值同参数必须一致。

unittest 风格（项目零 pytest 依赖，与 tests/ 既有测试同栈）：
python -m unittest tests.test_batch -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from experiment_stage3 import measure_horizon  # 原版逐条（对照基准）  # noqa: E402
from experiment_stage3_batch import measure_horizon_batch, nominal_trajectory, pick_xp  # noqa: E402
from initial_conditions import figure8_state  # noqa: E402
from integrators import forest_ruth_step, forest_ruth_step_batch  # noqa: E402
from systems import three_body_accel, three_body_accel_batch, three_body_accel_pair  # noqa: E402


class TestBatchConsistency(unittest.TestCase):
    def test_01_accel_batch_matches_loop(self):
        """1 广播版加速度 = 逐条循环加速度（随机 5 条；同序求和，应逐位全等）。"""
        rng = np.random.default_rng(7)
        q = rng.normal(size=(5, 3, 2)) * 0.5
        a_batch = three_body_accel_batch(q)
        for m in range(5):
            self.assertTrue(np.array_equal(a_batch[m], three_body_accel(q[m])),
                            msg=f"轨道 {m} 加速度不一致")

    def test_02_step_batch_matches_loop(self):
        """2 batch Forest-Ruth 3 条 × 500 步 vs 逐条积分，终态一致（<1e-12；广播求和与 SIMD 求和可有机器精度差）。"""
        seeds = [1000, 1001, 1002]
        dt = 2e-3
        # figure8_state 返回 [q(3,2), v(3,2)]；堆叠 axis=1 → batch state=[q(M,3,2), v(M,3,2)]
        batch = np.stack([figure8_state(eps=1e-3, seed=s) for s in seeds], axis=1)
        singles = [figure8_state(eps=1e-3, seed=s) for s in seeds]
        for _ in range(500):
            batch = forest_ruth_step_batch(batch, lambda q: three_body_accel_batch(q), dt)
            singles = [forest_ruth_step(s, three_body_accel, dt) for s in singles]
        for m in range(len(seeds)):
            self.assertLess(float(np.abs(batch[0][m] - singles[m][0]).max()), 1e-12,
                            msg=f"轨道 {m} 位置漂移")
            self.assertLess(float(np.abs(batch[1][m] - singles[m][1]).max()), 1e-12,
                            msg=f"轨道 {m} 速度漂移")

    def test_03_horizon_batch_matches_cpu_row_by_row(self):
        """3 端到端：小预算（2000 步）下 T 与 final_sep 逐条与原版一致（<1e-12）。"""
        dt, n_steps, sample_every, tol = 2e-3, 2000, 20, 0.1
        nominal = nominal_trajectory(dt, n_steps, sample_every)
        seeds = [1000, 1001, 1002, 1003, 1004]
        T_b, sep_b = measure_horizon_batch(seeds, eps=1e-2, dt=dt, n_steps=n_steps,
                                           sample_every=sample_every, nominal=nominal,
                                           tol=tol, xp=np)
        for m, seed in enumerate(seeds):
            t_cpu, sep_cpu = measure_horizon(seed, 1e-2, dt, n_steps, sample_every,
                                             nominal, tol)
            t_bat = None if np.isnan(T_b[m]) else float(T_b[m])
            self.assertEqual(t_cpu is None, t_bat is None,
                             msg=f"seed={seed} 删失判定不一致: cpu={t_cpu} batch={t_bat}")
            if t_cpu is not None:
                self.assertLess(abs(t_cpu - t_bat), 1e-12, msg=f"seed={seed} T 不一致")
            self.assertLess(abs(sep_cpu - float(sep_b[m])), 1e-12, msg=f"seed={seed} final_sep 不一致")

    def test_04_pick_xp_fallback(self):
        """4 cupy 不可用时 pick_xp 退化 numpy，不报错。"""
        xp, desc = pick_xp("numpy")
        self.assertIs(xp, np)
        self.assertIn("numpy", desc)
        xp2, _ = pick_xp("auto")  # 本机没装 cupy 时退 numpy；装了则返回 cupy
        self.assertTrue(xp2 is np or "cupy" in str(xp2))

    def test_05_pair_impl_within_tolerance(self):
        """5 pair 实现（牛顿第三定律恒等变形，40 号默认）端到端把关：
        单步 vs full 差在机器精度；2000 步端到端 T/final_sep 与逐条版差 <1e-6（工单验收线）。"""
        rng = np.random.default_rng(11)
        q = rng.normal(size=(7, 3, 2)) * 0.5
        self.assertLess(
            float(np.abs(three_body_accel_pair(q) - three_body_accel_batch(q)).max()), 1e-12)
        dt, n_steps, sample_every, tol = 2e-3, 2000, 20, 0.1
        nominal = nominal_trajectory(dt, n_steps, sample_every)
        seeds = [1000, 1001, 1002, 1003, 1004]
        T_b, sep_b = measure_horizon_batch(seeds, eps=1e-2, dt=dt, n_steps=n_steps,
                                           sample_every=sample_every, nominal=nominal,
                                           tol=tol, xp=np, accel_impl="pair")
        worst_t, worst_s = 0.0, 0.0
        for m, seed in enumerate(seeds):
            t_cpu, sep_cpu = measure_horizon(seed, 1e-2, dt, n_steps, sample_every,
                                             nominal, tol)
            t_bat = None if np.isnan(T_b[m]) else float(T_b[m])
            self.assertEqual(t_cpu is None, t_bat is None)
            if t_cpu is not None:
                worst_t = max(worst_t, abs(t_cpu - t_bat))
            worst_s = max(worst_s, abs(sep_cpu - float(sep_b[m])))
        self.assertLess(worst_t, 1e-6, msg=f"T 最大差 {worst_t:.3e} 超 1e-6 验收线")
        self.assertLess(worst_s, 1e-6, msg=f"final_sep 最大差 {worst_s:.3e} 超 1e-6 验收线")


if __name__ == "__main__":
    unittest.main(verbosity=2)
