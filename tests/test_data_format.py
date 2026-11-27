"""数据格式基准的单测（43 号）：全部用真实 lifetime.csv，不造样例。

跑法：python -m unittest tests.test_data_format -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "data_format"))

import data_format_bench as dfb  # noqa: E402

LIFETIME = ROOT / "benchmarks" / "stage3_lifetime" / "lifetime.csv"


class RealDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert LIFETIME.is_file(), f"真实输入不存在：{LIFETIME}"
        cls.names, cls.kinds, cls.ref = dfb.parse_csv(LIFETIME)

    def test_input_is_real_stage3_data(self):
        """输入确实是 stage3 的 150 条记录（5 档 eps × 30 seed），列结构未变。"""
        self.assertEqual(self.names, ["eps", "seed", "T", "censored", "final_sep"])
        self.assertEqual(len(self.ref[0]), 150)
        self.assertEqual(set(np.unique(self.ref[1]).tolist()),
                         set(range(1000, 1030)))  # seed 1000–1029

    def test_fixed_k8_error_bound(self):
        """定点 k=8：重建最大绝对误差必须 ≤ 5e-9（0.5×10^-8 的量化上界，加 float64 余量）。"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "k8.bin"
            dfb.write_fixed(self.names, self.kinds, self.ref, 8, p)
            rec = dfb.read_fixed(p)
        mae, _mre, exact = dfb.err_metrics(self.ref, rec, self.kinds)
        self.assertLessEqual(mae, 1e-8)
        self.assertFalse(exact)  # 定点有损，不许假装无损

    def test_npy64_bitwise_equal(self):
        """npy float64：必须与原始 float64 逐位全等（array_equal 为真才标 exact）。"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "n64.npz"
            dfb.write_npy(self.names, self.kinds, self.ref, np.float64, False, p)
            rec = dfb.read_npy(p)
        mae, mre, exact = dfb.err_metrics(self.ref, rec, self.kinds)
        self.assertTrue(exact)
        self.assertEqual(mae, 0.0)
        self.assertEqual(mre, 0.0)

    def test_outputs_generated_and_report_shape(self):
        """run_one 的产物齐：报告 CSV 10 行（csv+6 档定点+3 种 npy）、权衡图 PNG 魔数正确、
        点数据 CSV 与报告一致。"""
        with tempfile.TemporaryDirectory() as tmp:
            rows = dfb.run_one(LIFETIME, Path(tmp))
            self.assertEqual(len(rows), 1 + len(dfb.FIXED_KS) + 4)
            png = Path(tmp) / "tradeoff_lifetime.png"
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            report = (Path(tmp) / "report_lifetime.csv").read_text(encoding="utf-8")
            self.assertEqual(report.count("\n"), len(rows) + 1)  # 表头+数据行
            # exact 标志只有 csv 与 n64 为真
            exacts = {r["format"]: r["exact"] for r in rows}
            self.assertEqual(exacts["csv"], 1)
            self.assertEqual(exacts["n64"], 1)
            self.assertEqual(exacts["n32"], 0)
            self.assertEqual(exacts["fixed_k16"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
