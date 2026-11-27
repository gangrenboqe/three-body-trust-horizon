"""数据格式与压缩基准（43 号工单）：真实实验数据的格式对比，不造样例。

对比 3 类格式（均为标准库 + numpy，零第三方依赖）：
  1) csv        —— 原始文本（无损基准；本模块重生成一份来测写读耗时）
  2) fixed_k{k} —— 二进制定点：浮点列 round(x·10^k) 存 int64，整数列原样 int64
  3) npy32/64(c)—— numpy savez（float32/float64；c = savez_compressed 再压缩）

每项报四个实测数：体积（对重生成 csv 的比值）、写入耗时、读取耗时、
精度损失（与原始 CSV 解析出的 float64 逐位对比，报最大绝对/相对误差；
只有 np.array_equal 为真才标 exact=1）。

输入只读，不改三体/LBM 任何已有数据与算法。
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import time
import zlib
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- 常量（阈值都写清为什么）

# fixed-point 扫描的十进制定点精度档位：k=4~16。
# 下界 4：对 T~126 的量级，绝对误差 5e-5 已超多数分析的可接受线；
# 上界 16：float64 有效十进制位 ~15.95，k>16 不会再降误差（int64 还会溢出）。
FIXED_KS = (4, 6, 8, 10, 12, 16)

# 误差地板：err=0 的点在 log 轴上画不下，统一压到 1e-16 画在"精确线"上。
# 选 1e-16 因为 float64 机器精度 ~2.2e-16，再低无意义。
ERR_FLOOR = 1e-16

# 相对误差分母地板：参考值为 0 或近 0 时避免除零，按绝对误差报（rel 列对这类点无意义）。
REL_DENOM_FLOOR = 1e-300

# 计时重复次数取中位数：3 次足够压掉单次抖动，又保持脚本秒级。
REPEAT = 3


# ---------------------------------------------------------------- CSV 解析

def parse_csv(path: Path) -> tuple[list[str], list[str], list[np.ndarray]]:
    """把纯数值 CSV 解析成 (列名, 列类型, float64 数组列)。

    列类型逐列判：非空单元格全都能 int() → 'int'（无损存）；否则 'float'。
    空单元格 = 缺失值，按 NaN 进参考数组（stage3 删失行的 T 就是空的——
    这是真实数据的形态，不许静默填 0）。出现非数值单元格直接报错。
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f"空 CSV 或缺数据行: {path}")
    header, data = rows[0], rows[1:]
    ncols = len(header)
    cols_raw = [[r[i] for r in data] for i in range(ncols)]

    kinds: list[str] = []
    arrays: list[np.ndarray] = []
    for raw in cols_raw:
        present = [x for x in raw if x != ""]
        is_int = bool(present)
        if is_int:
            try:
                for x in present:
                    int(x)
            except ValueError:
                is_int = False
        kinds.append("int" if is_int else "float")
        arrays.append(np.array([np.nan if x == "" else float(x) for x in raw],
                               dtype=np.float64))
    return header, kinds, arrays


# ---------------------------------------------------------------- 各格式的写 / 读

def _csv_text(names: list[str], cols: list[np.ndarray]) -> bytes:
    """无损重生成 CSV 文本（repr 全精度 17 位有效数字，round-trip 精确）。"""
    lines = [",".join(names)]
    n = len(cols[0])
    for i in range(n):
        lines.append(",".join(repr(float(c[i])) for c in cols))
    return ("\n".join(lines) + "\n").encode("ascii")


def write_csv(names: list[str], cols: list[np.ndarray], out: Path) -> int:
    data = _csv_text(names, cols)
    out.write_bytes(data)
    return len(data)


def read_csv(path: Path) -> list[np.ndarray]:
    with open(path, newline="", encoding="ascii") as f:
        rows = list(csv.reader(f))
    return [np.array([float(r[i]) for r in rows[1:]], dtype=np.float64)
            for i in range(len(rows[0]))]


# fixed 格式的 NaN 哨兵：int64 最小值（真实量化值不可能到这，安全）。
_NAN_SENTINEL = np.int64(-2 ** 63)


def write_fixed(names: list[str], kinds: list[str], cols: list[np.ndarray],
                k: int, out: Path) -> int:
    """二进制定点：浮点列 round(x·10^k)→int64；整数列原样 int64；NaN 用哨兵。头 = 一行 JSON。"""
    scale = 10.0 ** k
    ints = []
    for kind, col in zip(kinds, cols):
        if kind == "float":
            mask = np.isnan(col)
            a = np.rint(np.where(mask, 0.0, col * scale)).astype("<i8")
            a[mask] = _NAN_SENTINEL
        else:
            a = np.where(np.isnan(col), _NAN_SENTINEL, col).astype("<i8")
        ints.append(a)
    meta = json.dumps({"magic": "DFX1", "k": k, "kinds": kinds,
                       "names": names, "n": len(cols[0])}, ensure_ascii=False).encode("utf-8")
    body = b"".join(a.tobytes() for a in ints)
    out.write_bytes(struct.pack("<I", len(meta)) + meta + body)
    return 4 + len(meta) + len(body)


def read_fixed(path: Path) -> list[np.ndarray]:
    raw = path.read_bytes()
    (mlen,) = struct.unpack("<I", raw[:4])
    meta = json.loads(raw[4:4 + mlen])
    body = raw[4 + mlen:]
    scale = 10.0 ** meta["k"]
    n, ncol = meta["n"], len(meta["names"])
    cols: list[np.ndarray] = []
    for j, kind in enumerate(meta["kinds"]):
        a = np.frombuffer(body[j * n * 8:(j + 1) * n * 8], dtype="<i8").astype(np.float64)
        a[a == float(_NAN_SENTINEL)] = np.nan
        cols.append(a / scale if kind == "float" else a)
    return cols


def write_npy(names: list[str], kinds: list[str], cols: list[np.ndarray],
              float_dtype: np.dtype, compress: bool, out: Path) -> int:
    arrays = {}
    for name, kind, col in zip(names, kinds, cols):
        arrays[name] = (col.astype(float_dtype) if kind == "float"
                        else col.astype(np.int64))
    saver = np.savez_compressed if compress else np.savez
    with open(out, "wb") as f:
        saver(f, **arrays)
    return out.stat().st_size


def read_npy(path: Path) -> list[np.ndarray]:
    with np.load(path) as z:
        return [z[k].astype(np.float64) for k in z.files]


# ---------------------------------------------------------------- 误差与计时

def err_metrics(ref: list[np.ndarray], rec: list[np.ndarray],
                kinds: list[str]) -> tuple[float, float, bool]:
    """(最大绝对误差, 最大相对误差, 是否逐位全等)。NaN 感知：两边都缺才算缺得一致。"""
    max_abs = 0.0
    max_rel = 0.0
    exact = True
    for kind, a, b in zip(kinds, ref, rec):
        if a.shape != b.shape:
            return float("inf"), float("inf"), False
        if not np.array_equal(a, b, equal_nan=True):
            exact = False
        both_nan = np.isnan(a) & np.isnan(b)
        if np.any(np.isnan(a) != np.isnan(b)):      # 一边缺一边不缺 = 结构性错误
            return float("inf"), float("inf"), False
        if kind == "int":
            continue
        d = np.abs(a - b)
        d[both_nan] = 0.0
        if d.size:
            max_abs = max(max_abs, float(d.max()))
            denom = np.maximum(np.abs(a), REL_DENOM_FLOOR)
            max_rel = max(max_rel, float((d / denom).max()))
    return max_abs, max_rel, exact


def timed(fn, repeat: int = REPEAT) -> tuple[object, float]:
    """跑 repeat 次取中位耗时（秒），返回最后一次的结果。"""
    times = []
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return result, times[len(times) // 2]


# ---------------------------------------------------------------- 基准主流程

def bench(input_csv: Path, out_dir: Path, ks: tuple[int, ...] = FIXED_KS) -> list[dict]:
    """对一个输入 CSV 跑全部格式，返回报告行（dict 列表）。"""
    names, kinds, ref = parse_csv(input_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    # 基准：重生成 csv（无损参考格式；写读耗时按本模块的重生成实现计）
    p = out_dir / f"{input_csv.stem}.regen.csv"
    size_csv, w_ms = timed(lambda: write_csv(names, ref, p))
    rec, r_ms = timed(lambda: read_csv(p))
    mae, mre, exact = err_metrics(ref, rec, kinds)
    rows.append(dict(input=input_csv.name, format="csv", size_bytes=size_csv,
                     size_ratio=1.0, write_ms=w_ms * 1e3, read_ms=r_ms * 1e3,
                     max_abs_err=mae, max_rel_err=mre, exact=int(exact)))

    for k in ks:
        p = out_dir / f"{input_csv.stem}.fixed_k{k}.bin"
        size, w_ms = timed(lambda k=k, p=p: write_fixed(names, kinds, ref, k, p))
        rec, r_ms = timed(lambda p=p: read_fixed(p))
        mae, mre, exact = err_metrics(ref, rec, kinds)
        rows.append(dict(input=input_csv.name, format=f"fixed_k{k}", size_bytes=size,
                         size_ratio=size / size_csv, write_ms=w_ms * 1e3,
                         read_ms=r_ms * 1e3, max_abs_err=mae, max_rel_err=mre,
                         exact=int(exact)))

    for dt, comp in ((np.float32, False), (np.float32, True),
                     (np.float64, False), (np.float64, True)):
        tag = f"n{32 if dt == np.float32 else 64}{'c' if comp else ''}"
        p = out_dir / f"{input_csv.stem}.{tag}.npz"
        size, w_ms = timed(lambda dt=dt, comp=comp, p=p:
                           write_npy(names, kinds, ref, dt, comp, p))
        rec, r_ms = timed(lambda p=p: read_npy(p))
        mae, mre, exact = err_metrics(ref, rec, kinds)
        rows.append(dict(input=input_csv.name, format=tag, size_bytes=size,
                         size_ratio=size / size_csv, write_ms=w_ms * 1e3,
                         read_ms=r_ms * 1e3, max_abs_err=mae, max_rel_err=mre,
                         exact=int(exact)))
    return rows


# ---------------------------------------------------------------- 纯标准库 PNG 渲染
# 误差-体积权衡图：log-log，点=格式，蓝线=fixed-point 随 k 的轨迹，
# 紫色虚线=精确线（err=0 压到 ERR_FLOOR 展示）。
# 为什么自己写 PNG：AGENTS.md 零第三方依赖，不许引 matplotlib。

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path: Path, w: int, h: int, rgb: bytearray,
              meta: dict[str, str]) -> None:
    """8-bit RGB PNG 写出（IHDR + tEXt 元数据 + IDAT 逐行 filter0 + IEND）。"""
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes(rgb[y * w * 3:(y + 1) * w * 3]) for y in range(h))
    text = b"".join(
        k.encode("latin-1") + b"\x00\x00\x00\x00\x00" + v.encode("utf-8")
        for k, v in meta.items())
    png = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
           + _png_chunk(b"iTXt", text) + _png_chunk(b"IDAT", zlib.compress(raw, 9))
           + _png_chunk(b"IEND", b""))
    path.write_bytes(png)


class Canvas:
    def __init__(self, w: int, h: int, bg: tuple[int, int, int] = (255, 255, 255)):
        self.w, self.h = w, h
        self.px = bytearray(bg * (w * h))

    def set(self, x: int, y: int, c: tuple[int, int, int]) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(c)

    def rect(self, x0: int, y0: int, x1: int, y1: int, c: tuple[int, int, int]) -> None:
        for y in range(max(0, y0), min(self.h, y1 + 1)):
            for x in range(max(0, x0), min(self.w, x1 + 1)):
                self.set(x, y, c)

    def line(self, x0: int, y0: int, x1: int, y1: int,
             c: tuple[int, int, int], dash: int = 0) -> None:
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err, step = dx + dy, 0
        while True:
            if not dash or (step // dash) % 2 == 0:
                self.set(x0, y0, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1


# 5x7 像素字体（只含本图用到的字符：数字、c s v k n e、'.' '-' '/' ' '）
_FONT = {
    "0": ("###", "#.#", "#.#", "#.#", "#.#", "#.#", "###"),
    "1": ("..#", ".##", "..#", "..#", "..#", "..#", "###"),
    "2": ("###", "..#", "..#", "###", "#..", "#..", "###"),
    "3": ("###", "..#", "..#", ".##", "..#", "..#", "###"),
    "4": ("#.#", "#.#", "#.#", "###", "..#", "..#", "..#"),
    "5": ("###", "#..", "#..", "###", "..#", "..#", "###"),
    "6": ("###", "#..", "#..", "###", "#.#", "#.#", "###"),
    "7": ("###", "..#", "..#", ".#.", ".#.", ".#.", ".#."),
    "8": ("###", "#.#", "#.#", "###", "#.#", "#.#", "###"),
    "9": ("###", "#.#", "#.#", "###", "..#", "..#", "###"),
    "c": ("...", ".##", "#..", "#..", "#..", "#..", ".##"),
    "s": ("...", ".##", "#..", ".#.", "..#", "..#", "##."),
    "v": ("...", "#.#", "#.#", "#.#", "#.#", "#.#", ".#."),
    "k": ("#..", "#.#", "##.", "#..", "##.", "#.#", "#.#"),
    "n": ("...", "##.", "#.#", "#.#", "#.#", "#.#", "#.#"),
    "e": (".##", "#..", "#.#", "##.", "#..", "#..", ".##"),
    ".": ("...", "...", "...", "...", "...", ".#.", ".#."),
    "-": ("...", "...", "...", "###", "...", "...", "..."),
    "/": ("..#", "..#", ".#.", ".#.", ".#.", "#..", "#.."),
    " ": ("...", "...", "...", "...", "...", "...", "..."),
}


def draw_text(cv: Canvas, x: int, y: int, text: str,
              c: tuple[int, int, int], scale: int = 2) -> None:
    cx = x
    for ch in text:
        glyph = _FONT.get(ch)
        if glyph:
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "#":
                        cv.rect(cx + gx * scale, y + gy * scale,
                                cx + (gx + 1) * scale - 1, y + (gy + 1) * scale - 1, c)
        cx += (4 if glyph else 2) * scale + scale


_FMT_COLORS = {
    "csv": (90, 90, 90),
    "n32": (230, 140, 20), "n32c": (170, 90, 10),
    "n64": (30, 160, 70), "n64c": (10, 100, 40),
}
_FIXED_COLOR = (40, 90, 220)
_EXACT_COLOR = (150, 80, 160)


def render_tradeoff(rows: list[dict], out_png: Path,
                    title_meta: dict[str, str]) -> list[dict]:
    """按报告行画权衡图，返回落盘 CSV 用的点数据。"""
    W, H = 920, 600
    L, R, T, B = 90, W - 200, 30, H - 70          # 绘图区（右侧留图例位）
    cv = Canvas(W, H)

    pts = []
    for r in rows:
        err = r["max_rel_err"] if r["max_rel_err"] > 0 else ERR_FLOOR
        pts.append((r["format"], r["size_ratio"], err, r["exact"]))
    xs = [np.log10(p[1]) for p in pts]
    ys = [np.log10(p[2]) for p in pts]
    x0, x1 = min(xs) - 0.15, max(max(xs), 0) + 0.15
    y0, y1 = min(min(ys), np.log10(ERR_FLOOR)) - 0.3, max(ys) + 0.3

    def X(v: float) -> int:
        return int(L + (v - x0) / (x1 - x0) * (R - L))

    def Y(v: float) -> int:
        return int(B - (v - y0) / (y1 - y0) * (B - T))

    # 网格与轴刻度（十进位）
    import math
    for gx in range(math.ceil(x0), math.floor(x1) + 1):
        cv.line(X(gx), T, X(gx), B, (225, 225, 225))
        draw_text(cv, X(gx) - 14, B + 8, f"1e{gx}" if gx else "1", (60, 60, 60))
    for gy in range(math.ceil(y0), math.floor(y1) + 1):
        cv.line(L, Y(gy), R, Y(gy), (225, 225, 225))
        draw_text(cv, 8, Y(gy) - 6, f"1e{gy}" if gy else "1", (60, 60, 60))
    cv.line(L, B, R, B, (20, 20, 20))
    cv.line(L, T, L, B, (20, 20, 20))
    draw_text(cv, X(0) - 30, B + 24, "/csv", (60, 60, 60))

    # 精确线（err=0 压到地板画在这条虚线上）
    cv.line(L, Y(np.log10(ERR_FLOOR)), R, Y(np.log10(ERR_FLOOR)), _EXACT_COLOR, dash=4)

    # fixed-point 轨迹线 + 各格式散点
    fixed = sorted((p for p in pts if p[0].startswith("fixed_")),
                   key=lambda p: p[1])
    for a, b in zip(fixed, fixed[1:]):
        cv.line(X(np.log10(a[1])), Y(np.log10(a[2])),
                X(np.log10(b[1])), Y(np.log10(b[2])), _FIXED_COLOR)
    for fmt, ratio, err, exact in pts:
        col = _FIXED_COLOR if fmt.startswith("fixed_") else _FMT_COLORS[fmt]
        cx, cy = X(np.log10(ratio)), Y(np.log10(err))
        cv.rect(cx - 4, cy - 4, cx + 4, cy + 4, col)

    # 图例
    lx, ly = R + 16, T + 6
    for fmt, _ratio, _err, _exact in pts:
        col = _FIXED_COLOR if fmt.startswith("fixed_") else _FMT_COLORS[fmt]
        cv.rect(lx, ly, lx + 10, ly + 10, col)
        label = fmt.replace("fixed_", "")
        draw_text(cv, lx + 16, ly + 1, label, (30, 30, 30))
        ly += 20

    write_png(out_png, W, H, cv.px, title_meta)
    return [dict(format=p[0], size_ratio=p[1], max_rel_err=p[2], exact=p[3])
            for p in pts]


# ---------------------------------------------------------------- 报告与入口

REPORT_COLS = ("input", "format", "size_bytes", "size_ratio", "write_ms",
               "read_ms", "max_abs_err", "max_rel_err", "exact")


def write_report(rows: list[dict], out_csv: Path) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REPORT_COLS)
        for r in rows:
            w.writerow([r["input"], r["format"], r["size_bytes"],
                        f"{r['size_ratio']:.4f}", f"{r['write_ms']:.3f}",
                        f"{r['read_ms']:.3f}", f"{r['max_abs_err']:.3e}",
                        f"{r['max_rel_err']:.3e}", r["exact"]])


def write_points_csv(points: list[dict], out_csv: Path) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("format", "size_ratio", "max_rel_err", "exact"))
        for p in points:
            w.writerow([p["format"], f"{p['size_ratio']:.6f}",
                        f"{p['max_rel_err']:.3e}", p["exact"]])


def print_table(rows: list[dict]) -> None:
    print(f"{'format':<10} {'size':>10} {'ratio':>7} {'w_ms':>9} "
          f"{'r_ms':>9} {'max_abs':>10} {'max_rel':>10} exact")
    for r in rows:
        print(f"{r['format']:<10} {r['size_bytes']:>10} {r['size_ratio']:>7.3f} "
              f"{r['write_ms']:>9.3f} {r['read_ms']:>9.3f} "
              f"{r['max_abs_err']:>10.2e} {r['max_rel_err']:>10.2e} {r['exact']:>5}")


def run_one(input_csv: Path, out_dir: Path) -> list[dict]:
    rows = bench(input_csv, out_dir)
    write_report(rows, out_dir / f"report_{input_csv.stem}.csv")
    meta = {
        "Software": "benchmarks/data_format/data_format_bench.py",
        "Title": f"err-size tradeoff: {input_csv.name}",
        "Comment": "43 号工单：真实数据格式对比；点数据见同名 .csv",
    }
    points = render_tradeoff(rows, out_dir / f"tradeoff_{input_csv.stem}.png", meta)
    write_points_csv(points, out_dir / f"tradeoff_{input_csv.stem}.csv")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="真实数据的格式/压缩基准（43 号）")
    ap.add_argument("--input", type=Path, help="单个输入 CSV")
    ap.add_argument("--all", action="store_true", help="跑三体 lifetime + sep_series + lbm force_series 三份真实数据")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    args = ap.parse_args()

    here = Path(__file__).resolve()
    tb_root = here.parents[2]                       # three-body-trust-horizon/
    if args.all:
        inputs = [
            tb_root / "benchmarks" / "stage3_lifetime" / "lifetime.csv",
            tb_root / "benchmarks" / "v3_segmented" / "sep_series_v3.csv",
            tb_root.parent / "lbm-probe" / "benchmarks" / "force_compare" / "force_series.csv",
        ]
    elif args.input:
        inputs = [args.input]
    else:
        inputs = [tb_root / "benchmarks" / "stage3_lifetime" / "lifetime.csv"]

    for inp in inputs:
        if not inp.is_file():
            raise FileNotFoundError(f"输入不存在（只读引用，不生成）：{inp}")
        print(f"=== {inp.name} ({inp.stat().st_size} B)")
        rows = run_one(inp, args.out)
        print_table(rows)
        print()


if __name__ == "__main__":
    main()
