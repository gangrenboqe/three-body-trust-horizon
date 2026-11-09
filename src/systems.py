"""动力系统定义：等质量三体（Newton 引力，Plummer 软化）。

软化（softening）ε² 加在 r² 上防止近距奇点导致积分器崩溃——
这是数值做法，物理上等于换成 Plummer 软化势，README 诚实边界里必须注明。

约定：q 形状 (N, D)——N 个质点、D 维；这里 N=3、D=2。
"""
from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

import numpy as np

G = 1.0
SOFTENING2 = 1e-6 ** 2  # 施工单指定软化 1e-6


def three_body_accel(q: np.ndarray, masses: np.ndarray | None = None,
                     g: float = G, soft2: float = SOFTENING2) -> np.ndarray:
    """N 体加速度：a_i = Σ_{j≠i} G m_j (q_j - q_i) / (|q_j - q_i|² + soft²)^{3/2}"""
    n = q.shape[0]
    m = np.ones(n) if masses is None else masses
    accel = np.zeros_like(q)
    for i in range(n):
        diff = q - q[i]                      # (N, D)
        diff[i] = 0.0                        # 不对自己求
        r2 = np.sum(diff * diff, axis=1) + soft2
        accel[i] = g * np.sum((m / r2 ** 1.5)[:, None] * diff, axis=0)
    return accel


def three_body_accel_batch(
    q: np.ndarray,
    masses: np.ndarray | None = None,
    g: float = G,
    soft2: float = SOFTENING2,
    xp: ModuleType | None = None,
) -> np.ndarray:
    """系综版 N 体加速度：q 形状 (M, N, D)——M 条轨道一次算完（40 号向量化）。

    公式与 three_body_accel 逐条完全相同（a_i = Σ_{j≠i} G m_j (q_j-q_i)/(|·|²+soft²)^{3/2}），
    只把两两差改成广播：diff 形状 (M, N, N, D)，沿 j 轴求和。
    xp 参数用于可选 CUDA（cupy）——传入 cupy 即在 GPU 上跑；默认 numpy（CPU）。
    对角（自作用）用 eye 屏蔽；r2 对角位 = soft2 > 0，不会除零，贡献乘 diff=0 后归零。
    """
    xp = np if xp is None else xp
    m = xp.ones(q.shape[1]) if masses is None else masses
    diff = q[:, None, :, :] - q[:, :, None, :]              # (M, i, j, D) = q_j - q_i（与逐条版同向）
    eye = xp.eye(q.shape[1], dtype=bool)                    # (N, N)
    diff = xp.where(eye[None, :, :, None], xp.zeros(1), diff)
    r2 = xp.sum(diff * diff, axis=-1) + soft2               # (M, N, N)
    inv = (m / r2 ** 1.5)[..., None]                        # (M, N, N, 1)
    return g * xp.sum(diff * inv, axis=2)                   # (M, N, D)


def three_body_accel_pair(
    q: np.ndarray,
    masses: np.ndarray | None = None,
    g: float = G,
    soft2: float = SOFTENING2,
    xp: ModuleType | None = None,
) -> np.ndarray:
    """系综版加速度·对(pair)实现（40 号）：利用等质量下 accel_ij = -accel_ji，
    只算 j>i 的 N(N-1)/2 对，代替 (N,N) 全矩阵 → 计算量约减半。

    数学上与 three_body_accel_batch 恒等（牛顿第三定律 + 等质量），
    浮点求和顺序不同 → 与逐条版差异在机器精度量级、随步数累积；
    一致性由 tests/test_batch.py 在 2000 步端到端口径实测把关（验收线 1e-6）。
    q 形状 (M, N, D)；xp 支持可选 cupy。
    """
    xp = np if xp is None else xp
    m = xp.ones(q.shape[1]) if masses is None else masses
    M, N = q.shape[0], q.shape[1]
    accel = xp.zeros((M, N, q.shape[2]))
    for i in range(N):
        for j in range(i + 1, N):
            d = q[:, j, :] - q[:, i, :]                     # (M, D) = q_j - q_i
            r2 = xp.sum(d * d, axis=1) + soft2              # (M,)
            f = (g * m[i] * m[j] / r2 ** 1.5)[:, None]      # (M, 1)
            accel[:, i, :] += f * d                          # i 被 j 吸引
            accel[:, j, :] -= f * d                          # j 被 i 吸引（等质量对称）
    return accel


def three_body_deriv(
    accel_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """RK4 用的导数包装。"""
    af = accel_fn or three_body_accel
    def deriv(state: np.ndarray) -> np.ndarray:
        return np.stack([state[1], af(state[0])])
    return deriv


def total_energy(q: np.ndarray, v: np.ndarray, masses: np.ndarray | None = None,
                 g: float = G, soft2: float = SOFTENING2) -> float:
    """总机械能 = 动能 + 成对势能（Plummer 软化）。守恒量，用于漂移监控。"""
    n = q.shape[0]
    m = np.ones(n) if masses is None else masses
    kinetic = 0.5 * float(np.sum(m[:, None] * v * v))
    potential = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r2 = float(np.sum((q[j] - q[i]) ** 2)) + soft2
            potential -= g * m[i] * m[j] / np.sqrt(r2)
    return kinetic + potential
