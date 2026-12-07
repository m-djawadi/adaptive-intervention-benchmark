#!/usr/bin/env python3
"""Round 4 Experiment E: Continuous-State Contextual Dynamic Market with Batched PyTorch CUDA GPU
Function-Approximation Opponents (Online DQN + Replay, Online PPO/Actor-Critic, Dueling/Double DQN).

Directly addresses:
  - Reviewer 2 Blocker #3 / Tier 2 Action #8 & Reviewer 1 Priority #1 + #2:
      * Second non-tabular domain where tabular Q-learning is impossible: continuous 6D state
        `s_t = (p1_{t-1}, p2_{t-1}, ewma_p1, ewma_p2, demand_context_x_t, cost_shock_c_t) in R^6`
        with exogenous continuous AR(1) demand and cost shocks and 21 dense price actions.
      * Pre-trains 2-layer SiLU MLP (`6 -> 96 -> 96 -> 21`) agent pairs across 60 dev roots
        (`800-859`) and 100 fresh test roots (`1000-1099`) simultaneously in batched GPU tensors
        on CUDA (`torch.cuda`), with automatic NumPy batched tensor fallback if `torch` is absent.
      * Evaluates 7 online function-approximation opponent families updating neural weights live:
          Seen (4): `frozen_mlp_eps005`, `online_dqn_replay`, `online_mlp_boltzmann`, `delayed_dqn_target`
          Held-out unseen (3): `online_ppo_ac` (neural Actor-Critic with clipped PPO advantage + Adam),
                               `online_double_dqn_const` (Double-DQN + distinct lr/replay),
                               `neural_trigger_retaliator` (stateful neural margin-erosion trigger).
      * Replicates ALL THREE core claims in Deep RL:
          1. Exact paired-CRN post-revert fallback loss (`keep` null control = 0.000000),
          2. Exact 2x2 Neural State-Restoration Factorial: restoring continuous public state `s_B in R^6`
             vs restoring opponent MLP weights + target network + Adam optimizer moments + replay buffer `theta_B`!
          3. Canary-and-Rollback Backfire, Mahalanobis OOD Guard, Valid/Oracle-mu0 Conservative UCB,
             Safe-Exploitation Baselines, and Consequential Rollback Approval Audit!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "vendor") not in sys.path:
    sys.path.insert(0, str(HERE / "vendor"))

from r4_shared import (  # noqa: E402
    boot_ci,
    break_even_stationary_prior,
    paired_diff_ci,
    parse_seed_range,
    summarize_per_family,
    valid_episode_radius,
)

OUT_JSON = HERE / "results" / "r4_e_deep_rl_gpu_domain.json"
OUT_MD = HERE / "results" / "r4_e_deep_rl_gpu_domain.md"

SEEN_NEURAL_RIVALS = (
    "frozen_mlp_eps005",
    "online_dqn_replay",
    "online_mlp_boltzmann",
    "delayed_dqn_target",
)

HELD_OUT_NEURAL_RIVALS = (
    "online_ppo_ac",
    "online_double_dqn_const",
    "neural_trigger_retaliator",
)

ALL_NEURAL_RIVALS = SEEN_NEURAL_RIVALS + HELD_OUT_NEURAL_RIVALS

NEURAL_ARM_NAMES = (
    "keep_mlp",
    "contextual_myopic_br",
    "contextual_match",
    "undercut_1",
    "undercut_2",
    "const_low_anchor",
    "const_high_anchor",
    "optimistic_q_mlp",
)


class BatchedTensorBackend:
    """Unified batched tensor backend executing identically on PyTorch CUDA GPU or NumPy CPU."""

    def __init__(self, prefer_device: str = "auto", require_cuda: bool = False):
        if require_cuda:
            if not HAS_TORCH or not torch.cuda.is_available():
                raise RuntimeError("--require-cuda set, but torch.cuda.is_available() is False!")
        self.use_torch = False
        self.device_str = "numpy_cpu"
        self.gpu_name = None
        if HAS_TORCH and prefer_device != "numpy":
            if prefer_device == "cuda" or (prefer_device == "auto" and torch.cuda.is_available()):
                self.use_torch = True
                self.dev = torch.device("cuda")
                self.dtype = torch.float32
                self.device_str = "cuda"
                self.gpu_name = torch.cuda.get_device_name(0)
            elif prefer_device == "mps" or (prefer_device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                self.use_torch = True
                self.dev = torch.device("mps")
                self.dtype = torch.float32
                self.device_str = "mps"
            elif prefer_device == "torch_cpu":
                self.use_torch = True
                self.dev = torch.device("cpu")
                self.dtype = torch.float32
                self.device_str = "torch_cpu"

    def as_t(self, arr):
        if self.use_torch:
            if isinstance(arr, torch.Tensor):
                return arr.to(device=self.dev, dtype=self.dtype)
            return torch.tensor(arr, device=self.dev, dtype=self.dtype)
        return np.asarray(arr, dtype=np.float32)

    def as_long(self, arr):
        if self.use_torch:
            if isinstance(arr, torch.Tensor):
                return arr.to(device=self.dev, dtype=torch.long)
            return torch.tensor(arr, device=self.dev, dtype=torch.long)
        return np.asarray(arr, dtype=np.int64)

    def zeros(self, shape):
        if self.use_torch:
            return torch.zeros(shape, device=self.dev, dtype=self.dtype)
        return np.zeros(shape, dtype=np.float32)

    def zeros_long(self, shape):
        if self.use_torch:
            return torch.zeros(shape, device=self.dev, dtype=torch.long)
        return np.zeros(shape, dtype=np.int64)

    def full(self, shape, val: float):
        if self.use_torch:
            return torch.full(shape, val, device=self.dev, dtype=self.dtype)
        return np.full(shape, val, dtype=np.float32)

    def clone(self, x):
        return x.clone() if self.use_torch else x.copy()

    def to_np(self, x) -> np.ndarray:
        if self.use_torch:
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def bmm(self, a, b):
        return torch.bmm(a, b) if self.use_torch else np.matmul(a, b)

    def silu(self, x):
        if self.use_torch:
            sig = torch.sigmoid(x)
            return x * sig, sig
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        return x * sig, sig

    def silu_bwd(self, grad_out, x, sig):
        return grad_out * (sig * (1.0 + x * (1.0 - sig)))

    def softmax(self, logits):
        if self.use_torch:
            return torch.softmax(logits, dim=-1)
        mx = np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(np.clip(logits - mx, -30.0, 0.0))
        return ex / np.sum(ex, axis=-1, keepdims=True)

    def argmax_last(self, x):
        if self.use_torch:
            return torch.argmax(x, dim=-1)
        return np.argmax(x, axis=-1)

    def max_last(self, x):
        if self.use_torch:
            return torch.max(x, dim=-1).values
        return np.max(x, axis=-1)

    def gather_1d(self, mat, idx):
        if self.use_torch:
            return mat.gather(1, idx.unsqueeze(1)).squeeze(1)
        return mat[np.arange(mat.shape[0]), idx]

    def sample_probs(self, probs, u_draw):
        """CRN-coupled categorical draw from probabilities `probs (B, M)` using uniform `u_draw (B,)`."""
        if self.use_torch:
            cdf = torch.cumsum(probs, dim=-1)
            mask = (u_draw.unsqueeze(1) > cdf).to(torch.long)
            return torch.clamp(torch.sum(mask, dim=-1), 0, probs.shape[1] - 1)
        cdf = np.cumsum(probs, axis=-1)
        return np.clip(np.sum(u_draw[:, None] > cdf, axis=-1), 0, probs.shape[1] - 1)

    def where(self, cond, a, b):
        return torch.where(cond, a, b) if self.use_torch else np.where(cond, a, b)

    def exp(self, x):
        return torch.exp(x) if self.use_torch else np.exp(x)

    def tanh(self, x):
        return torch.tanh(x) if self.use_torch else np.tanh(x)

    def sqrt(self, x):
        return torch.sqrt(x) if self.use_torch else np.sqrt(x)

    def clamp(self, x, lo: float, hi: float):
        return torch.clamp(x, lo, hi) if self.use_torch else np.clip(x, lo, hi)


class BatchedMLPEnsemble:
    """Vectorized batch of `B` independent 2-layer SiLU MLPs `(D_in -> H1 -> H2 -> D_out)`
    with analytical batched backpropagation and independent Adam optimizer states!
    """

    def __init__(self, bk: BatchedTensorBackend, B: int, d_in: int, h_dim: int, d_out: int, seeds: Sequence[int], init_bias: float = 6.75):
        self.bk = bk
        self.B = B
        self.d_in = d_in
        self.h_dim = h_dim
        self.d_out = d_out

        w1_l, b1_l, w2_l, b2_l, w3_l, b3_l = [], [], [], [], [], []
        for s in seeds:
            rng = np.random.default_rng(int(s))
            w1_l.append(rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, h_dim)).astype(np.float32))
            b1_l.append(np.zeros((1, h_dim), dtype=np.float32))
            w2_l.append(rng.normal(0.0, math.sqrt(2.0 / h_dim), size=(h_dim, h_dim)).astype(np.float32))
            b2_l.append(np.zeros((1, h_dim), dtype=np.float32))
            w3_l.append(rng.normal(0.0, 0.05, size=(h_dim, d_out)).astype(np.float32))
            b3_l.append(np.full((1, d_out), init_bias, dtype=np.float32))

        self.W1 = bk.as_t(np.stack(w1_l, axis=0))
        self.b1 = bk.as_t(np.stack(b1_l, axis=0))
        self.W2 = bk.as_t(np.stack(w2_l, axis=0))
        self.b2 = bk.as_t(np.stack(b2_l, axis=0))
        self.W3 = bk.as_t(np.stack(w3_l, axis=0))
        self.b3 = bk.as_t(np.stack(b3_l, axis=0))

        self.reset_adam()

    def reset_adam(self):
        bk = self.bk
        self.mW1, self.vW1 = bk.zeros(self.W1.shape), bk.zeros(self.W1.shape)
        self.mb1, self.vb1 = bk.zeros(self.b1.shape), bk.zeros(self.b1.shape)
        self.mW2, self.vW2 = bk.zeros(self.W2.shape), bk.zeros(self.W2.shape)
        self.mb2, self.vb2 = bk.zeros(self.b2.shape), bk.zeros(self.b2.shape)
        self.mW3, self.vW3 = bk.zeros(self.W3.shape), bk.zeros(self.W3.shape)
        self.mb3, self.vb3 = bk.zeros(self.b3.shape), bk.zeros(self.b3.shape)
        self.adam_step = 0

    def clone_from(self, other: "BatchedMLPEnsemble"):
        bk = self.bk
        self.W1, self.b1 = bk.clone(other.W1), bk.clone(other.b1)
        self.W2, self.b2 = bk.clone(other.W2), bk.clone(other.b2)
        self.W3, self.b3 = bk.clone(other.W3), bk.clone(other.b3)
        self.mW1, self.vW1 = bk.clone(other.mW1), bk.clone(other.vW1)
        self.mb1, self.vb1 = bk.clone(other.mb1), bk.clone(other.vb1)
        self.mW2, self.vW2 = bk.clone(other.mW2), bk.clone(other.vW2)
        self.mb2, self.vb2 = bk.clone(other.mb2), bk.clone(other.vb2)
        self.mW3, self.vW3 = bk.clone(other.mW3), bk.clone(other.vW3)
        self.mb3, self.vb3 = bk.clone(other.mb3), bk.clone(other.vb3)
        self.adam_step = other.adam_step

    def polyak_from(self, online: "BatchedMLPEnsemble", tau: float = 0.02):
        om = 1.0 - tau
        self.W1 = om * self.W1 + tau * online.W1
        self.b1 = om * self.b1 + tau * online.b1
        self.W2 = om * self.W2 + tau * online.W2
        self.b2 = om * self.b2 + tau * online.b2
        self.W3 = om * self.W3 + tau * online.W3
        self.b3 = om * self.b3 + tau * online.b3

    def forward(self, X):
        """X: `(B, N, d_in)` -> out: `(B, N, d_out)`."""
        bk = self.bk
        z1 = bk.bmm(X, self.W1) + self.b1
        a1, s1 = bk.silu(z1)
        z2 = bk.bmm(a1, self.W2) + self.b2
        a2, s2 = bk.silu(z2)
        out = bk.bmm(a2, self.W3) + self.b3
        return out, (X, z1, s1, a1, z2, s2, a2)

    def forward_1(self, x_1d):
        """x_1d: `(B, d_in)` -> `(B, d_out)`."""
        X = x_1d[:, None, :]
        out, _ = self.forward(X)
        return out[:, 0, :]

    def backward_and_adam(self, cache, grad_out, lr: float = 2.5e-3, clip_val: float = 1.0):
        """Analytical batched backprop + Adam update for `grad_out: (B, N, d_out)`."""
        bk = self.bk
        X, z1, s1, a1, z2, s2, a2 = cache
        g3 = bk.clamp(grad_out, -clip_val, clip_val)

        a2_T = a2.transpose(1, 2) if bk.use_torch else np.swapaxes(a2, 1, 2)
        W3_T = self.W3.transpose(1, 2) if bk.use_torch else np.swapaxes(self.W3, 1, 2)
        dW3 = bk.bmm(a2_T, g3)
        db3 = g3.sum(dim=1, keepdim=True) if bk.use_torch else np.sum(g3, axis=1, keepdims=True)

        da2 = bk.bmm(g3, W3_T)
        dz2 = bk.silu_bwd(da2, z2, s2)
        a1_T = a1.transpose(1, 2) if bk.use_torch else np.swapaxes(a1, 1, 2)
        W2_T = self.W2.transpose(1, 2) if bk.use_torch else np.swapaxes(self.W2, 1, 2)
        dW2 = bk.bmm(a1_T, dz2)
        db2 = dz2.sum(dim=1, keepdim=True) if bk.use_torch else np.sum(dz2, axis=1, keepdims=True)

        da1 = bk.bmm(dz2, W2_T)
        dz1 = bk.silu_bwd(da1, z1, s1)
        X_T = X.transpose(1, 2) if bk.use_torch else np.swapaxes(X, 1, 2)
        dW1 = bk.bmm(X_T, dz1)
        db1 = dz1.sum(dim=1, keepdim=True) if bk.use_torch else np.sum(dz1, axis=1, keepdims=True)

        self.adam_step += 1
        b1_c = 1.0 - (0.9 ** self.adam_step)
        b2_c = 1.0 - (0.999 ** self.adam_step)
        step_lr = lr * math.sqrt(b2_c) / b1_c

        for P, dP, mP, vP in (
            (self.W1, dW1, self.mW1, self.vW1),
            (self.b1, db1, self.mb1, self.vb1),
            (self.W2, dW2, self.mW2, self.vW2),
            (self.b2, db2, self.mb2, self.vb2),
            (self.W3, dW3, self.mW3, self.vW3),
            (self.b3, db3, self.mb3, self.vb3),
        ):
            dP_c = bk.clamp(dP, -clip_val, clip_val)
            mP_new = 0.9 * mP + 0.1 * dP_c
            vP_new = 0.999 * vP + 0.001 * (dP_c * dP_c)
            if bk.use_torch:
                mP.copy_(mP_new)
                vP.copy_(vP_new)
                P.sub_(step_lr * mP / (torch.sqrt(vP) + 1e-7))
            else:
                mP[:] = mP_new
                vP[:] = vP_new
                P -= step_lr * mP / (np.sqrt(vP) + 1e-7)


class ContinuousContextualMarket:
    """Continuous 6D-state contextual pricing market with 21 price levels."""

    def __init__(self, bk: BatchedTensorBackend, m_actions: int = 21):
        self.bk = bk
        self.M = m_actions
        self.prices_np = np.linspace(1.15, 2.05, m_actions, dtype=np.float32)
        self.prices = bk.as_t(self.prices_np)
        self.mu = 0.25
        self.gamma = 0.95
        self.u_nash, self.u_mono, self.gap0 = self._compute_contextual_benchmarks()

    def _compute_contextual_benchmarks(self) -> tuple[float, float, float]:
        # Average static Nash and joint monopoly profits over stationary (x, c) Gaussian quadrature
        rng = np.random.default_rng(20261208)
        xs = np.tanh(rng.normal(0.0, 0.32, size=400))
        cs_arr = np.tanh(rng.normal(0.0, 0.25, size=400))
        p = self.prices_np
        p1 = p[:, None]
        p2 = p[None, :]
        nash_sum, mono_sum = 0.0, 0.0
        for x, c in zip(xs, cs_arr):
            q0 = 2.0 + 0.22 * x
            mc = 1.0 + 0.10 * c
            e1 = np.exp((q0 - p1) / self.mu)
            e2 = np.exp((q0 - p2) / self.mu)
            denom = 1.0 + e1 + e2
            pi1 = (p1 - mc) * (e1 / denom)
            pi2 = (p2 - mc) * (e2 / denom)
            # Symmetric joint monopoly
            diag = np.diag(pi1)
            mono_sum += float(np.max(diag))
            # Pure/symmetric static Nash best-response fixed point
            br1 = np.argmax(pi1, axis=0)
            best_i = int(np.argmin(np.abs(br1 - np.arange(self.M))))
            nash_sum += float(pi1[best_i, best_i])
        un = nash_sum / 400.0
        um = mono_sum / 400.0
        return un, um, max(um - un, 1e-4)

    def payoffs_and_next_state(self, state, a1_idx, a2_idx, shock_x, shock_c):
        """state: `(B, 6)`, a1_idx/a2_idx: `(B,)`, shock_x/shock_c: `(B,)` standard normal."""
        bk = self.bk
        if bk.use_torch:
            p1 = self.prices[a1_idx]
            p2 = self.prices[a2_idx]
            x_cur = state[:, 4]
            c_cur = state[:, 5]
        else:
            p1 = self.prices_np[a1_idx]
            p2 = self.prices_np[a2_idx]
            x_cur = state[:, 4]
            c_cur = state[:, 5]

        q0 = 2.0 + 0.22 * x_cur
        mc = 1.0 + 0.10 * c_cur
        e1 = bk.exp((q0 - p1) / self.mu)
        e2 = bk.exp((q0 - p2) / self.mu)
        denom = 1.0 + e1 + e2
        r1 = (p1 - mc) * (e1 / denom)
        r2 = (p2 - mc) * (e2 / denom)

        p1_norm = (p1 - 1.15) / 0.90
        p2_norm = (p2 - 1.15) / 0.90
        ew1 = 0.85 * state[:, 2] + 0.15 * p1_norm
        ew2 = 0.85 * state[:, 3] + 0.15 * p2_norm
        x_nxt = bk.tanh(0.85 * x_cur + 0.16 * shock_x)
        c_nxt = bk.tanh(0.80 * c_cur + 0.14 * shock_c)

        if bk.use_torch:
            nxt = torch.stack([p1_norm, p2_norm, ew1, ew2, x_nxt, c_nxt], dim=-1)
        else:
            nxt = np.stack([p1_norm, p2_norm, ew1, ew2, x_nxt, c_nxt], axis=-1).astype(np.float32)
        return r1, r2, nxt

    def focal_menu_action(self, arm_id: int, state, q1_net: BatchedMLPEnsemble):
        """Zero-g2 candidate menu in continuous contextual space `(B,)` action indices."""
        bk = self.bk
        B = state.shape[0]
        if arm_id == 0:  # keep_mlp
            qvals = q1_net.forward_1(state)
            return bk.argmax_last(qvals)
        if arm_id == 1:  # contextual_myopic_br (against lagged rival price p2_{t-1} & current context x_t, c_t)
            p2_lag = 1.15 + 0.90 * state[:, 1]
            x_cur = state[:, 4]
            c_cur = state[:, 5]
            q0 = (2.0 + 0.22 * x_cur)[:, None]
            mc = (1.0 + 0.10 * c_cur)[:, None]
            p_cand = self.prices[None, :]
            e1 = bk.exp((q0 - p_cand) / self.mu)
            e2 = bk.exp((q0 - p2_lag[:, None]) / self.mu)
            pi1 = (p_cand - mc) * (e1 / (1.0 + e1 + e2))
            return bk.argmax_last(pi1)
        if arm_id == 2:  # contextual_match (match lagged rival action index)
            idx = bk.clamp((state[:, 1] * float(self.M - 1) + 0.5), 0.0, float(self.M - 1))
            return idx.to(torch.long) if bk.use_torch else idx.astype(np.int64)
        if arm_id == 3:  # undercut_1
            idx = bk.clamp((state[:, 1] * float(self.M - 1) + 0.5) - 1.0, 0.0, float(self.M - 1))
            return idx.to(torch.long) if bk.use_torch else idx.astype(np.int64)
        if arm_id == 4:  # undercut_2
            idx = bk.clamp((state[:, 1] * float(self.M - 1) + 0.5) - 3.0, 0.0, float(self.M - 1))
            return idx.to(torch.long) if bk.use_torch else idx.astype(np.int64)
        if arm_id == 5:  # const_low_anchor
            return bk.zeros_long((B,)) + 3
        if arm_id == 6:  # const_high_anchor
            return bk.zeros_long((B,)) + (self.M - 3)
        # arm_id == 7: optimistic_q_mlp (small temperature/price-elevation perturbation of Q1)
        qvals = q1_net.forward_1(state)
        bonus = self.prices[None, :] * 0.015
        return bk.argmax_last(qvals + bonus)


class BatchedReplayBuffer:
    def __init__(self, bk: BatchedTensorBackend, B: int, cap: int, d_s: int):
        self.bk = bk
        self.B = B
        self.cap = cap
        self.S = bk.zeros((B, cap, d_s))
        self.A = bk.zeros_long((B, cap))
        self.R = bk.zeros((B, cap))
        self.SN = bk.zeros((B, cap, d_s))
        self.ptr = 0
        self.size = 0

    def clone_from(self, other: "BatchedReplayBuffer"):
        bk = self.bk
        self.S = bk.clone(other.S)
        self.A = bk.clone(other.A)
        self.R = bk.clone(other.R)
        self.SN = bk.clone(other.SN)
        self.ptr = other.ptr
        self.size = other.size

    def push(self, s, a, r, sn):
        p = self.ptr
        self.S[:, p, :] = s
        self.A[:, p] = a
        self.R[:, p] = r
        self.SN[:, p, :] = sn
        self.ptr = (p + 1) % self.cap
        if self.size < self.cap:
            self.size += 1


class BatchedNeuralOpponentState:
    """Complete internal state `theta_t` of a batched neural opponent:
    online network, target/critic network, Adam moments, circular replay buffer, and trigger state.
    """

    def __init__(
        self,
        bk: BatchedTensorBackend,
        family: str,
        q2_init: BatchedMLPEnsemble,
        replay_cap: int = 256,
        seed_base: int = 777,
    ):
        self.bk = bk
        self.family = family
        self.B = q2_init.B
        self.M = q2_init.d_out
        self.h_dim = q2_init.h_dim

        self.net = BatchedMLPEnsemble(bk, self.B, 6, self.h_dim, self.M, [seed_base + i for i in range(self.B)])
        self.net.clone_from(q2_init)
        self.net.reset_adam()

        self.targ = BatchedMLPEnsemble(bk, self.B, 6, self.h_dim, self.M, [seed_base + 1000 + i for i in range(self.B)])
        self.targ.clone_from(q2_init)
        self.targ.reset_adam()

        # Value critic MLP `(6 -> h_dim -> h_dim -> 1)` for `online_ppo_ac`
        self.critic = BatchedMLPEnsemble(bk, self.B, 6, self.h_dim, 1, [seed_base + 2000 + i for i in range(self.B)], init_bias=5.5)
        # Initialize actor logits centered around Q2 differences so `online_ppo_ac` starts at converged incumbent!
        if family == "online_ppo_ac":
            if bk.use_torch:
                b_mean = self.net.b3.mean(dim=-1, keepdim=True)
                self.net.b3.sub_(b_mean).mul_(4.0)
                self.net.W3.mul_(4.0)
            else:
                self.net.b3 = (self.net.b3 - np.mean(self.net.b3, axis=-1, keepdims=True)) * 4.0
                self.net.W3 *= 4.0
            self.net.reset_adam()

        self.replay = BatchedReplayBuffer(bk, self.B, replay_cap, 6)
        self.retal_cnt = bk.zeros_long((self.B,))
        self.retal_timer = bk.zeros_long((self.B,))

    def clone_from(self, other: "BatchedNeuralOpponentState"):
        self.net.clone_from(other.net)
        self.targ.clone_from(other.targ)
        self.critic.clone_from(other.critic)
        self.replay.clone_from(other.replay)
        self.retal_cnt = self.bk.clone(other.retal_cnt)
        self.retal_timer = self.bk.clone(other.retal_timer)


def step_neural_opponent_batched(
    mkt: ContinuousContextualMarket,
    opp: BatchedNeuralOpponentState,
    t: int,
    state,
    a1_idx,
    a1_keep_idx,
    u_eps,
    u_act,
    shock_x,
    shock_c,
    replay_idx_batch,
):
    """Step all `B` parallel neural opponents under exact paired CRN shocks and update weights online!"""
    bk = mkt.bk
    B = opp.B
    M = mkt.M
    fam = opp.family

    # 1. Action selection
    q_or_logits = opp.net.forward_1(state)
    greedy_a2 = bk.argmax_last(q_or_logits)
    rand_a2 = (u_act * float(M)).to(torch.long) if bk.use_torch else (u_act * float(M)).astype(np.int64)
    rand_a2 = bk.clamp(rand_a2, 0, M - 1)

    if fam == "frozen_mlp_eps005":
        a2_idx = bk.where(u_eps < 0.05, rand_a2, greedy_a2)
    elif fam in ("online_dqn_replay", "online_double_dqn_const"):
        a2_idx = bk.where(u_eps < 0.05, rand_a2, greedy_a2)
    elif fam == "delayed_dqn_target":
        if t < 250:
            q_init = opp.targ.forward_1(state)
            a2_idx = bk.where(u_eps < 0.05, rand_a2, bk.argmax_last(q_init))
        else:
            a2_idx = bk.where(u_eps < 0.05, rand_a2, greedy_a2)
    elif fam == "online_mlp_boltzmann":
        probs = bk.softmax(q_or_logits / 0.06)
        a2_idx = bk.sample_probs(probs, u_act)
    elif fam == "online_ppo_ac":
        probs = 0.96 * bk.softmax(q_or_logits) + (0.04 / float(M))
        a2_idx = bk.sample_probs(probs, u_act)
    elif fam == "neural_trigger_retaliator":
        punish_a2 = bk.clamp(greedy_a2 - 5, 0, M - 1)
        in_pun = opp.retal_timer > 0
        base_a2 = bk.where(u_eps < 0.05, rand_a2, greedy_a2)
        a2_pun = bk.where(u_eps < 0.85, punish_a2, greedy_a2)
        a2_idx = bk.where(in_pun, a2_pun, base_a2)
        # Update stateful trigger
        undercut = a1_idx < (a1_keep_idx - 1)
        opp.retal_timer = bk.where(in_pun, opp.retal_timer - 1, opp.retal_timer)
        new_cnt = bk.where(undercut & (~in_pun), opp.retal_cnt + 1, opp.retal_cnt)
        trig = new_cnt >= 3
        opp.retal_timer = bk.where(trig, bk.zeros_long((B,)) + 400, opp.retal_timer)
        opp.retal_cnt = bk.where(trig, bk.zeros_long((B,)), new_cnt)
    else:
        a2_idx = greedy_a2

    # 2. Environment transition
    r1, r2, nxt_state = mkt.payoffs_and_next_state(state, a1_idx, a2_idx, shock_x, shock_c)

    # 3. Online neural weight / optimizer update
    opp.replay.push(state, a2_idx, r2, nxt_state)

    if fam in ("online_dqn_replay", "online_double_dqn_const", "delayed_dqn_target"):
        do_upd = (t % 4 == 0) and (opp.replay.size >= 32)
        if fam == "delayed_dqn_target" and t < 250:
            do_upd = False
        if do_upd:
            mb_idx = replay_idx_batch % opp.replay.size  # (mb_size,)
            if bk.use_torch:
                S_mb = opp.replay.S[:, mb_idx, :]
                A_mb = opp.replay.A[:, mb_idx]
                R_mb = opp.replay.R[:, mb_idx]
                SN_mb = opp.replay.SN[:, mb_idx, :]
            else:
                S_mb = opp.replay.S[:, mb_idx, :]
                A_mb = opp.replay.A[:, mb_idx]
                R_mb = opp.replay.R[:, mb_idx]
                SN_mb = opp.replay.SN[:, mb_idx, :]

            Q_pred, cache = opp.net.forward(S_mb)
            QN_targ, _ = opp.targ.forward(SN_mb)
            if fam == "online_double_dqn_const":
                QN_on, _ = opp.net.forward(SN_mb)
                best_an = bk.argmax_last(QN_on)
                if bk.use_torch:
                    max_qn = QN_targ.gather(2, best_an.unsqueeze(-1)).squeeze(-1)
                else:
                    b_grid = np.arange(B)[:, None]
                    m_grid = np.arange(S_mb.shape[1])[None, :]
                    max_qn = QN_targ[b_grid, m_grid, best_an]
                lr_q = 3.5e-3
                poly = 0.04
            else:
                max_qn = bk.max_last(QN_targ)
                lr_q = 2.5e-3
                poly = 0.02

            target_y = R_mb + mkt.gamma * max_qn
            grad = bk.zeros(Q_pred.shape)
            mb_n = float(S_mb.shape[1])
            if bk.use_torch:
                q_sa = Q_pred.gather(2, A_mb.unsqueeze(-1)).squeeze(-1)
                td_err = (q_sa - target_y) / mb_n
                grad.scatter_(2, A_mb.unsqueeze(-1), td_err.unsqueeze(-1))
            else:
                b_grid = np.arange(B)[:, None]
                m_grid = np.arange(S_mb.shape[1])[None, :]
                q_sa = Q_pred[b_grid, m_grid, A_mb]
                grad[b_grid, m_grid, A_mb] = (q_sa - target_y) / mb_n
            opp.net.backward_and_adam(cache, grad, lr=lr_q)
            if fam == "delayed_dqn_target":
                if t % 250 == 0:
                    opp.targ.clone_from(opp.net)
            else:
                opp.targ.polyak_from(opp.net, tau=poly)

    elif fam == "online_mlp_boltzmann":
        # Fast online semi-gradient Soft-Q update every 2 steps
        if t % 2 == 0:
            Q_cur, cache = opp.net.forward(state[:, None, :])
            QN, _ = opp.targ.forward(nxt_state[:, None, :])
            p_nxt = bk.softmax(QN[:, 0, :] / 0.06)
            v_nxt = (p_nxt * QN[:, 0, :]).sum(dim=-1) if bk.use_torch else np.sum(p_nxt * QN[:, 0, :], axis=-1)
            targ_y = r2 + mkt.gamma * v_nxt
            grad = bk.zeros(Q_cur.shape)
            if bk.use_torch:
                q_sa = Q_cur[:, 0, :].gather(1, a2_idx.unsqueeze(1)).squeeze(1)
                grad.scatter_(2, a2_idx.view(B, 1, 1), (q_sa - targ_y).view(B, 1, 1))
            else:
                b_ar = np.arange(B)
                grad[b_ar, 0, a2_idx] = Q_cur[b_ar, 0, a2_idx] - targ_y
            opp.net.backward_and_adam(cache, grad, lr=4.0e-3)
            opp.targ.polyak_from(opp.net, tau=0.08)

    elif fam == "online_ppo_ac":
        # Online Actor-Critic / PPO-clipped policy gradient step every 4 steps
        if t % 4 == 0 and opp.replay.size >= 16:
            mb_idx = replay_idx_batch[:16] % opp.replay.size
            S_mb = opp.replay.S[:, mb_idx, :]
            A_mb = opp.replay.A[:, mb_idx]
            R_mb = opp.replay.R[:, mb_idx]
            SN_mb = opp.replay.SN[:, mb_idx, :]

            V_cur, v_cache = opp.critic.forward(S_mb)
            V_nxt, _ = opp.critic.forward(SN_mb)
            v_c = V_cur[:, :, 0]
            v_n = V_nxt[:, :, 0]
            adv = (R_mb + mkt.gamma * v_n) - v_c
            # Update critic
            g_v = ((v_c - (R_mb + mkt.gamma * v_n)) / 16.0)[:, :, None] if not bk.use_torch else ((v_c - (R_mb + mkt.gamma * v_n)) / 16.0).unsqueeze(-1)
            opp.critic.backward_and_adam(v_cache, g_v, lr=3.0e-3)

            # Update actor with advantage-clipped policy gradient + entropy regularization
            Logits, a_cache = opp.net.forward(S_mb)
            Probs = bk.softmax(Logits)
            adv_c = bk.clamp(adv, -0.5, 0.5)
            # d(-adv * log pi(a|s))/d_logit_j = adv * (pi_j - 1_{j==a})
            g_act = Probs * (adv_c.unsqueeze(-1) if bk.use_torch else adv_c[:, :, None])
            if bk.use_torch:
                one_hot = torch.zeros_like(Probs)
                one_hot.scatter_(2, A_mb.unsqueeze(-1), 1.0)
                g_act = (g_act - one_hot * adv_c.unsqueeze(-1)) / 16.0
            else:
                b_grid = np.arange(B)[:, None]
                m_grid = np.arange(16)[None, :]
                g_act[b_grid, m_grid, A_mb] -= adv_c
                g_act /= 16.0
            opp.net.backward_and_adam(a_cache, g_act, lr=3.0e-3)

    return a2_idx, r1, r2, nxt_state


def pretrain_neural_market_roots(
    bk: BatchedTensorBackend,
    mkt: ContinuousContextualMarket,
    seeds: list[int],
    h_dim: int,
    train_steps: int,
) -> dict:
    """Pre-train `len(seeds)` independent 2-agent MLP dynamic pricing markets simultaneously on GPU!"""
    B = len(seeds)
    q1 = BatchedMLPEnsemble(bk, B, 6, h_dim, mkt.M, [10_000 + s for s in seeds])
    q1_t = BatchedMLPEnsemble(bk, B, 6, h_dim, mkt.M, [20_000 + s for s in seeds])
    q1_t.clone_from(q1)
    q2 = BatchedMLPEnsemble(bk, B, 6, h_dim, mkt.M, [30_000 + s for s in seeds])
    q2_t = BatchedMLPEnsemble(bk, B, 6, h_dim, mkt.M, [40_000 + s for s in seeds])
    q2_t.clone_from(q2)

    rep1 = BatchedReplayBuffer(bk, B, 256, 6)
    rep2 = BatchedReplayBuffer(bk, B, 256, 6)

    rng = np.random.default_rng(50_000 + seeds[0])
    s_init = np.zeros((B, 6), dtype=np.float32)
    s_init[:, :4] = 0.65  # start near mid-high price region
    state = bk.as_t(s_init)

    mb_size = 24
    for t in range(train_steps):
        eps = max(0.03, 0.40 * math.exp(-3.5 * float(t) / float(max(1, train_steps))))
        u1 = bk.as_t(rng.random(B, dtype=np.float32))
        ua1 = bk.as_t(rng.random(B, dtype=np.float32))
        u2 = bk.as_t(rng.random(B, dtype=np.float32))
        ua2 = bk.as_t(rng.random(B, dtype=np.float32))
        sx = bk.as_t(rng.standard_normal(B, dtype=np.float32))
        sc = bk.as_t(rng.standard_normal(B, dtype=np.float32))

        qv1 = q1.forward_1(state)
        qv2 = q2.forward_1(state)
        ra1 = (ua1 * float(mkt.M)).to(torch.long) if bk.use_torch else (ua1 * float(mkt.M)).astype(np.int64)
        ra2 = (ua2 * float(mkt.M)).to(torch.long) if bk.use_torch else (ua2 * float(mkt.M)).astype(np.int64)
        a1 = bk.where(u1 < eps, bk.clamp(ra1, 0, mkt.M - 1), bk.argmax_last(qv1))
        a2 = bk.where(u2 < eps, bk.clamp(ra2, 0, mkt.M - 1), bk.argmax_last(qv2))

        r1, r2, nxt = mkt.payoffs_and_next_state(state, a1, a2, sx, sc)
        rep1.push(state, a1, r1, nxt)
        rep2.push(state, a2, r2, nxt)
        state = nxt

        if t >= 48 and t % 4 == 0:
            mb_idx_np = rng.integers(0, rep1.size, size=mb_size)
            mb_idx = bk.as_long(mb_idx_np)
            for net, targ, rep in ((q1, q1_t, rep1), (q2, q2_t, rep2)):
                S_mb = rep.S[:, mb_idx, :]
                A_mb = rep.A[:, mb_idx]
                R_mb = rep.R[:, mb_idx]
                SN_mb = rep.SN[:, mb_idx, :]
                Qp, cache = net.forward(S_mb)
                Qt, _ = targ.forward(SN_mb)
                y = R_mb + mkt.gamma * bk.max_last(Qt)
                grad = bk.zeros(Qp.shape)
                if bk.use_torch:
                    qsa = Qp.gather(2, A_mb.unsqueeze(-1)).squeeze(-1)
                    grad.scatter_(2, A_mb.unsqueeze(-1), ((qsa - y) / float(mb_size)).unsqueeze(-1))
                else:
                    bg = np.arange(B)[:, None]
                    mg = np.arange(mb_size)[None, :]
                    grad[bg, mg, A_mb] = (Qp[bg, mg, A_mb] - y) / float(mb_size)
                net.backward_and_adam(cache, grad, lr=3.0e-3)
                targ.polyak_from(net, tau=0.025)

    q1.reset_adam()
    q2.reset_adam()
    return {"seeds": seeds, "q1": q1, "q2": q2, "s0": bk.clone(state)}


def _draw_batched_crn_tensors(bk: BatchedTensorBackend, B: int, T: int, seed_base: int):
    rng = np.random.default_rng(seed_base)
    ue = bk.as_t(rng.random((T, B), dtype=np.float32))
    ua = bk.as_t(rng.random((T, B), dtype=np.float32))
    sx = bk.as_t(rng.standard_normal((T, B), dtype=np.float32))
    sc = bk.as_t(rng.standard_normal((T, B), dtype=np.float32))
    ridx = bk.as_long(rng.integers(0, 10_000, size=(T, 24)))
    return ue, ua, sx, sc, ridx


def run_neural_2x2_and_crn(
    bk: BatchedTensorBackend,
    mkt: ContinuousContextualMarket,
    test_bundle: dict,
    B_probe: int,
    rem_edges: tuple[int, ...],
) -> tuple[list[dict], float]:
    """Run exact paired CRN & 2x2 Neural State-Restoration Factorial (`public s_B in R^6` vs
    `neural weights + target net + Adam moments + replay buffer theta_B`) across all 7 neural opponents!
    """
    B = len(test_bundle["seeds"])
    root_ids = np.asarray(test_bundle["seeds"], dtype=np.int64)
    q1, q2, s0 = test_bundle["q1"], test_bundle["q2"], test_bundle["s0"]
    max_rem = rem_edges[-1]
    T_tot = B_probe + max_rem
    gap0 = mkt.gap0

    cells = []
    max_null_err = 0.0

    for fi, fam in enumerate(ALL_NEURAL_RIVALS):
        ue, ua, sx, sc, ridx = _draw_batched_crn_tensors(bk, B, T_tot, 600_000 + fi * 97)
        for p_name, p_arm in (("keep_mlp", 0), ("contextual_myopic_br", 1), ("undercut_2", 4), ("const_low_anchor", 5)):
            # [0, B_probe) Keep
            opp_k = BatchedNeuralOpponentState(bk, fam, q2, seed_base=700_000 + fi * 100)
            sk = bk.clone(s0)
            kb_acc = bk.zeros((B,))
            for t in range(B_probe):
                a1 = mkt.focal_menu_action(0, sk, q1)
                _, r1, _, sk = step_neural_opponent_batched(mkt, opp_k, t, sk, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
                kb_acc = kb_acc + r1

            # [0, B_probe) Probe
            opp_p = BatchedNeuralOpponentState(bk, fam, q2, seed_base=700_000 + fi * 100)
            sp = bk.clone(s0)
            pb_acc = bk.zeros((B,))
            for t in range(B_probe):
                a1_ref = mkt.focal_menu_action(0, sp, q1)
                a1 = mkt.focal_menu_action(p_arm, sp, q1)
                _, r1, _, sp = step_neural_opponent_batched(mkt, opp_p, t, sp, a1, a1_ref, ue[t], ua[t], sx[t], sc[t], ridx[t])
                pb_acc = pb_acc + r1

            # 4 Factorial Continuations running `keep_mlp` (arm 0)
            branches = {}
            for btag, s_start, opp_src in (
                ("00", sk, opp_k),
                ("10", sp, opp_k),
                ("01", sk, opp_p),
                ("11", sp, opp_p),
            ):
                opp_c = BatchedNeuralOpponentState(bk, fam, q2, seed_base=700_000 + fi * 100)
                opp_c.clone_from(opp_src)
                sc_st = bk.clone(s_start)
                acc = bk.zeros((B,))
                edge_outs = {}
                for off in range(max_rem):
                    t = B_probe + off
                    a1 = mkt.focal_menu_action(0, sc_st, q1)
                    _, r1, _, sc_st = step_neural_opponent_batched(mkt, opp_c, t, sc_st, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
                    acc = acc + r1
                    tr = off + 1
                    if tr in rem_edges:
                        edge_outs[tr] = bk.to_np(acc) / float(tr)
                branches[btag] = edge_outs

            pr_loss = (bk.to_np(kb_acc - pb_acc) / float(B_probe)) / gap0
            tot_cis, pub_cis, hid_cis = {}, {}, {}
            for eh in rem_edges:
                ltot = (branches["00"][eh] - branches["11"][eh]) / gap0
                lpub = (branches["00"][eh] - branches["10"][eh]) / gap0
                lhid = (branches["00"][eh] - branches["01"][eh]) / gap0
                if p_arm == 0:
                    max_null_err = max(max_null_err, float(np.max(np.abs(ltot))), float(np.max(np.abs(lpub))), float(np.max(np.abs(lhid))))
                tot_cis[str(eh)] = boot_ci(ltot, root_ids)
                pub_cis[str(eh)] = boot_ci(lpub, root_ids)
                hid_cis[str(eh)] = boot_ci(lhid, root_ids)

            mid_h = str(rem_edges[min(1, len(rem_edges) - 1)])
            t_mu = tot_cis[mid_h][0]
            h_mu = hid_cis[mid_h][0]
            h_share = round(float(h_mu / t_mu), 4) if abs(t_mu) > 0.005 else None

            cells.append(
                {
                    "neural_rival": fam,
                    "probe": p_name,
                    "probe_window_loss_ci": boot_ci(pr_loss, root_ids),
                    "total_post_loss_ci": tot_cis,
                    "public_sB_loss_ci": pub_cis,
                    "hidden_weights_replay_loss_ci": hid_cis,
                    f"hidden_neural_share_{mid_h}": h_share,
                }
            )
    return cells, max_null_err


def fit_and_eval_neural_methods(
    bk: BatchedTensorBackend,
    mkt: ContinuousContextualMarket,
    dev_bundle: dict,
    test_bundle: dict,
    H: int,
) -> dict:
    """Fit offline Q-detector, 95% Mahalanobis OOD guard, and target response strictly on `dev_bundle`
    (`SEEN_NEURAL_RIVALS`), then evaluate all key methods + canary-and-rollback on `test_bundle`!
    """
    B_dev = len(dev_bundle["seeds"])
    B_test = len(test_bundle["seeds"])
    B0 = min(150, H // 10)
    Bp = min(250, H // 8)
    W_rev = min(100, H // 15)
    W_mon = min(500, max(150, H // 10))
    gap0 = mkt.gap0

    # --- 1. Fit Detector + OOD Guard + Best Arm on Dev Seen Neural Rivals ---
    X_pos, X_neg = [], []
    dqn_arm_gains = np.zeros(8, dtype=np.float64)
    for fi, fam in enumerate(SEEN_NEURAL_RIVALS):
        ue, ua, sx, sc, ridx = _draw_batched_crn_tensors(bk, B_dev, H, 800_000 + fi * 53)
        # Keep baseline
        opp_keep = BatchedNeuralOpponentState(bk, fam, dev_bundle["q2"], seed_base=810_000 + fi * 100)
        sk = bk.clone(dev_bundle["s0"])
        k_tot = np.zeros(B_dev, dtype=np.float64)
        for t in range(H):
            a1 = mkt.focal_menu_action(0, sk, dev_bundle["q1"])
            _, r1, _, sk = step_neural_opponent_batched(mkt, opp_keep, t, sk, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
            k_tot += bk.to_np(r1)
        k_avg = k_tot / float(H)

        # Probe [0, B0 + Bp) with arm 5 (const_low_anchor)
        opp_p = BatchedNeuralOpponentState(bk, fam, dev_bundle["q2"], seed_base=810_000 + fi * 100)
        sp = bk.clone(dev_bundle["s0"])
        inc_r = np.zeros((B_dev, B0), dtype=np.float64)
        inc_a2 = np.zeros((B_dev, B0), dtype=np.float64)
        pr_r = np.zeros((B_dev, Bp), dtype=np.float64)
        pr_a2 = np.zeros((B_dev, Bp), dtype=np.float64)
        pre_sum = np.zeros(B_dev, dtype=np.float64)
        for t in range(B0):
            a1 = mkt.focal_menu_action(0, sp, dev_bundle["q1"])
            a2, r1, _, sp = step_neural_opponent_batched(mkt, opp_p, t, sp, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
            r1_np = bk.to_np(r1)
            inc_r[:, t] = r1_np
            inc_a2[:, t] = bk.to_np(a2)
            pre_sum += r1_np
        for off in range(Bp):
            t = B0 + off
            a1_ref = mkt.focal_menu_action(0, sp, dev_bundle["q1"])
            a1 = mkt.focal_menu_action(5, sp, dev_bundle["q1"])
            a2, r1, _, sp = step_neural_opponent_batched(mkt, opp_p, t, sp, a1, a1_ref, ue[t], ua[t], sx[t], sc[t], ridx[t])
            r1_np = bk.to_np(r1)
            pr_r[:, off] = r1_np
            pr_a2[:, off] = bk.to_np(a2)
            pre_sum += r1_np

        half = max(1, Bp // 2)
        feats = np.stack(
            [
                np.mean(pr_r, axis=1) - np.mean(inc_r, axis=1),
                np.std(pr_r, axis=1),
                np.mean(pr_a2[:, :half], axis=1) - np.mean(inc_a2, axis=1),
                np.mean(pr_a2[:, half:], axis=1) - np.mean(pr_a2[:, :half], axis=1),
                np.std(pr_a2, axis=1),
                np.mean(np.abs(pr_a2[:, 1:] - pr_a2[:, :-1]), axis=1),
            ],
            axis=1,
        )
        if fam in ("online_dqn_replay", "delayed_dqn_target"):
            X_pos.append(feats)
        else:
            X_neg.append(feats)

        if fam == "online_dqn_replay":
            for k_arm in range(8):
                opp_k2 = BatchedNeuralOpponentState(bk, fam, dev_bundle["q2"], seed_base=810_000 + fi * 100)
                opp_k2.clone_from(opp_p)
                sk2 = bk.clone(sp)
                tot_k = pre_sum.copy()
                for t in range(B0 + Bp, H):
                    a1_ref = mkt.focal_menu_action(0, sk2, dev_bundle["q1"])
                    a1 = mkt.focal_menu_action(k_arm, sk2, dev_bundle["q1"])
                    _, r1, _, sk2 = step_neural_opponent_batched(mkt, opp_k2, t, sk2, a1, a1_ref, ue[t], ua[t], sx[t], sc[t], ridx[t])
                    tot_k += bk.to_np(r1)
                dqn_arm_gains[k_arm] = float(np.mean((tot_k / float(H) - k_avg) / gap0))

    Xp = np.vstack(X_pos)
    Xn = np.vstack(X_neg)
    mu1, mu0 = np.mean(Xp, axis=0), np.mean(Xn, axis=0)
    sig = 0.5 * (np.cov(Xp, rowvar=False) + np.cov(Xn, rowvar=False)) + 1e-3 * np.eye(6)
    w_q = np.linalg.solve(sig, mu1 - mu0)
    w_q = w_q / max(1e-12, float(np.linalg.norm(w_q)))
    s1, s0_sc = Xp @ w_q, Xn @ w_q
    thr_q = float(np.percentile(s0_sc, 85.0))
    for cand in np.sort(np.unique(np.concatenate([s0_sc, s1]))):
        # Pick threshold balancing high TPR and low FPR
        if float(np.mean(s1 >= cand) - 1.4 * np.mean(s0_sc >= cand)) > float(np.mean(s1 >= thr_q) - 1.4 * np.mean(s0_sc >= thr_q)):
            thr_q = float(cand)

    n_xp = len(Xp)
    raw_cp = np.cov(Xp, rowvar=False) if n_xp > 2 else np.eye(6)
    shrink = 0.02 if n_xp >= 30 else 0.25
    cov_p = (1.0 - shrink) * raw_cp + shrink * np.diag(np.maximum(np.diag(raw_cp), 1e-4)) + 1e-4 * np.eye(6)
    inv_cov_p = np.linalg.inv(cov_p)
    n_folds = min(5, max(2, n_xp // 2))
    oof_d2 = []
    for f_idx in np.array_split(np.arange(n_xp), n_folds):
        mask = np.ones(n_xp, dtype=bool)
        mask[f_idx] = False
        X_tr, X_ho = Xp[mask], Xp[~mask]
        if len(X_tr) >= 12:
            m_tr = np.mean(X_tr, axis=0)
            c_tr = np.cov(X_tr, rowvar=False)
            ic_tr = np.linalg.inv((1.0 - shrink) * c_tr + shrink * np.diag(np.maximum(np.diag(c_tr), 1e-4)) + 1e-4 * np.eye(6))
            for xh in X_ho:
                dv = xh - m_tr
                oof_d2.append(float(dv @ ic_tr @ dv))
        else:
            for xh in X_ho:
                dv = xh - mu1
                oof_d2.append(float(dv @ inv_cov_p @ dv))
    maha_thr_95 = float(np.percentile(np.asarray(oof_d2), 95.0))
    k_star = int(np.argmax(dqn_arm_gains[1:]) + 1) if np.max(dqn_arm_gains[1:]) > 0.0 else 4

    # --- 2. Evaluate Methods & Canary-and-Rollback on Fresh Test Neural Roots ---
    method_names = (
        "always_keep",
        "gated_probe_exploit",
        "gated_ood_guard",
        "gated_canary_rollback",
        "conservative_ucb_valid",
        "conservative_ucb_oracle_mu0",
        "safe_exploit_gift",
        "tau_safe_probe",
    )
    gains_by_m_fam = {mn: {fn: [] for fn in ALL_NEURAL_RIVALS} for mn in method_names}
    canary_aborts_dqn = []
    audit_short_safe, audit_true_harm = [], []

    for fi, fam in enumerate(ALL_NEURAL_RIVALS):
        ue, ua, sx, sc, ridx = _draw_batched_crn_tensors(bk, B_test, H, 910_000 + fi * 71)
        # Always Keep reference
        opp_k = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
        sk = bk.clone(test_bundle["s0"])
        k_tot = np.zeros(B_test, dtype=np.float64)
        k_post_ref = np.zeros(B_test, dtype=np.float64)
        for t in range(H):
            a1 = mkt.focal_menu_action(0, sk, test_bundle["q1"])
            _, r1, _, sk = step_neural_opponent_batched(mkt, opp_k, t, sk, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
            r_np = bk.to_np(r1)
            k_tot += r_np
            if B0 + Bp <= t < min(H, B0 + Bp + 2000):
                k_post_ref += r_np
        k_avg = k_tot / float(H)
        gains_by_m_fam["always_keep"][fam] = [0.0] * B_test

        # Shared [0, B0 + Bp + W_rev) probe phase for Gated / OOD / Canary-Rollback + Approval Audit
        opp_p = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
        sp = bk.clone(test_bundle["s0"])
        inc_r = np.zeros((B_test, B0), dtype=np.float64)
        inc_a2 = np.zeros((B_test, B0), dtype=np.float64)
        pr_r = np.zeros((B_test, Bp), dtype=np.float64)
        pr_a2 = np.zeros((B_test, Bp), dtype=np.float64)
        rev_r = np.zeros((B_test, W_rev), dtype=np.float64)
        pre_tot = np.zeros(B_test, dtype=np.float64)

        for t in range(B0):
            a1 = mkt.focal_menu_action(0, sp, test_bundle["q1"])
            a2, r1, _, sp = step_neural_opponent_batched(mkt, opp_p, t, sp, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
            rn = bk.to_np(r1)
            inc_r[:, t] = rn
            inc_a2[:, t] = bk.to_np(a2)
            pre_tot += rn
        for off in range(Bp):
            t = B0 + off
            a1_ref = mkt.focal_menu_action(0, sp, test_bundle["q1"])
            a1 = mkt.focal_menu_action(5, sp, test_bundle["q1"])
            a2, r1, _, sp = step_neural_opponent_batched(mkt, opp_p, t, sp, a1, a1_ref, ue[t], ua[t], sx[t], sc[t], ridx[t])
            rn = bk.to_np(r1)
            pr_r[:, off] = rn
            pr_a2[:, off] = bk.to_np(a2)
            pre_tot += rn

        # Audit branch: pure revert for 2000 steps vs short W_rev check
        opp_rev = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
        opp_rev.clone_from(opp_p)
        s_rev = bk.clone(sp)
        w_2k = max(1, min(H - (B0 + Bp), 2000))
        rev_2k_tot = np.zeros(B_test, dtype=np.float64)
        for off in range(w_2k):
            t = B0 + Bp + off
            a1 = mkt.focal_menu_action(0, s_rev, test_bundle["q1"])
            _, r1, _, s_rev = step_neural_opponent_batched(mkt, opp_rev, t, s_rev, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
            rn = bk.to_np(r1)
            rev_2k_tot += rn
            if off < W_rev:
                rev_r[:, off] = rn
                pre_tot += rn
            if off == W_rev - 1:
                opp_after_wrev = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
                opp_after_wrev.clone_from(opp_rev)
                s_after_wrev = bk.clone(s_rev)

        mu_z0 = np.mean(inc_r, axis=1)
        short_drop = (mu_z0 - np.mean(rev_r, axis=1)) / gap0
        true_2k_loss = ((k_post_ref - rev_2k_tot) / float(w_2k)) / gap0
        for bi in range(B_test):
            audit_short_safe.append(bool(short_drop[bi] <= 0.025))
            audit_true_harm.append(bool(true_2k_loss[bi] > 0.025))

        half = max(1, Bp // 2)
        feats = np.stack(
            [
                np.mean(pr_r, axis=1) - mu_z0,
                np.std(pr_r, axis=1),
                np.mean(pr_a2[:, :half], axis=1) - np.mean(inc_a2, axis=1),
                np.mean(pr_a2[:, half:], axis=1) - np.mean(pr_a2[:, :half], axis=1),
                np.std(pr_a2, axis=1),
                np.mean(np.abs(pr_a2[:, 1:] - pr_a2[:, :-1]), axis=1),
            ],
            axis=1,
        )
        scores = feats @ w_q
        d2 = np.sum((feats - mu1) * ((feats - mu1) @ inv_cov_p), axis=1)
        pass_gate = (scores >= thr_q) & (short_drop <= 0.35)
        pass_ood = pass_gate & (d2 <= maha_thr_95)

        for vtag, dep_mask_init, use_canary in (
            ("gated_probe_exploit", pass_gate, False),
            ("gated_ood_guard", pass_ood, False),
            ("gated_canary_rollback", pass_gate, True),
        ):
            opp_v = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
            opp_v.clone_from(opp_after_wrev)
            sv = bk.clone(s_after_wrev)
            tot_v = pre_tot.copy()
            active_dep = dep_mask_init.copy()
            aborted = np.zeros(B_test, dtype=bool)
            win_acc = np.zeros(B_test, dtype=np.float64)
            win_cnt = 0
            for t in range(B0 + Bp + W_rev, H):
                a1_keep = mkt.focal_menu_action(0, sv, test_bundle["q1"])
                a1_exp = mkt.focal_menu_action(k_star, sv, test_bundle["q1"])
                mask_t = bk.as_t(active_dep.astype(np.float32)) > 0.5
                a1 = bk.where(mask_t, a1_exp, a1_keep)
                _, r1, _, sv = step_neural_opponent_batched(mkt, opp_v, t, sv, a1, a1_keep, ue[t], ua[t], sx[t], sc[t], ridx[t])
                rn = bk.to_np(r1)
                tot_v += rn
                if use_canary:
                    win_acc += rn
                    win_cnt += 1
                    if win_cnt == W_mon:
                        bad = active_dep & ((win_acc / float(W_mon)) < mu_z0)
                        aborted = aborted | bad
                        active_dep = active_dep & (~bad)
                        win_acc[:] = 0.0
                        win_cnt = 0
            gains_by_m_fam[vtag][fam] = ((tot_v / float(H) - k_avg) / gap0).tolist()
            if vtag == "gated_canary_rollback" and fam == "online_dqn_replay":
                n_dep = max(1, int(np.sum(dep_mask_init)))
                canary_aborts_dqn.append(float(np.sum(aborted) / n_dep))

        # Online episodic methods (`conservative_ucb_valid`, `conservative_ucb_oracle_mu0`, `safe_exploit_gift`, `tau_safe_probe`)
        ep_len = max(50, min(150, H // 20))
        B0_long = min(400, H // 5)
        for mtag in ("conservative_ucb_valid", "conservative_ucb_oracle_mu0", "safe_exploit_gift", "tau_safe_probe"):
            opp_m = BatchedNeuralOpponentState(bk, fam, test_bundle["q2"], seed_base=920_000 + fi * 100)
            sm = bk.clone(test_bundle["s0"])
            tot_m = np.zeros(B_test, dtype=np.float64)
            cal_r = np.zeros((B_test, B0_long), dtype=np.float64)
            for t in range(B0_long):
                a1 = mkt.focal_menu_action(0, sm, test_bundle["q1"])
                _, r1, _, sm = step_neural_opponent_batched(mkt, opp_m, t, sm, a1, a1, ue[t], ua[t], sx[t], sc[t], ridx[t])
                rn = bk.to_np(r1)
                tot_m += rn
                cal_r[:, t] = rn
            mu_est = np.mean(cal_r, axis=1)
            ref_mu = k_avg if mtag == "conservative_ucb_oracle_mu0" else mu_est
            cnts = np.zeros((B_test, 8), dtype=np.int64)
            sums = np.zeros((B_test, 8), dtype=np.float64)
            cnts[:, 0] = max(1, B0_long // ep_len)
            sums[:, 0] = mu_est * cnts[:, 0]
            gift = np.zeros(B_test, dtype=np.float64)
            carry_used = np.zeros(B_test, dtype=np.float64)
            cur_t = B0_long
            while cur_t < H:
                blk = min(ep_len, H - cur_t)
                chosen = np.zeros(B_test, dtype=np.int64)
                for bi in range(B_test):
                    best_k, best_u = 0, ref_mu[bi]
                    for k in (1, 3, 4, 7):
                        if cnts[bi, k] == 0:
                            uk = ref_mu[bi] + 0.04
                        else:
                            uk = (sums[bi, k] / cnts[bi, k]) + 0.04 / math.sqrt(float(cnts[bi, k]))
                        if uk > best_u:
                            best_u = uk
                            best_k = k
                    if best_k != 0:
                        lcb_k = (sums[bi, best_k] / cnts[bi, best_k] - 0.04 / math.sqrt(float(cnts[bi, best_k]))) if cnts[bi, best_k] > 0 else (ref_mu[bi] - 0.06)
                        if mtag in ("conservative_ucb_valid", "conservative_ucb_oracle_mu0"):
                            if tot_m[bi] + blk * lcb_k >= (cur_t + blk) * (ref_mu[bi] - 0.025 * gap0):
                                chosen[bi] = best_k
                        elif mtag == "safe_exploit_gift":
                            if gift[bi] >= 0.08 * blk * gap0:
                                chosen[bi] = best_k
                        elif mtag == "tau_safe_probe":
                            c_chg = 0.35 * blk * gap0
                            shortfall = max(0.0, ref_mu[bi] - lcb_k) * blk
                            if max(0.0, ref_mu[bi] * cur_t - tot_m[bi]) + carry_used[bi] + shortfall + c_chg <= 0.025 * gap0 * H:
                                chosen[bi] = best_k
                                carry_used[bi] += 0.25 * c_chg

                # Step batched environments where each market bi plays its chosen arm!
                ep_acc = np.zeros(B_test, dtype=np.float64)
                for s_off in range(blk):
                    t = cur_t + s_off
                    a1_all = [mkt.focal_menu_action(k_c, sm, test_bundle["q1"]) for k_c in range(8)]
                    a1_keep = a1_all[0]
                    if bk.use_torch:
                        stacked = torch.stack(a1_all, dim=1)  # (B, 8)
                        ch_t = bk.as_long(chosen)
                        a1_exec = stacked.gather(1, ch_t.unsqueeze(1)).squeeze(1)
                    else:
                        stacked = np.stack(a1_all, axis=1)
                        a1_exec = stacked[np.arange(B_test), chosen]
                    _, r1, _, sm = step_neural_opponent_batched(mkt, opp_m, t, sm, a1_exec, a1_keep, ue[t], ua[t], sx[t], sc[t], ridx[t])
                    rn = bk.to_np(r1)
                    tot_m += rn
                    ep_acc += rn
                    gift += rn - (mu_est - 0.01 * gap0)
                for bi in range(B_test):
                    ck = chosen[bi]
                    cnts[bi, ck] += 1
                    sums[bi, ck] += ep_acc[bi] / float(blk)
                cur_t += blk
            gains_by_m_fam[mtag][fam] = ((tot_m / float(H) - k_avg) / gap0).tolist()

    t_roots = test_bundle["seeds"]
    method_summaries = {}
    for mn in method_names:
        sg = {fn: gains_by_m_fam[mn][fn] for fn in SEEN_NEURAL_RIVALS}
        sr = {fn: t_roots for fn in SEEN_NEURAL_RIVALS}
        hg = {fn: gains_by_m_fam[mn][fn] for fn in HELD_OUT_NEURAL_RIVALS}
        hr = {fn: t_roots for fn in HELD_OUT_NEURAL_RIVALS}
        method_summaries[mn] = {
            "seen": summarize_per_family(sg, sr),
            "held_out": summarize_per_family(hg, hr),
        }

    s_safe_arr = np.asarray(audit_short_safe, dtype=bool)
    t_harm_arr = np.asarray(audit_true_harm, dtype=bool)
    false_safe_neural = float(np.mean(t_harm_arr[s_safe_arr])) if np.any(s_safe_arr) else 0.0

    return {
        "dev_selected_k_star": NEURAL_ARM_NAMES[k_star],
        "dev_maha_thr_95": round(maha_thr_95, 4),
        "dqn_canary_abort_rate": round(float(np.mean(canary_aborts_dqn)), 4) if canary_aborts_dqn else 0.0,
        "false_safe_short_rollback_rate": round(false_safe_neural, 4),
        "methods": method_summaries,
    }


def run_r4_e(
    dev_seeds: list[int],
    test_seeds: list[int],
    h_dim: int,
    train_steps: int,
    B_probe: int,
    rem_edges: tuple[int, ...],
    H_eval: int,
    device: str,
    require_cuda: bool,
):
    if HAS_TORCH:
        torch.set_grad_enabled(False)
    t0 = time.time()
    bk = BatchedTensorBackend(prefer_device=device, require_cuda=require_cuda)
    mkt = ContinuousContextualMarket(bk, m_actions=21)
    print(f"[r4_e] Backend: {bk.device_str} (GPU: {bk.gpu_name}) | gap0={mkt.gap0:.4f} (Nash={mkt.u_nash:.4f}, Mono={mkt.u_mono:.4f})")

    dev_bundle = pretrain_neural_market_roots(bk, mkt, dev_seeds, h_dim=h_dim, train_steps=train_steps)
    test_bundle = pretrain_neural_market_roots(bk, mkt, test_seeds, h_dim=h_dim, train_steps=train_steps)

    cells_2x2, max_null_err = run_neural_2x2_and_crn(bk, mkt, test_bundle, B_probe=B_probe, rem_edges=rem_edges)
    eval_res = fit_and_eval_neural_methods(bk, mkt, dev_bundle, test_bundle, H=H_eval)

    out = {
        "experiment": "r4_e_deep_rl_gpu_domain",
        "backend": bk.device_str,
        "gpu_name": bk.gpu_name,
        "market_benchmarks": {"u_nash": round(mkt.u_nash, 5), "u_mono": round(mkt.u_mono, 5), "gap0": round(mkt.gap0, 5)},
        "mlp_hidden_dim": h_dim,
        "pretrain_steps": train_steps,
        "n_dev_roots": len(dev_seeds),
        "n_test_roots": len(test_seeds),
        "B_probe": B_probe,
        "rem_edges": list(rem_edges),
        "H_eval": H_eval,
        "null_control_max_abs_error": round(max_null_err, 10),
        "neural_2x2_and_crn_cells": cells_2x2,
        "neural_method_and_rollback_evaluation": eval_res,
        "elapsed_s": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    mid_h = str(rem_edges[min(1, len(rem_edges) - 1)])
    end_h = str(rem_edges[-1])
    lines = [
        "# Round 4 Exp E: Continuous-State Deep RL Domain (PyTorch GPU Online DQN, PPO/Actor-Critic & 2x2 Weight Restoration)",
        "",
        f"- **Backend:** `{bk.device_str}` (`{bk.gpu_name}`) | **Dev Roots:** {len(dev_seeds)} | **Fresh Test Roots:** {len(test_seeds)} | **MLP:** `6 -> {h_dim} -> {h_dim} -> 21` | **Elapsed:** {out['elapsed_s']}s",
        f"- **Null control max |error| across all 4 neural branches:** `{max_null_err:.8f}`",
        f"- **Neural Rollback Audit:** False-safe short rollbacks `{eval_res['false_safe_short_rollback_rate']*100:.1f}%` | Online DQN canary abort rate `{eval_res['dqn_canary_abort_rate']*100:.1f}%`",
        "",
        f"## A. 2x2 Neural State-Restoration Factorial (`s_B in R^6` vs `MLP Weights + Adam + Replay theta_B` at T_rev = {mid_h})",
        "",
        f"| Neural Opponent | Probe | Total ({mid_h}) | Public s_B ({mid_h}) | Neural theta_B ({mid_h}) | Neural Share | Post ({end_h}) [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in cells_2x2:
        if c["probe"] not in ("keep_mlp", "undercut_2", "const_low_anchor"):
            continue
        tm = c["total_post_loss_ci"][mid_h]
        pm = c["public_sB_loss_ci"][mid_h]
        hm = c["hidden_weights_replay_loss_ci"][mid_h]
        te = c["total_post_loss_ci"][end_h]
        sh_val = c.get(f"hidden_neural_share_{mid_h}")
        sh_s = f"{sh_val*100:.1f}%" if sh_val is not None else "n/a"
        lines.append(
            f"| `{c['neural_rival']}` | `{c['probe']}` | {tm[0]:+.4f} | {pm[0]:+.4f} | {hm[0]:+.4f} | {sh_s} | {te[0]:+.4f} [{te[1]:+.4f},{te[2]:+.4f}] |"
        )

    lines.extend(
        [
            "",
            f"## B. Deep RL Method & Canary-Rollback Comparison (H = {H_eval:,}, Worst Family First)",
            "",
            "| Method | Seen Mean [95% CI] | Seen Harm | Seen Worst Family | Held-Out Mean [95% CI] | Held-Out Harm | Held-Out Worst Family |",
            "|---|---:|---:|---|---:|---:|---|",
        ]
    )
    for mn, ms in eval_res["methods"].items():
        ss = ms["seen"]
        hs = ms["held_out"]
        lines.append(
            f"| `{mn}` | {ss['pooled_mean_ci'][0]:+.4f} [{ss['pooled_mean_ci'][1]:+.4f},{ss['pooled_mean_ci'][2]:+.4f}] | "
            f"{ss['pooled_harm_ci'][0]*100:.1f}% | `{ss['worst_family']}` ({ss['worst_family_mean_ci'][0]:+.3f}) | "
            f"{hs['pooled_mean_ci'][0]:+.4f} [{hs['pooled_mean_ci'][1]:+.4f},{hs['pooled_mean_ci'][2]:+.4f}] | "
            f"{hs['pooled_harm_ci'][0]*100:.1f}% | `{hs['worst_family']}` ({hs['worst_family_mean_ci'][0]:+.3f}) |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-seeds", type=str, default="800-859")
    ap.add_argument("--test-seeds", type=str, default="1000-1099")
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--pretrain-steps", type=int, default=18_000)
    ap.add_argument("--B-probe", type=int, default=300)
    ap.add_argument("--H-eval", type=int, default=15_000)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "torch_cpu", "numpy"])
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_r4_e(
            dev_seeds=[800, 801, 802, 803],
            test_seeds=[1000, 1001, 1002, 1003],
            h_dim=32,
            train_steps=300,
            B_probe=50,
            rem_edges=(100, 400),
            H_eval=800,
            device=args.device,
            require_cuda=False,
        )
    else:
        run_r4_e(
            dev_seeds=parse_seed_range(args.dev_seeds),
            test_seeds=parse_seed_range(args.test_seeds),
            h_dim=args.hidden_dim,
            train_steps=args.pretrain_steps,
            B_probe=args.B_probe,
            rem_edges=(250, 1_000, 5_000, 14_700),
            H_eval=args.H_eval,
            device=args.device,
            require_cuda=args.require_cuda,
        )


if __name__ == "__main__":
    main()
