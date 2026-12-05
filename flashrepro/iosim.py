"""Instrumented two-level memory model for checking the IO-complexity analysis.

The paper's Theorem 2 is a statement about the number of elements moved
between HBM (large, slow) and SRAM (size M, fast). A Python implementation
cannot measure that on real hardware, so we *execute* the algorithms against
an `HBM` object that counts every element read and written, while enforcing
that the working set held "on chip" is tracked. The outputs are checked
against the float64 reference, so the counts belong to correct executions.

Element counts are reported; bytes = elements x bytes-per-element.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class HBM:
    arrays: dict = field(default_factory=dict)
    reads: int = 0
    writes: int = 0

    def alloc(self, name, tensor, count_write: bool = False):
        self.arrays[name] = tensor.clone()
        if count_write:
            self.writes += tensor.numel()

    def read(self, name, *idx):
        t = self.arrays[name][idx] if idx else self.arrays[name]
        self.reads += t.numel()
        return t.clone()

    def write(self, name, value, *idx):
        if idx:
            self.arrays[name][idx] = value
        else:
            self.arrays[name] = value.clone()
        self.writes += value.numel()

    @property
    def total(self):
        return self.reads + self.writes


class SRAM:
    """Tracks the peak number of elements simultaneously resident on chip."""

    def __init__(self, capacity: int | None):
        self.capacity, self.live, self.peak = capacity, 0, 0

    def hold(self, n):
        self.live += n
        self.peak = max(self.peak, self.live)

    def free(self, n):
        self.live -= n


# --------------------------------------------------------------------------- standard

def standard_forward_io(q, k, v):
    """Algorithm 0: S=QK^T, P=softmax(S), O=PV, each materialised in HBM."""
    n, d = q.shape
    h = HBM()
    for nm, t in (("Q", q), ("K", k), ("V", v)):
        h.alloc(nm, t)
    Q, K = h.read("Q"), h.read("K")
    h.write("S", (Q @ K.T) * d ** -0.5)
    S = h.read("S")
    h.write("P", torch.softmax(S, -1))
    P, V = h.read("P"), h.read("V")
    h.write("O", P @ V)
    return h.arrays["O"], h


def standard_backward_io(q, k, v, do):
    """Algorithm 3 (standard backward) with P stored from the forward pass."""
    n, d = q.shape
    sc = d ** -0.5
    h = HBM()
    for nm, t in (("Q", q), ("K", k), ("V", v), ("dO", do)):
        h.alloc(nm, t)
    h.alloc("P", torch.softmax((q @ k.T) * sc, -1))
    P, dO = h.read("P"), h.read("dO")
    h.write("dV", P.T @ dO)
    dO, V = h.read("dO"), h.read("V")
    h.write("dP", dO @ V.T)
    P, dP = h.read("P"), h.read("dP")
    h.write("dS", P * (dP - (P * dP).sum(-1, keepdim=True)))
    dS, K = h.read("dS"), h.read("K")
    h.write("dQ", (dS @ K) * sc)
    dS, Q = h.read("dS"), h.read("Q")
    h.write("dK", (dS.T @ Q) * sc)
    return (h.arrays["dQ"], h.arrays["dK"], h.arrays["dV"]), h


# --------------------------------------------------------------------------- FlashAttention

def block_sizes(M: int, d: int):
    """Block sizes of Algorithm 1, line 1: B_c = ceil(M/4d), B_r = min(ceil(M/4d), d)."""
    bc = math.ceil(M / (4 * d))
    return min(bc, d), bc


def flash_forward_io(q, k, v, M: int):
    """Algorithm 1 against a counting HBM with SRAM size M (elements)."""
    n, d = q.shape
    br, bc = block_sizes(M, d)
    sc = d ** -0.5
    h, sram = HBM(), SRAM(M)
    for nm, t in (("Q", q), ("K", k), ("V", v)):
        h.alloc(nm, t)
    h.alloc("O", torch.zeros(n, d, dtype=q.dtype), count_write=True)       # line 2
    h.alloc("l", torch.zeros(n, dtype=q.dtype), count_write=True)
    h.alloc("m", torch.full((n,), float("-inf"), dtype=q.dtype), count_write=True)
    for j0 in range(0, n, bc):
        j1 = min(j0 + bc, n)
        Kj, Vj = h.read("K", slice(j0, j1)), h.read("V", slice(j0, j1))   # line 6
        sram.hold(Kj.numel() + Vj.numel())
        for i0 in range(0, n, br):
            i1 = min(i0 + br, n)
            sl = slice(i0, i1)
            Qi, Oi, li, mi = h.read("Q", sl), h.read("O", sl), h.read("l", sl), h.read("m", sl)
            tile = Qi.numel() + Oi.numel() + li.numel() + mi.numel() + (i1 - i0) * (j1 - j0)
            sram.hold(tile)                                                # S_ij/P_ij tile on chip
            S = (Qi @ Kj.T) * sc
            mt = S.amax(-1)
            P = torch.exp(S - mt[:, None])
            lt = P.sum(-1)
            mn = torch.maximum(mi, mt)
            a, b = torch.exp(mi - mn), torch.exp(mt - mn)
            ln = a * li + b * lt
            Oi = ((li * a)[:, None] * Oi + b[:, None] * (P @ Vj)) / ln[:, None]
            h.write("O", Oi, sl)                                           # line 12
            h.write("l", ln, sl)                                           # line 13
            h.write("m", mn, sl)
            sram.free(tile)
        sram.free(Kj.numel() + Vj.numel())
    lse = h.arrays["m"] + torch.log(h.arrays["l"])
    return h.arrays["O"], lse, h, sram


def flash_forward_qouter_io(q, k, v, M: int):
    """Forward with the loop order swapped (outer over Q blocks, inner over K/V
    blocks), keeping O_i, l_i, m_i on chip across the inner loop. This is the
    order used by our Triton kernel (and by FlashAttention-2). Block sizes are
    the mirror image of Algorithm 1: B_r = ceil(M/4d), B_c = min(ceil(M/4d), d)."""
    n, d = q.shape
    bc, br = block_sizes(M, d)
    sc = d ** -0.5
    h, sram = HBM(), SRAM(M)
    for nm, t in (("Q", q), ("K", k), ("V", v)):
        h.alloc(nm, t)
    h.alloc("O", torch.zeros(n, d, dtype=q.dtype))
    h.alloc("L", torch.zeros(n, dtype=q.dtype))
    for i0 in range(0, n, br):
        i1 = min(i0 + br, n)
        Qi = h.read("Q", slice(i0, i1))
        mi = torch.full((i1 - i0,), float("-inf"), dtype=q.dtype)
        li = torch.zeros(i1 - i0, dtype=q.dtype)
        Oi = torch.zeros(i1 - i0, d, dtype=q.dtype)
        sram.hold(2 * Qi.numel() + 2 * li.numel())
        for j0 in range(0, n, bc):
            j1 = min(j0 + bc, n)
            Kj, Vj = h.read("K", slice(j0, j1)), h.read("V", slice(j0, j1))
            tile = Kj.numel() + Vj.numel() + (i1 - i0) * (j1 - j0)
            sram.hold(tile)
            S = (Qi @ Kj.T) * sc
            mn = torch.maximum(mi, S.amax(-1))
            a = torch.exp(mi - mn)
            P = torch.exp(S - mn[:, None])
            li = a * li + P.sum(-1)
            Oi = a[:, None] * Oi + P @ Vj
            mi = mn
            sram.free(tile)
        h.write("O", Oi / li[:, None], slice(i0, i1))
        h.write("L", mi + torch.log(li), slice(i0, i1))
        sram.free(2 * Qi.numel() + 2 * li.numel())
    return h.arrays["O"], h.arrays["L"], h, sram


def flash_backward_io(q, k, v, o, do, lse, M: int):
    """Backward with recomputation (structure of Algorithm 4: outer loop over
    K/V blocks, dK_j/dV_j accumulated on chip, dQ_i read-modify-written)."""
    n, d = q.shape
    br, bc = block_sizes(M, d)
    sc = d ** -0.5
    h, sram = HBM(), SRAM(M)
    for nm, t in (("Q", q), ("K", k), ("V", v), ("O", o), ("dO", do), ("L", lse)):
        h.alloc(nm, t)
    h.alloc("dQ", torch.zeros_like(q), count_write=True)
    h.alloc("dK", torch.zeros_like(k))
    h.alloc("dV", torch.zeros_like(v))
    for j0 in range(0, n, bc):
        j1 = min(j0 + bc, n)
        Kj, Vj = h.read("K", slice(j0, j1)), h.read("V", slice(j0, j1))
        dKj, dVj = torch.zeros_like(Kj), torch.zeros_like(Vj)
        sram.hold(4 * Kj.numel())
        for i0 in range(0, n, br):
            i1 = min(i0 + br, n)
            sl = slice(i0, i1)
            Qi, Oi, dOi, dQi, Li = (h.read(nm, sl) for nm in ("Q", "O", "dO", "dQ", "L"))
            tile = 4 * Qi.numel() + Li.numel() + 2 * (i1 - i0) * (j1 - j0)
            sram.hold(tile)
            P = torch.exp((Qi @ Kj.T) * sc - Li[:, None])                  # recompute
            dVj += P.T @ dOi
            dP = dOi @ Vj.T
            Di = (dOi * Oi).sum(-1)
            dS = P * (dP - Di[:, None])
            h.write("dQ", dQi + (dS @ Kj) * sc, sl)
            dKj += (dS.T @ Qi) * sc
            sram.free(tile)
        h.write("dK", dKj, slice(j0, j1))
        h.write("dV", dVj, slice(j0, j1))
        sram.free(4 * Kj.numel())
    return (h.arrays["dQ"], h.arrays["dK"], h.arrays["dV"]), h, sram


# --------------------------------------------------------------------------- closed forms

def standard_forward_formula(n, d):
    return 4 * n * d + 4 * n * n           # reads 2Nd+2N^2+Nd ; writes 2N^2+Nd


def standard_backward_formula(n, d):
    return 8 * n * d + 7 * n * n


def flash_forward_formula(n, d, M):
    br, bc = block_sizes(M, d)
    tc, tr = math.ceil(n / bc), math.ceil(n / br)
    init = n * d + 2 * n
    return init + 2 * n * d + tc * n * (3 * d + 4)  # exact when br | n and bc | n


def flash_forward_qouter_formula(n, d, M):
    bc, br = block_sizes(M, d)
    tr = math.ceil(n / br)
    return n * d + tr * 2 * n * d + n * d + n      # Q once, K and V per query block, O and L once


def flash_backward_formula(n, d, M):
    br, bc = block_sizes(M, d)
    tc = math.ceil(n / bc)
    return n * d + 2 * n * d + 2 * n * d + tc * n * (5 * d + 1)
