"""Tsodyks–Markram STP + 표준 ALIF LIF 커널 (lif_cuda_tm.cu) 입구 (amendment_50).
  CA, CNT, NSP = LIFTm.apply(I5, w, U, bt, E, T, SPF, SUB, T0, am, ai, ar, ac, sigma, seed, want_cnt, aF, aD, mbi, a_ss, u0, X0, rho)
  U [NP] (방출 확률 기저, 기울기), bt [NP] (β, 기울기), 나머지 세포별 상수: aF = 1 ms/τF, aD = 1 ms/τD, mbi = 1/m̄, a_ss, u0, X0. rho = exp(−1 ms/τa).
  식은 lif_cuda_tm.cu 머리말. STP 끔 = U 1, aD 1, mbi 1; ALIF 끔 = bt 0."""
import math, os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
import lif_big as LB

_bd = Path(os.environ.get("VZ_WORK", str(Path(__file__).resolve().parents[2] / "work"))) / "torch_ext/lif_cuda_tm_ext"; _bd.mkdir(parents=True, exist_ok=True)
_C = load("lif_cuda_tm_ext", [str(Path(__file__).with_name("lif_cuda_tm.cu"))], build_directory=str(_bd), extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)


class LIFTm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I5, w, U, bt, E, T, SPF, SUB, T0, am, ai, ar, ac, sigma, seed, want_cnt, aF, aD, mbi, a_ss, u0, X0, rho):
        NP = I5.shape[2]; dev = I5.device; wd = w.detach().float(); V = lambda q: LB._vec(q, NP, dev)
        AM, AI, AR = V(am), V(ai), V(ar)
        PR = torch.stack([V(U).detach(), V(aF), V(aD), V(mbi), V(bt).detach(), V(a_ss), V(u0), V(X0)]).contiguous()
        assert T % SPF == 0 and T % SUB == 0 and I5.shape[0] * SUB >= T
        CA, CNT, NSP, U16, S16, UT16, XT16, A16 = _C.fwd(I5.contiguous().float(), E.f_rp, E.f_col, wd[E.f_perm].contiguous(), T, SPF, SUB, AM, AI, AR, ac, sigma, int(seed), bool(want_cnt), PR, float(rho))
        ctx.save_for_backward(U16, S16, UT16, XT16, A16, wd[E.b_perm].contiguous(), AM, AI, AR, PR)
        ctx.E = E; ctx.c = (SPF, SUB, T0, ac, bool(want_cnt), I5.shape[0], float(rho))
        return CA, (CNT if want_cnt else None), NSP

    @staticmethod
    def backward(ctx, gCA, gCNT, gN):
        U16, S16, UT16, XT16, A16, vb, AM, AI, AR, PR = ctx.saved_tensors; E = ctx.E; SPF, SUB, T0, ac, wc, T5, rho = ctx.c
        if gCA is None: gCA = torch.zeros(U16.shape[0] // SPF, U16.shape[2], U16.shape[1], device=U16.device)
        hc = wc and gCNT is not None
        DI5, dwf, DT, DU, DB = _C.bwd(gCA.contiguous().float(), gCNT.contiguous().float() if hc else gCA, U16, S16, E.f_rp, E.f_col, E.E,
                                      E.b_rp, E.b_col, vb, T0, SPF, SUB, AM, AI, AR, ac, LB.GAM, LB.CLIP, hc, PR, rho, UT16, XT16, A16)
        if DI5.shape[0] < T5: DI5 = torch.cat([DI5, torch.zeros(T5 - DI5.shape[0], *DI5.shape[1:], device=DI5.device)])
        dw = torch.empty_like(dwf); dw[E.f_perm] = dwf
        nd = ctx.needs_input_grad
        return (DI5, dw, (DU if nd[2] else None), (DB if nd[3] else None), None, None, None, None, None, (DT[0] if nd[9] else None), (DT[1] if nd[10] else None)) + (None,) * 12


def steady(U, aF, aD, rate_hz, T=30000, seed=0, rho=math.exp(-1 / 500)):
    """세포별 평균 발화 (포아송) 에서 TM 정상 상태: m̄ (스파이크 때 uf·XX 평균), 평균 u, X, 그리고 a_ss = r·0.001/(1−ρ)."""
    g = torch.Generator(device=U.device).manual_seed(seed); p = (rate_hz * 1e-3).clamp(0, 0.5)
    u = U.clone(); X = torch.ones_like(U); su = torch.zeros_like(U); sX = torch.zeros_like(U); sm = torch.zeros_like(U); ns = torch.zeros_like(U); n = 0
    for t in range(T):
        z = (torch.rand(U.shape, device=U.device, generator=g) < p).float()
        uu = u + aF * (U - u); XX = X + aD * (1 - X); uf = U + uu * (1 - U)
        if t >= T // 3: sm += z * uf * XX; ns += z; su += u; sX += X; n += 1
        u = uu + z * (uf - uu); X = XX * (1 - z * uf)
    mbar = torch.where(ns > 0, sm / ns.clamp(min=1), U)
    return mbar, su / n, sX / n, rate_hz * 1e-3 / (1 - rho)
