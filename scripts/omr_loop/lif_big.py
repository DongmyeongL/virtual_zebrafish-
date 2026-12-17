"""전체 Fish1 BPTT 커널 (lif_cuda_big.cu) 파이썬 입구. 식은 lif_edge 와 같음 (README: .cu 머리글).
사용:
  E = BigCSR(pre, post, NP)
  CA, CNT, NSP = LIFBig.apply(I5[T5, B, NP], w[E], E, T, SPF, SUB, T0, AM, AI, AR, ac, sigma, seed, want_cnt)
   - I5: 5 ms (SUB 스텝) 칸 입력 (bias 포함, 잡음 없음; 채움 칸 −100). 1 ms 잡음 σ·N(0,1) 은 커널이 해시로 만듦 (noise_torch 와 같은 값).
   - CA [T/SPF, B, NP]: frame 끝 ca (ca = (1−ac)ca + z),  CNT [T/SPF, B, NP]: SPF 칸 스파이크 수 (want_cnt), NSP [B, NP]: 전체 스파이크 수.
   - 기울기: I5 (5 ms 칸 합), w, 그리고 AM/AI 가 [NP] 텐서이고 requires_grad 이면 그것도. AR 은 기울기 없음. B ∈ {1, 2, 4}.
"""
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_env = Path(torch.__file__).resolve().parents[4]
os.environ.setdefault("CUDA_HOME", str(_env)); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
_bd = Path(os.environ.get("VZ_WORK", str(Path(__file__).resolve().parents[2] / "work"))) / "torch_ext/lif_cuda_big_ext"
_bd.mkdir(parents=True, exist_ok=True)
_C = load("lif_cuda_big_ext", [str(Path(__file__).with_name("lif_cuda_big.cu"))], build_directory=str(_bd),
          extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)     # fast-math 끔: 잡음 (logf, cosf) 이 PyTorch 와 같아야 함
GAM, CLIP = 1.0, 0.0
M32 = 0xFFFFFFFF


def _rp(rows, NP):
    return torch.searchsorted(rows, torch.arange(NP + 1, device=rows.device)).int().contiguous()


class BigCSR:
    def __init__(self, pre, post, NP):
        pre = torch.as_tensor(pre, device="cuda").long(); post = torch.as_tensor(post, device="cuda").long()
        self.NP, self.E, self.pre, self.post = NP, len(pre), pre, post
        self.f_perm = torch.argsort(post * NP + pre); self.f_rp = _rp(post[self.f_perm], NP); self.f_col = pre[self.f_perm].int().contiguous()
        self.b_perm = torch.argsort(pre * NP + post); self.b_rp = _rp(pre[self.b_perm], NP); self.b_col = post[self.b_perm].int().contiguous()


def _vec(a, NP, dev):
    return (a.detach() if torch.is_tensor(a) else torch.full((NP,), float(a), device=dev)).float().expand(NP).contiguous()


def _h(x):
    x = x ^ (x >> 16); x = (x * 0x7feb352d) & M32; x = x ^ (x >> 15); x = (x * 0x846ca68b) & M32; return x ^ (x >> 16)


def noise_torch(seed, t, B, NP, dev="cuda"):
    """커널 gnoise 와 같은 값 [B, NP] (시험용)."""
    bn = torch.arange(B * NP, device=dev, dtype=torch.int64)
    k = ((t * 0x9E3779B1) & M32) ^ _h(bn ^ _h(torch.tensor(seed & M32, device=dev, dtype=torch.int64)))
    h1, h2 = _h(k), _h(k ^ 0x68E31DA4)
    u1 = (h1.float() + 0.5) * 2.3283064365386963e-10; u2 = h2.float() * 2.3283064365386963e-10
    return (torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(6.283185307179586 * u2)).reshape(B, NP)


class LIFBig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I5, w, E, T, SPF, SUB, T0, am, ai, ar, ac, sigma, seed, want_cnt):
        NP = I5.shape[2]; dev = I5.device; wd = w.detach().float()
        AM, AI, AR = _vec(am, NP, dev), _vec(ai, NP, dev), _vec(ar, NP, dev)
        assert T % SPF == 0 and T % SUB == 0 and I5.shape[0] * SUB >= T
        CA, CNT, NSP, U16, S16 = _C.fwd(I5.contiguous().float(), E.f_rp, E.f_col, wd[E.f_perm].contiguous(), T, SPF, SUB, AM, AI, AR, ac, sigma, int(seed), bool(want_cnt))
        ctx.save_for_backward(U16, S16, wd[E.b_perm].contiguous(), AM, AI, AR)
        ctx.E = E; ctx.c = (SPF, SUB, T0, ac, bool(want_cnt), I5.shape[0])
        return CA, (CNT if want_cnt else None), NSP

    @staticmethod
    def backward(ctx, gCA, gCNT, gN):
        U16, S16, vb, AM, AI, AR = ctx.saved_tensors; E = ctx.E; SPF, SUB, T0, ac, wc, T5 = ctx.c
        if gCA is None: gCA = torch.zeros(U16.shape[0] // SPF, U16.shape[2], U16.shape[1], device=U16.device)
        hc = wc and gCNT is not None
        DI5, dwf, DT = _C.bwd(gCA.contiguous().float(), gCNT.contiguous().float() if hc else gCA, U16, S16, E.f_rp, E.f_col, E.E,
                          E.b_rp, E.b_col, vb, T0, SPF, SUB, AM, AI, AR, ac, GAM, CLIP, hc)
        if DI5.shape[0] < T5: DI5 = torch.cat([DI5, torch.zeros(T5 - DI5.shape[0], *DI5.shape[1:], device=DI5.device)])
        dw = torch.empty_like(dwf); dw[E.f_perm] = dwf
        nd = ctx.needs_input_grad; return DI5, dw, None, None, None, None, None, DT[0] if nd[7] else None, DT[1] if nd[8] else None, None, None, None, None, None
