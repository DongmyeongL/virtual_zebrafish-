"""lif_cuda_ell + 시냅스 상승 (lif_cuda_rise.cu). LIFNetCUDA.apply(I, W, E, SPF, T0, NV, am, ai, ar, ac). 이전 설명:
희소 LIF 망, 직접 짠 CUDA 판 (lif_cuda_ell.cu). lif_triton_ell.LIFNetELL 과 같은 식·같은 입출력.
창 하나를 블록 G 개 (자동: SM 수 / 창 수) 가 나눠 맡고 매 스텝 grid.sync — Triton 판은 창당 블록 1 개라 SM 26/128 만 씀.
연결은 CSR: 순전파 = 받는 쪽 줄 (pre 목록), 역전파 = 보내는 쪽 줄 (post 목록), warp 하나가 한 줄.
사용: E = CSR.from_mask(mask[NP, NP]) 한 번, LIFNetCUDA.apply(I, W, E, SPF, T0, NV, am, ai, ac)
"""
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_env = Path(torch.__file__).resolve().parents[4]                       # conda 환경 (nvcc 12.4 설치됨)
os.environ.setdefault("CUDA_HOME", str(_env))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
_bd = Path(os.environ.get("VZ_WORK", str(Path(__file__).resolve().parents[2] / "work"))) / "torch_ext/lif_cuda_rise_ext"
_bd.mkdir(parents=True, exist_ok=True)
_C = load("lif_cuda_rise_ext", [str(Path(__file__).with_name("lif_cuda_rise.cu"))], build_directory=str(_bd),
          extra_cuda_cflags=["-O3", "--use_fast_math",], verbose=False)
G = 0            # 창당 블록 수 (0 = 자동)
KEEP = False     # True: 마지막 순전파 막전위 U 를 LAST 에 (스파이크 = U > 1)
LAST = None
TF32_DW = True


class CSR:
    def __init__(self, mask):
        NP = mask.shape[0]; self.NP = NP
        pre, post = torch.nonzero(mask, as_tuple=True)
        o = torch.argsort(post * NP + pre); self.f_pre, self.f_post = pre[o], post[o]          # 순전파: post 줄
        self.f_rp = self._rp(self.f_post, NP); self.f_col = self.f_pre.int().contiguous()
        o = torch.argsort(pre * NP + post); self.b_pre, self.b_post = pre[o], post[o]          # 역전파: pre 줄
        self.b_rp = self._rp(self.b_pre, NP); self.b_col = self.b_post.int().contiguous()

    @staticmethod
    def _rp(owner, NP):
        rp = torch.zeros(NP + 1, dtype=torch.int32, device=owner.device)
        rp[1:] = torch.cumsum(torch.bincount(owner, minlength=NP), 0).int(); return rp

    @classmethod
    def from_mask(cls, mask):
        return cls(mask.bool())


class LIFNetCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I, W, E, SPF, T0, NV, am, ai, ar, ac):
        """am, ai: 숫자 (모든 뉴런 같음) 또는 [NP] 텐서 (뉴런마다; 기울기도 돌려줌)"""
        NP = I.shape[2]; Wd = W.detach()
        ctx.tens = (torch.is_tensor(am), torch.is_tensor(ai), torch.is_tensor(ar))
        AM = (am.detach() if torch.is_tensor(am) else torch.full((NP,), float(am), device=I.device)).float().contiguous()
        AI = (ai.detach() if torch.is_tensor(ai) else torch.full((NP,), float(ai), device=I.device)).float().contiguous()
        AR = (ar.detach() if torch.is_tensor(ar) else torch.full((NP,), float(ar), device=I.device)).float().contiguous()
        CA, NSP, U, S, X = _C.fwd(I.contiguous().float(), E.f_rp, E.f_col, Wd[E.f_pre, E.f_post].contiguous(), SPF, AM, AI, AR, ac, G)
        global LAST
        if KEEP: LAST = U.detach()
        ctx.save_for_backward(U, S, X, Wd[E.b_pre, E.b_post].contiguous(), AM, AI, AR); ctx.E = E; ctx.c = (SPF, T0, ac)
        return CA, NSP

    @staticmethod
    def backward(ctx, gCA, gN):
        U, S, X, vb, AM, AI, AR = ctx.saved_tensors; E = ctx.E; SPF, T0, ac = ctx.c
        T = U.shape[0]
        DI, DAM, DAI, DAR = _C.bwd(gCA.contiguous(), U, S, X, E.b_rp, E.b_col, vb, T0, SPF, AM, AI, AR, ac, G)
        tf = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = TF32_DW
        dW = torch.einsum("tbi,tbj->ij", S[T0:T], DI[T0:T])
        torch.backends.cuda.matmul.allow_tf32 = tf
        return DI, dW, None, None, None, None, DAM.sum(0) if ctx.tens[0] else None, DAI.sum(0) if ctx.tens[1] else None, DAR.sum(0) if ctx.tens[2] else None, None
