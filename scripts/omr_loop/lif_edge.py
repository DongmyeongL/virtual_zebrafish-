"""1-4: 연결 목록(edge list) 판 LIF 망 — 같은 CUDA 커널 (scripts/visual_bptt/lif_cuda_rise.cu, 검증된 식) 을 쓰고 입구·기울기만 바꿈.
  - 기존: CSR.from_mask(mask[NP, NP]) + 밀집 W[NP, NP], dW = einsum(S, DI) (NP² 메모리·계산; 1.4만 세포면 W 0.8 GB, dW 계산 TB·NP²).
  - 여기: EdgeCSR(pre, post, NP) + 연결마다 가중치 w[E], dw[e] = Σ_{t≥T0, b} S[t, b, pre_e] · DI[t, b, post_e] (시간 조각으로 나눠 모음).
  같은 (pre, post) 가 여러 번 있으면 각각 따로 (합이 실제 가중치).
식 (커널과 같음): u = (1−am)v + am(I + Σ_e w_e s_pre), z = u > 1, v = u − z, x = (1−ar)x + ar·8z, s = (1−ai)s + ai·x, ca = (1−ac)ca + z (SPF 칸마다 내보냄).
사용: E = EdgeCSR(pre, post, NP); CA, NSP = LIFEdge.apply(I[T, B, NP], w[E], E, SPF, T0, am, ai, ar, ac)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visual_bptt"))
import lif_cuda_rise as KR  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lif_cuda_omr as KO  # noqa: E402
GAM, CLIP = 1.0, 0.0  # 역전파 대리 기울기 배율, dL/du 자르기 (0 = 안 자름). 1, 0 = 원래 식

CHUNK = 64          # dw 모을 때 시간 조각 크기
SMEM = 101376       # RTX 4090 블록당 최대 공유 메모리 (바이트, opt-in)
NSM = 128


def pick_G(NP, B):
    """창당 블록 수 G: 공유 메모리 (순전파 NP + 6·NP/G, 역전파 NP + 8·NP/G float) 가 한도 안, 블록 B·G ≤ SM 수 (블록당 공유 메모리가 커서 SM 당 1 개).
    커널의 자동 선택은 NP 가 크면 추정이 한도를 넘어 실패 → 여기서 계산해 넘김."""
    for G in range(1, 65):
        if NP % G or NP // G < 32: continue
        if (NP + 8 * (NP // G)) * 4 <= SMEM and B * G <= NSM: return G
    raise ValueError(f"NP={NP}, B={B}: 맞는 G 없음 — 묶음 B 를 줄이세요 (B·G ≤ {NSM})")


class EdgeCSR:
    def __init__(self, pre, post, NP):
        pre = torch.as_tensor(pre, device="cuda").long(); post = torch.as_tensor(post, device="cuda").long()
        self.NP, self.pre, self.post = NP, pre, post
        self.f_perm = torch.argsort(post * NP + pre)                       # 순전파: 받는 쪽 줄
        self.f_rp = KR.CSR._rp(post[self.f_perm], NP); self.f_col = pre[self.f_perm].int().contiguous()
        self.b_perm = torch.argsort(pre * NP + post)                       # 역전파: 보내는 쪽 줄
        self.b_rp = KR.CSR._rp(pre[self.b_perm], NP); self.b_col = post[self.b_perm].int().contiguous()


def _vec(a, NP, dev):
    return (a.detach() if torch.is_tensor(a) else torch.full((NP,), float(a), device=dev)).float().contiguous()


class LIFEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I, w, E, SPF, T0, am, ai, ar, ac):
        NP = I.shape[2]; wd = w.detach().float()
        ctx.tens = (torch.is_tensor(am), torch.is_tensor(ai), torch.is_tensor(ar))
        AM, AI, AR = _vec(am, NP, I.device), _vec(ai, NP, I.device), _vec(ar, NP, I.device)
        G = pick_G(NP, I.shape[1])
        CA, NSP, U, S, X = KO._C.fwd(I.contiguous().float(), E.f_rp, E.f_col, wd[E.f_perm].contiguous(), SPF, AM, AI, AR, ac, G)
        ctx.save_for_backward(U, S, X, wd[E.b_perm].contiguous(), AM, AI, AR); ctx.E = E; ctx.c = (SPF, T0, ac, G)
        return CA, NSP

    @staticmethod
    def backward(ctx, gCA, gN):
        U, S, X, vb, AM, AI, AR = ctx.saved_tensors; E = ctx.E; SPF, T0, ac, G = ctx.c
        T = U.shape[0]
        DI, DAM, DAI, DAR = KO._C.bwd(gCA.contiguous(), U, S, X, E.b_rp, E.b_col, vb, T0, SPF, AM, AI, AR, ac, G, GAM, CLIP)
        dw = torch.zeros(len(E.pre), device=U.device)
        for a in range(T0, T, CHUNK):
            b = min(T, a + CHUNK)
            dw += (S[a:b][:, :, E.pre] * DI[a:b][:, :, E.post]).sum((0, 1))
        return DI, dw, None, None, None, DAM.sum(0) if ctx.tens[0] else None, DAI.sum(0) if ctx.tens[1] else None, DAR.sum(0) if ctx.tens[2] else None, None
