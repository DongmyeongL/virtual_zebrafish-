"""학습 가능한 망막 v3 (references/retina_learning_plan.md, 2026-12-11).
식은 scripts/visual_bptt/retina_v3_torch.py Retina.step 과 같음. 바뀐 점: 아래 43 개 변수를 학습 (RGC 종류별·전역, 세포별 아님),
기울기를 흘림 (no_grad 없음), 시간 구간마다 checkpoint (메모리), 묶음 첫 축 = 눈 수 (2B).
학습 변수 (시작값 = 지금 v3 값, 범위 시작값 × [0.5, 2]: p = p0 · exp(ln2 · tanh(raw)), raw = 0 이면 원래 망막과 같음):
  광적응 4: TC 20 ms, TA 1000 ms, ALPHA 0.5, SIG0 0.05
  양극 5: 지속 τ 50, 일시 τ1 15 / τ2 80 ms, B0 0.1, W_BIP 3
  RGC 14: 종류별 기울기 G (7), 문턱 TH (7)
  방향 2: 간격 DELTA 4°, 지연 TD 100 ms (최적 속도 ≈ DELTA/TD)
  looming 4: TAU_A 20 ms, WX 4, THL 0.08, σL 10°
  시야 가중 14: 종류별 고도·방위 기울기 → 출력 r_k(x) × exp(ln2/2 · (tanh(e_k)·ẽ + tanh(a_k)·ã)), ẽ, ã ∈ [−1, 1] (시작 0 = 가중 없음)
고정: 원뿔·수평 (M, FB, TH, σH), σB, σR, DS 선호 방향 24/131/256°, 장면, 묶음 (18 조각).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import retina_loop as RL  # noqa: E402  (격자 설정 RET_HEMI 를 먼저 적용)
R = RL.R
LN2 = math.log(2.0)
START = dict(TC=20.0, TA=1000.0, ALPHA=0.5, SIG0=0.05, TS=50.0, T1=15.0, T2=80.0, B0=0.1, W_BIP=3.0,
             DELTA=4.0, TD=100.0, TAU_A=20.0, WX=4.0, THL=0.08, SIGL=10.0)
G0 = [8., 8., 5., 12., 12., 12., 40.]; TH0 = [.35, .45, .7, .25, .25, .25, .08]
CKPT_REENTRANT = os.environ.get("RET_REENTRANT", "0") == "1"
SIGL_MAX = 20.0                                     # σL 상한 (°) → 가우스 창 크기 고정


def _gk(sig_deg, n):
    s = sig_deg / 2.0; xs = torch.arange(-n, n + 1, device=sig_deg.device, dtype=torch.float32)
    k = torch.exp(-xs ** 2 / (2 * s * s)); return k / k.sum()


def _bmat(k, L):
    """1차원 가우스 창 k (길이 2n+1) + 가장자리 복제 → [L, L] 행렬 M (흐림 = M @ z). retina_v3 blur 와 같은 식, k 에 대해 미분 가능."""
    n = (len(k) - 1) // 2; i = torch.arange(L, device=k.device); M = torch.zeros(L, L, device=k.device)
    for o in range(-n, n + 1):
        M = M.index_put((i, (i + o).clamp(0, L - 1)), k[o + n].expand(L), accumulate=True)
    return M


def _blur(z, Mh, Mw):
    """z [..., H, W] → Mh @ z @ Mwᵀ (분리 가우스 흐림을 행렬곱 두 번으로; cuDNN 1채널 합성곱보다 훨씬 빠름)."""
    return torch.matmul(torch.matmul(Mh, z), Mw.T)


def _lp(z, s, tau):
    return z + (1 - torch.exp(-R.DT / tau)) * (s - z)


class RetinaL(nn.Module):
    def __init__(self, dev="cuda"):
        super().__init__()
        self.dev = dev; base = R.Retina(dev); self.base = base
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.zeros((), device=dev)) for k in START})
        self.raw_g = nn.Parameter(torch.zeros(7, device=dev)); self.raw_th = nn.Parameter(torch.zeros(7, device=dev))
        self.raw_e = nn.Parameter(torch.zeros(7, device=dev)); self.raw_a = nn.Parameter(torch.zeros(7, device=dev))
        self.register_buffer("g0", torch.tensor(G0, device=dev)); self.register_buffer("th0", torch.tensor(TH0, device=dev))
        e = torch.tensor(R.EL, device=dev, dtype=torch.float32) / 90.0; a = (torch.tensor(R.AZ, device=dev, dtype=torch.float32) - 90.0) / 90.0
        self.register_buffer("en", e[:, None].expand(R.NEL, R.NAZ).contiguous()); self.register_buffer("an", a[None, :].expand(R.NEL, R.NAZ).contiguous())
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, R.NEL, device=dev), torch.linspace(-1, 1, R.NAZ, device=dev), indexing="ij")
        self.register_buffer("gx", (gx).contiguous().clone()); self.register_buffer("gy", (gy).contiguous().clone())
        self.nL = int(math.ceil(3 * SIGL_MAX / 2.0))
        for nm, k in (("H", base.kH), ("B", base.kB), ("R", base.kR)):     # 고정 흐림 행렬
            self.register_buffer("Mh" + nm, _bmat(k, R.NEL)); self.register_buffer("Mw" + nm, _bmat(k, R.NAZ))
        self._dummy = torch.zeros(1, device=dev, requires_grad=True)   # 재진입형 checkpoint 가 늘 기울기를 만들도록
        self._KEYS = ("v", "vb", "H", "yp", "u50", "u15", "u80", "J", "Ed", "A4", "X4")
        if os.environ.get("RET_COMPILE", "0") == "1":   # 속도: 한 스텝 연산 융합. dict 상태를 바로 컴파일하면 돌려주는 상태가 틀림 (2026-12-11 확인) → 튜플로 주고받음
            self._stept = torch.compile(self._step_tuple, dynamic=False)
            self.stepf = self._step_c
        else:
            self.stepf = self._step

    def _step_tuple(self, st, I, P, ybg):
        S, r = self._step(dict(zip(self._KEYS, st)), I, P, ybg)
        return tuple(S[k] for k in self._KEYS), r

    def _step_c(self, S, I, P, ybg):
        assert set(S) == set(self._KEYS), sorted(S)
        st, r = self._stept(tuple(S[k] for k in self._KEYS), I, P, ybg)
        return dict(zip(self._KEYS, st)), r

    def p(self, k):
        return START[k] * torch.exp(LN2 * torch.tanh(self.raw[k]))

    def rgc_g(self): return self.g0 * torch.exp(LN2 * torch.tanh(self.raw_g))
    def rgc_th(self): return self.th0 * torch.exp(LN2 * torch.tanh(self.raw_th))

    def values(self):
        """현재 학습 변수 값 (기록용)."""
        d = {k: float(self.p(k)) for k in START}
        d.update(G=self.rgc_g().tolist(), TH=self.rgc_th().tolist(), field_e=torch.tanh(self.raw_e).tolist(), field_a=torch.tanh(self.raw_a).tolist())
        return d

    def _consts(self):
        P = {k: self.p(k) for k in START}
        P["SIGL"] = P["SIGL"].clamp(max=SIGL_MAX); P["kL"] = _gk(P["SIGL"], self.nL); P["MhL"] = _bmat(P["kL"], R.NEL); P["MwL"] = _bmat(P["kL"], R.NAZ)
        grids = []
        for d in self.base.DIRS:
            de, da = P["DELTA"] * math.cos(math.radians(d)), P["DELTA"] * math.sin(math.radians(d))
            grids.append(torch.stack([self.gx + da / 2 * 2 / (R.NAZ - 1), self.gy + de / 2 * 2 / (R.NEL - 1)], -1))
        P["grids"] = grids
        P["gain"] = torch.exp(LN2 / 2 * (torch.tanh(self.raw_e)[:, None, None] * self.en + torch.tanh(self.raw_a)[:, None, None] * self.an))   # [7, H, W]
        P["g"], P["th"] = self.rgc_g()[:, None, None], self.rgc_th()[:, None, None]
        return P

    @staticmethod
    def state_keys(): return ("v", "vb", "H", "yp", "u50", "u15", "u80", "J", "Ed", "A4", "X4")

    def init_state(self, I0, settle_s=3.0):
        """흰 바닥 등 고정 입력 I0 [n, 4, H, W] 로 적응 (기울기 없음). ybg = 적응 뒤 yp (현재 변수 값으로 다시 계산; 기울기 안 흘림)."""
        n = I0.shape[0]; z = torch.zeros(n, R.NEL, R.NAZ, device=self.dev)
        S = dict(v=I0.clone(), vb=I0.clone(), H=torch.zeros(n, 3, R.NEL, R.NAZ, device=self.dev), yp=torch.zeros_like(I0),
                 u50=z.clone(), u15=z.clone(), u80=z.clone(), J=torch.zeros(n, 3, R.NEL, R.NAZ, device=self.dev), Ed=z.clone(), A4=z.clone(), X4=z.clone())
        with torch.no_grad():
            P = self._consts(); ybg = None
            for _ in range(int(settle_s * 1000 / R.DT)): S, _ = self._step(S, I0, P, ybg)
            ybg = S["yp"].clone()
            for _ in range(int(1000 / R.DT)): S, _ = self._step(S, I0, P, ybg)
        return S, ybg

    def _step(self, S, I, P, ybg):
        b = self.base; S = dict(S)
        S["v"] = _lp(S["v"], I, P["TC"]); S["vb"] = _lp(S["vb"], S["v"], P["TA"])
        y = S["v"] / (S["v"] + P["SIG0"] + P["ALPHA"] * S["vb"])
        hin = torch.einsum("jk,ekhw->ejhw", b.Mn, S["yp"])
        S["H"] = R.lp(S["H"], _blur(hin, self.MhH, self.MwH), b.TH)
        yp = y - torch.einsum("kj,ejhw->ekhw", b.Fb, S["H"]); S["yp"] = yp
        c = yp - (ybg if ybg is not None else yp)
        u = _blur(0.5 * c[:, 2] + 0.5 * c[:, 3], self.MhB, self.MwB)
        S["u50"] = _lp(S["u50"], u, P["TS"]); S["u15"] = _lp(S["u15"], u, P["T1"]); S["u80"] = _lp(S["u80"], u, P["T2"])
        tr = S["u15"] - S["u80"]; B0, W = P["B0"], P["W_BIP"]
        B1 = F.relu(B0 + W * S["u50"]); B3 = F.relu(B0 - W * S["u50"]); B2 = F.relu(B0 + W * 3 * tr); B4 = F.relu(B0 - W * 3 * tr)
        E = B2 + B4
        En = torch.stack([F.grid_sample(E[:, None], g.expand(E.shape[0], -1, -1, -1), padding_mode="border", align_corners=True)[:, 0] for g in P["grids"]], 1)
        S["Ed"] = _lp(S["Ed"], E, P["TD"]); S["J"] = _lp(S["J"], En, P["TD"])
        D = _blur(F.relu(S["Ed"][:, None] * En - E[:, None] * S["J"]), self.MhR, self.MwR)
        S["A4"] = _lp(S["A4"], B2 + B4, P["TAU_A"]); S["X4"] = _lp(S["X4"], B4, P["TAU_A"])
        X = _blur(S["X4"], P["MhL"], P["MwL"]) - B0
        Y = (F.relu(S["A4"] - 2 * B0) * b.floor).sum((1, 2), keepdim=True) / b.floor.sum((1, 2), keepdim=True)
        L = F.relu(X - P["WX"] * Y - P["THL"])
        drive = torch.stack([_blur(B1, self.MhB, self.MwB), _blur(B3, self.MhB, self.MwB), _blur(E, self.MhB, self.MwB), D[:, 0], D[:, 1], D[:, 2], L], 1)
        r = torch.sigmoid(P["g"] * (drive - P["th"])) * P["gain"]
        return S, r

    def run(self, S, ybg, stim, k0, K, pool, chunk=50):
        """stim(k) → 원뿔 입력 [n, 4, H, W] (k = 전체 시간 칸 번호, 기울기 없음); K 칸 진행. 반환: 묶음 출력 [K, ...pool], 마지막 상태.
        chunk 칸마다 checkpoint: 구간 경계 상태만 저장하고 역전파 때 다시 계산."""
        keys = self.state_keys(); outs = []
        for c0 in range(0, K, chunk):
            c1 = min(K, c0 + chunk)

            def seg(*flat, c0=c0, c1=c1):
                P = self._consts(); St = dict(zip(keys, flat)); o = []
                for k in range(c0, c1):
                    St, r = self.stepf(St, stim(k0 + k), P, ybg); o.append(pool(r))
                return (torch.stack(o),) + tuple(St[q] for q in keys)

            if not torch.is_grad_enabled(): res = seg(*[S[q] for q in keys])
            elif CKPT_REENTRANT:                                   # 재진입형: 순전파는 기울기 없이 → 컴파일 단계의 활성값을 저장하지 않음 (비재진입형 + 컴파일은 메모리가 큼, 2026-12-11)
                res = checkpoint(lambda d_, *fl: seg(*fl), self._dummy, *[S[q] for q in keys], use_reentrant=True)
            else:
                res = checkpoint(seg, *[S[q] for q in keys], use_reentrant=False)
            outs.append(res[0]); S = dict(zip(keys, res[1:]))
        return torch.cat(outs), S


class Wrap:
    """폐루프 (loop_run) 용: BatchRetina 와 같은 reset / step 입구로 학습된 망막을 씀 (기울기 없음)."""
    def __init__(self, net): self.net = net

    @torch.no_grad()
    def reset(self, I0, settle_s=5.0):
        self.S, self.ybg = self.net.init_state(I0, settle_s); self.P = self.net._consts()

    @torch.no_grad()
    def step(self, I):
        self.S, r = self.net._step(self.S, I, self.P, self.ybg); return dict(r=r)
