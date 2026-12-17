"""WARP 2a (amendment_14): 학습 가능한 망막 v3 — 식은 scripts/visual_bptt/retina_v3_torch.py 와 같음, 핵심 값 23 개만 학습.
앞 축 = 2B (물고기 B 마리 x 눈 2, 눈 0 = 왼, 1 = 오른). 출력 pool: [B, 2, 7, 18] (build_retina_inputs / loop 와 같은 순서).
WARP 장면 (물고기 기준 바닥, x 앞+, y 왼+): 바탕 = 멈춘 줄무늬, 자극 3 s.  [가정] 줄무늬 주기·속도, Loom 은 Chen 장면 값."""
import math, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.utils.checkpoint
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts/visual_bptt"))
import retina_v3_torch as R

DT = R.DT; NEL, NAZ = R.NEL, R.NAZ
STIMS = ["Forward", "Backward", "Right", "Left", "Dark", "Light", "Loom_R", "Loom_L"]
FLIP = {"Right": "Left", "Left": "Right", "Loom_R": "Loom_L", "Loom_L": "Loom_R"}
P_G, V_G = 2.0, 2.0
# 학습 값: 이름 → (기본값, 종류) 'm' = x/÷2, 'a' = ±0.2
BASE = dict(TC=(20.0, 'm'), TA=(1000.0, 'm'), W_BIP=(3.0, 'm'), T15=(15.0, 'm'), T50=(50.0, 'm'), T80=(80.0, 'm'), TD=(100.0, 'm'), WX=(4.0, 'm'), THL=(0.08, 'm'))
for k in range(7): BASE[f"G{k}"] = (float(R.Retina.G_RGC[k]), 'm'); BASE[f"H{k}"] = (float(R.Retina.TH_RGC[k]), 'a')
NAMES = list(BASE)


import os
S_DELAY, S_DUR, S_RAMP = float(os.environ.get("STIM_DELAY", 0)), float(os.environ.get("STIM_DUR", 3)), float(os.environ.get("STIM_RAMP", 0))   # a58: 자극 지연, 길이, 켜지는 시간 (기본 = 원래 값)
def _disp(t):
    """움직임 자극 이동 거리 (속도 단위 초): 속도가 0 → 1 로 S_RAMP 초 동안 곧게 오름, S_DUR 에서 멈춤"""
    t = min(max(t, 0.0), S_DUR)
    if S_RAMP <= 0: return t
    return t * t / (2 * S_RAMP) if t < S_RAMP else t - S_RAMP / 2
def floor_w(stim, t, x, y, flip=False):
    """stim 이름, t = 자극 시작 뒤 초 (음수 = 전). → 바닥 밝기"""
    if flip: stim = FLIP.get(stim, stim)
    t = t - S_DELAY
    if S_RAMP > 0 and stim in ("Dark", "Light", "Loom_R", "Loom_L") and 0.0 <= t < S_DUR:   # 밝기 자극: 바탕과 섞는 비율을 S_RAMP 동안 0 → 1
        a = min(t / S_RAMP, 1.0); b = _floor0(stim, -1.0, x, y)
        return b + a * (_floor0(stim, t, x, y) - b)
    return _floor0(stim, t, x, y)
def _floor0(stim, t, x, y):
    ts = _disp(t); on = 0.0 <= t < S_DUR
    side = stim in ("Right", "Left")
    ph = {"Forward": x - V_G * ts, "Backward": x + V_G * ts, "Left": y - V_G * ts, "Right": y + V_G * ts}.get(stim, x)
    g = 0.51 + 0.49 * torch.sign(torch.sin(2 * math.pi * ph / P_G))
    if stim == "Dark" and on: return torch.full_like(x, 0.02)
    if stim == "Light" and on: return torch.ones_like(x)
    if stim in ("Loom_R", "Loom_L") and on:
        cy = -1.5 if stim == "Loom_R" else 1.5
        r = min(0.1 / max(1 - t / 2.1, 0.03), 4.0)
        return torch.where((x ** 2 + (y - cy) ** 2) < r ** 2, torch.full_like(x, 0.02), g)
    return g


class Scene:
    def __init__(self, dev):
        xy = R._rays(dev); self.sky = torch.isnan(xy[:, 0]); self.x = torch.nan_to_num(xy[:, 0]); self.y = torch.nan_to_num(xy[:, 1]); self.dev = dev
        self.red = R.RED.to(dev)[None, :, None, None]

    def cones(self, stims, t, flip=False):
        """stims: 길이 B 목록 → [2B, 4, 60, 82]"""
        L = torch.stack([floor_w(s, t, self.x, self.y, flip) for s in stims])        # [B, 2, 120, 164]
        L = torch.where(self.sky[None], 0.1, L).reshape(-1, *self.x.shape[1:])
        return F.avg_pool2d(L[:, None], 2)[:, 0][:, None] * self.red


class WRetina(nn.Module):
    def __init__(self, dev="cuda"):
        super().__init__()
        self.dev = dev; self.u = nn.Parameter(torch.zeros(len(NAMES), device=dev))
        self.b = torch.tensor([BASE[n][0] for n in NAMES], device=dev); self.mul = torch.tensor([BASE[n][1] == 'm' for n in NAMES], device=dev)
        r = R.Retina(dev); self.kH, self.kB, self.kR, self.kL = r.kH, r.kB, r.kR, r.kL; self.grids = r.grids; self.Mn, self.Fb = r.Mn, r.Fb
        self.floor = r.floor; self.B0, self.TH = r.B0, r.TH; self.ALPHA, self.SIG0 = r.ALPHA, r.SIG0
        fr = int((R.EL < 0).sum()); self.el_e = np.linspace(0, fr, 4).astype(int); self.az_e = np.linspace(0, NAZ, 7).astype(int)

    def p(self):
        v = torch.where(self.mul, self.b * torch.exp(math.log(2) * torch.tanh(self.u)), self.b + 0.2 * torch.tanh(self.u))
        return dict(zip(NAMES, v))

    @staticmethod
    def lp(z, s, tau): return z + (1 - torch.exp(-DT / tau)) * (s - z)

    def _shift(self, E, grid):
        return F.grid_sample(E[:, None], grid.expand(E.shape[0], -1, -1, -1), padding_mode="border", align_corners=True)[:, 0]

    def step(self, S, I, P, ybg):
        """S: 상태 dict (새 dict 반환), I [2B, 4, 60, 82]. 식은 retina_v3_torch.Retina.step 과 같음 (값만 P)."""
        lp = self.lp; S = dict(S)
        S["v"] = lp(S["v"], I, P["TC"]); S["vb"] = lp(S["vb"], S["v"], P["TA"])
        y = S["v"] / (S["v"] + self.SIG0 + self.ALPHA * S["vb"])
        hin = torch.einsum("jk,ekhw->ejhw", self.Mn, S["yp"]); S["H"] = lp(S["H"], R.blur(hin, self.kH), torch.tensor(self.TH, device=self.dev))
        yp = y - torch.einsum("kj,ejhw->ekhw", self.Fb, S["H"]); S["yp"] = yp
        c = yp - (ybg if ybg is not None else yp)
        u = R.blur(0.5 * c[:, 2] + 0.5 * c[:, 3], self.kB)
        S["u50"] = lp(S["u50"], u, P["T50"]); S["u15"] = lp(S["u15"], u, P["T15"]); S["u80"] = lp(S["u80"], u, P["T80"])
        tr = S["u15"] - S["u80"]
        B1 = F.relu(self.B0 + P["W_BIP"] * S["u50"]); B3 = F.relu(self.B0 - P["W_BIP"] * S["u50"])
        B2 = F.relu(self.B0 + P["W_BIP"] * 3 * tr); B4 = F.relu(self.B0 - P["W_BIP"] * 3 * tr)
        E = B2 + B4
        En = torch.stack([self._shift(E, row[0]) for row in self.grids], 1)
        S["Ed"] = lp(S["Ed"], E, P["TD"]); S["J"] = lp(S["J"], En, P["TD"])
        D = R.blur(F.relu(S["Ed"][:, None] * En - E[:, None] * S["J"]), self.kR)
        S["A4"] = lp(S["A4"], B2 + B4, torch.tensor(20.0, device=self.dev)); S["X4"] = lp(S["X4"], B4, torch.tensor(20.0, device=self.dev))
        X = R.blur(S["X4"], self.kL) - self.B0
        Y = (F.relu(S["A4"] - 2 * self.B0) * self.floor).sum((1, 2), keepdim=True) / self.floor.sum((1, 2), keepdim=True)
        L = F.relu(X - P["WX"] * Y - P["THL"])
        drive = torch.stack([R.blur(B1, self.kB), R.blur(B3, self.kB), R.blur(E, self.kB), D[:, 0], D[:, 1], D[:, 2], L], 1)
        g = torch.stack([P[f"G{k}"] for k in range(7)])[:, None, None]; th = torch.stack([P[f"H{k}"] for k in range(7)])[:, None, None]
        return S, torch.sigmoid(g * (drive - th)), yp

    def pool(self, r):
        B = r.shape[0] // 2
        out = [r[:, :, self.el_e[i]:self.el_e[i + 1], self.az_e[j]:self.az_e[j + 1]].mean((2, 3)) for i in range(3) for j in range(6)]
        return torch.stack(out, -1).reshape(B, 2, 7, 18)

    @torch.no_grad()
    def init_state(self, I0, settle_s=5.0):
        P = {k: v.detach() for k, v in self.p().items()}; z = torch.zeros(I0.shape[0], NEL, NAZ, device=self.dev)
        S = dict(v=I0.clone(), vb=I0.clone(), H=torch.zeros(I0.shape[0], 3, NEL, NAZ, device=self.dev), yp=torch.zeros_like(I0), u50=z.clone(), u15=z.clone(), u80=z.clone(),
                 J=torch.zeros(I0.shape[0], 3, NEL, NAZ, device=self.dev), Ed=z.clone(), A4=z.clone(), X4=z.clone())
        for _ in range(int(settle_s * 1000 / DT)): S, _, yp = self.step(S, I0, P, None)
        ybg = yp.clone()
        for _ in range(int(1000 / DT)): S, _, _ = self.step(S, I0, P, ybg)
        return S, ybg

    def run(self, scene, stims, t0, n, flip=False, chunk=50, grad=True):
        """t0 = 첫 칸의 자극 기준 시각 (s, 음수), n 칸 (5 ms). 처음 상태 = 첫 장면 (멈춘 바탕) 에 적응. → X [n, B, 2, 7, 18]"""
        S, ybg = self.init_state(scene.cones(stims, t0, flip))
        P = self.p() if grad else {k: v.detach() for k, v in self.p().items()}
        keys = list(S); outs = []
        def seg(i0, *st):
            S_ = dict(zip(keys, st)); o = []
            for i in range(i0, min(i0 + chunk, n)):
                S_, r, _ = self.step(S_, scene.cones(stims, t0 + i * DT / 1000, flip), P, ybg); o.append(self.pool(r))
            return (torch.stack(o), *[S_[k] for k in keys])
        st = [S[k] for k in keys]
        for i0 in range(0, n, chunk):
            if grad: res = torch.utils.checkpoint.checkpoint(seg, i0, *st, use_reentrant=False)
            else:
                with torch.no_grad(): res = seg(i0, *st)
            outs.append(res[0]); st = list(res[1:])
        return torch.cat(outs)
