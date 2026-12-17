"""망막 v3 (S1–S4 상세 식, references/retina_v3_circuit_design.md) torch 구현 — 고정 망막, 연속값.
장면: Chen 2018 처럼 물고기 아래 바닥(확산판)에 빨간 프로젝터 영상. 눈마다 광선이 바닥에 닿는 점의 밝기 → 원뿔 4종 빛.
격자: 눈마다 고도 −90°(아래)…+30°, 방위 0°(앞)…163°(뒤), 2° 간격 (60×82). 1° 로 그려 2×2 평균.
층: 원뿔(광적응) → 수평 H1–H3(넓은 평균, 빼기 되먹임) → 양극 B1 ON지속, B2 ON일시, B3 OFF지속, B4 OFF일시
    → A1 방향(24/131/256°, 상대 차 상관) → looming(국소 OFF 일시 − 넓은 일시 억제) → RGC 7 종 발화율 r∈[0,1].
설계와 다른 점: looming 흥분 = B4(OFF 일시), 억제 = 바닥 전체 평균 일시 증가 ×4 — 국소적으로 어두워지는 물체에만 반응, 전체 어두워짐·줄무늬는 거름.\n방향 선택은 지연 억제 대신 상대 차 상관(균일 깜빡임에 0).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

DT = 5.0                                   # ms
NEL, NAZ = 60, 82
EL = -89.0 + 2.0 * np.arange(NEL)          # 칸 중심 (°)
AZ = 1.0 + 2.0 * np.arange(NAZ)
CONE = ("UV", "B", "G", "R")
RED = torch.tensor([0.0, 0.05, 0.3, 1.0])  # 빨간 프로젝터 원뿔별 빛 비율 [가정]
H_FISH = 1.0                                # 눈–바닥 높이 (단위)
STIM = {1: "PT R", 2: "PT L", 10: "OMR fwd", 9: "OMR back", 11: "OMR right", 12: "OMR left",
        0: "DF dark", 3: "white", 14: "loom L", 15: "loom R", 4: "grey"}
RGC_TYPES = ("ON sust", "OFF sust", "ON-OFF trans", "DS 24°", "DS 131°", "DS 256°", "loom")


def _rays(dev):
    """1° 표본 광선 → 바닥 교점 (x 앞+, y 왼+). 눈 0 = 왼눈, 1 = 오른눈."""
    el = np.deg2rad(-89.5 + np.arange(2 * NEL)); az = np.deg2rad(0.5 + np.arange(2 * NAZ))
    E, A = np.meshgrid(el, az, indexing="ij")
    out = []
    for side in (+1, -1):
        dx, dy, dz = np.cos(E) * np.cos(A), side * np.cos(E) * np.sin(A), np.sin(E)
        s = np.where(dz < -1e-3, -H_FISH / np.minimum(dz, -1e-3), np.nan)
        out.append(np.stack([dx * s, dy * s]))
    xy = torch.tensor(np.stack(out), dtype=torch.float32, device=dev)   # [2 eye, 2, 120, 164]
    return xy


def floor_pattern(code, t, x, y):
    """바닥 밝기 (0 어두움 … 1 밝음). t = 자극 시작 뒤 초. NaN 광선(위쪽)은 호출부에서 처리."""
    one = torch.ones_like(x)
    P, V = 2.0, 2.0                         # 줄무늬 주기 2 단위, 속도 2 단위/s (≈1 Hz) [가정]
    if code in (3, 4): return one * (1.0 if code == 3 else 0.5)
    if code == 0: return one * 0.02
    if code == 1: return torch.where(y > 0, 0.02, 1.0) * one      # PT R: 왼쪽 반 어둡게 → 밝은 오른쪽으로 [가정]
    if code == 2: return torch.where(y < 0, 0.02, 1.0) * one
    if code in (9, 10, 11, 12):
        ph = {10: x - V * t, 9: x + V * t, 12: y - V * t, 11: y + V * t}[code]   # fwd: 줄무늬가 앞으로 이동
        return 0.51 + 0.49 * torch.sign(torch.sin(2 * math.pi * ph / P))
    if code in (14, 15):                    # 어두운 원판이 옆 바닥(y=±1.5)에서 커짐, r = r0 /(1 − t/T)
        cy = 1.5 if code == 14 else -1.5
        r = min(0.1 / max(1 - t / 2.1, 0.03), 4.0)
        return torch.where((x ** 2 + (y - cy) ** 2) < r ** 2, 0.02, 1.0) * one
    raise ValueError(code)


class Scene:
    def __init__(self, dev):
        self.xy = _rays(dev); self.dev = dev
        self.sky = torch.isnan(self.xy[:, 0])

    def cone_catch(self, code, t):
        x = torch.nan_to_num(self.xy[:, 0]); y = torch.nan_to_num(self.xy[:, 1])
        L = floor_pattern(code, t, x, y)
        L = torch.where(self.sky, 0.1, L)                                # 위쪽 = 어두운 주변 [가정]
        L = F.avg_pool2d(L[:, None], 2)[:, 0]                            # [2, 60, 82]
        return L[:, None] * RED.to(self.dev)[None, :, None, None]       # [2 eye, 4 cone, 60, 82]


def gauss_kernel(sig_deg, dev):
    s = sig_deg / 2.0; n = int(math.ceil(3 * s)); xs = torch.arange(-n, n + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-xs ** 2 / (2 * s * s)); return k / k.sum()


def blur(z, k):
    """z [..., H, W] 분리 가우스, 가장자리 복제."""
    sh = z.shape; z = z.reshape(-1, 1, sh[-2], sh[-1]); n = (len(k) - 1) // 2
    z = F.conv2d(F.pad(z, (n, n, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    z = F.conv2d(F.pad(z, (0, 0, n, n), mode="replicate"), k.view(1, 1, -1, 1))
    return z.reshape(sh)


def lp(z, s, tau):
    return z + (1 - math.exp(-DT / tau)) * (s - z)


class Retina:
    # S1
    TC, TA, ALPHA, SIG0, TH = 20.0, 1000.0, 0.5, 0.05, 50.0
    M = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)  # H1 RGB, H2 GBUV, H3 BUV (cone order UV,B,G,R)
    FB = 0.5
    # S2
    W_BIP, B0 = 3.0, 0.1
    # S3
    DIRS = (24.0, 131.0, 256.0); KAP = (1.0, 0.5); DELTA = 4.0; TD = 100.0   # 설계의 지연 억제(Barlow–Levick) 대신 상대 차 상관(Reichardt), 최적 속도 ≈ Δ/τD
    # S4
    TAU_A, WX, THL = 20.0, 4.0, 0.08          # 측정: looming X−4Y 0.32, 줄무늬·깜빡임 ≤ 0.05
    # RGC 시그모이드 (기울기, 문턱) [가정, 손 조율]
    G_RGC = torch.tensor([8., 8., 5., 12., 12., 12., 40.]); TH_RGC = torch.tensor([.35, .45, .7, .25, .25, .25, .08])

    def __init__(self, dev):
        self.dev = dev
        self.floor = torch.tensor((EL < 0).astype(np.float32), device=dev)[:, None].expand(NEL, NAZ)[None]
        self.kH, self.kB, self.kR, self.kL, self.kW = (gauss_kernel(s, dev) for s in (8.0, 2.0, 4.0, 10.0, 30.0))
        self.Mn = (self.M / self.M.sum(1, keepdim=True)).to(dev)                    # H 입력 가중 (평균)
        self.Fb = (self.FB * self.M.T / self.M.sum(0)[:, None]).to(dev)             # [cone, H] 되먹임
        # 방향 이동용 표본 격자: E(x + nΔu_d)
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, NEL, device=dev), torch.linspace(-1, 1, NAZ, device=dev), indexing="ij")
        self.grids = []
        for d in self.DIRS:
            row = []
            for n in (1, 2):
                de, da = n * self.DELTA * math.cos(math.radians(d)), n * self.DELTA * math.sin(math.radians(d))
                row.append(torch.stack([gx + da / 2 * 2 / (NAZ - 1), gy + de / 2 * 2 / (NEL - 1)], -1))
            self.grids.append(row)
        self.state = None

    def _shift(self, E, grid):
        return F.grid_sample(E[:, None], grid.expand(E.shape[0], -1, -1, -1), padding_mode="border", align_corners=True)[:, 0]

    def reset(self, I0, settle_s=5.0):
        z = torch.zeros(2, NEL, NAZ, device=self.dev)
        self.state = dict(v=I0.clone(), vb=I0.clone(), H=torch.zeros(2, 3, NEL, NAZ, device=self.dev), yp=torch.zeros_like(I0),
                          u50=z.clone(), u15=z.clone(), u80=z.clone(), J=torch.zeros(2, 3, NEL, NAZ, device=self.dev), Ed=z.clone(), A4=z.clone(), X4=z.clone())
        self.ybg = None
        for _ in range(int(settle_s * 1000 / DT)):
            self.step(I0)
        self.ybg = self.state["yp"].clone()
        for _ in range(int(1000 / DT)):
            self.step(I0)

    @torch.no_grad()
    def step(self, I):
        S = self.state
        # S1 원뿔: 저역통과 + 광적응
        S["v"] = lp(S["v"], I, self.TC); S["vb"] = lp(S["vb"], S["v"], self.TA)
        y = S["v"] / (S["v"] + self.SIG0 + self.ALPHA * S["vb"])
        hin = torch.einsum("jk,ekhw->ejhw", self.Mn, S["yp"])
        S["H"] = lp(S["H"], blur(hin, self.kH), self.TH)
        yp = y - torch.einsum("kj,ejhw->ekhw", self.Fb, S["H"]); S["yp"] = yp
        c = yp - (self.ybg if self.ybg is not None else yp)
        # S2 양극
        u = blur(0.5 * c[:, 2] + 0.5 * c[:, 3], self.kB)
        S["u50"] = lp(S["u50"], u, 50.0); S["u15"] = lp(S["u15"], u, 15.0); S["u80"] = lp(S["u80"], u, 80.0)
        tr = S["u15"] - S["u80"]
        B1 = F.relu(self.B0 + self.W_BIP * S["u50"]); B3 = F.relu(self.B0 - self.W_BIP * S["u50"])
        B2 = F.relu(self.B0 + self.W_BIP * 3 * tr); B4 = F.relu(self.B0 - self.W_BIP * 3 * tr)
        # S3 방향 선택 (지연 억제)
        E = B2 + B4
        En = torch.stack([self._shift(E, row[0]) for row in self.grids], 1)          # E(x + Δu_d)
        S["Ed"] = lp(S["Ed"], E, self.TD); S["J"] = lp(S["J"], En, self.TD)           # 지연(저역통과) 신호
        D = blur(F.relu(S["Ed"][:, None] * En - E[:, None] * S["J"]), self.kR)      # 상대 차 상관: 균일 깜빡임 → 0
        # S4 looming
        S["A4"] = lp(S["A4"], B2 + B4, self.TAU_A); S["X4"] = lp(S["X4"], B4, self.TAU_A);
        X = blur(S["X4"], self.kL) - self.B0                                             # 국소 OFF 일시 (기저 뺀 값)
        Y = (F.relu(S["A4"] - 2 * self.B0) * self.floor).sum((1, 2), keepdim=True) / self.floor.sum((1, 2), keepdim=True)  # 바닥 전체 평균 일시 증가
        L = F.relu(X - self.WX * Y - self.THL)
        drive = torch.stack([blur(B1, self.kB), blur(B3, self.kB), blur(E, self.kB), D[:, 0], D[:, 1], D[:, 2], L], 1)   # [2, 7, H, W]
        g, th = self.G_RGC.to(self.dev)[:, None, None], self.TH_RGC.to(self.dev)[:, None, None]
        r = torch.sigmoid(g * (drive - th))
        return dict(I=I, y=y, H=S["H"], yp=yp, c=c, B1=B1, B2=B2, B3=B3, B4=B4, D=D, L=L, drive=drive, r=r)
