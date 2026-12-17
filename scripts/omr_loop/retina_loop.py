"""OMR 폐쇄 루프용 망막 (1-1단계): 물고기 위치·머리 방향 + 바닥 줄무늬(세계 좌표) → 5 ms 마다 RGC 252 채널.

망막 식은 scripts/visual_bptt/retina_v3_torch.py (고정, 학습 안 함) 를 그대로 쓰고, 장면만 바꿈:
  - Chen 장면은 물고기에 고정된 바닥 (코드 10 = 앞으로 흐름 등). 여기서는 바닥이 세계에 있고 물고기가 그 위를 움직임.
  - 광선의 바닥 교점 (물고기 기준 x 앞+, y 왼+, 단위 = 눈–바닥 높이) → 세계 좌표로 회전·이동 → 줄무늬 밝기.
  - 줄무늬: 세계 방향 θ (0 = 세계 +x, 반시계 +) 로 속도 V(단위/s) 이동, 주기 P 단위, 사각파 (Chen 과 같은 0.02–1.0).
  - 물고기 위치 mm → 단위: H_MM (눈–바닥 높이, mm) 으로 나눔 [가정].
묶음(batch): 물고기 B 마리를 눈 축에 쌓아 [2B, ...] 로 한 번에 계산 (망막 식은 앞 축에 무관).
출력 X [B, 2 눈(0 왼 1 오른, 해부학), 7 유형, 18 조각] — build_retina_inputs.py 의 pool 과 같은 순서.
망막 범위 (RET_HEMI=1, 기본): 원래 격자 고도 −90…+30°, 방위 0…164° (눈알의 약 1/4) → 고도 −90…+90°, 방위 0…180° (바깥쪽 반구 전체).
  식·간격(2°)은 같고 칸만 늘림 (60×82 → 90×90, 눈마다 RGC 7 종 × 8,100 = 56,700). 위쪽 시야는 어두운 주변(0.1).
  묶음 채널 18 조각은 원래와 같은 범위 (바닥 고도 < 0, 방위 0…164°) 로 계산 → 252 채널의 뜻은 그대로.
  다만 가장자리 흐림·looming 의 바닥 평균이 넓어진 칸까지 들어가므로 값이 원래 격자와 조금 다를 수 있음 (test 에서 차이 보고).
"""
import os
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/visual_bptt"))
import retina_v3_torch as R  # noqa: E402

HEMI = int(os.environ.get("RET_HEMI", "1"))
NAZ0 = 82                                     # 원래 방위 칸 수 (0…164°): 묶음 채널은 이 범위만
if HEMI:                                      # 모듈 전역을 바꿈 → _rays, Retina 가 늘어난 격자를 씀 (같은 프로세스 전체에 적용)
    R.NEL, R.NAZ = 90, 90
    R.EL = -89.0 + 2.0 * np.arange(R.NEL); R.AZ = 1.0 + 2.0 * np.arange(R.NAZ)

PEL, PAZ = 3, 6
H_MM = 5.0                     # 눈–바닥 높이 (mm) [가정]: 1 단위 = 5 mm
P_GRAT, V_GRAT = 2.0, 2.0      # Chen 장면과 같은 주기 2 단위, 속도 2 단위/s (≈ 1 Hz)


class BatchRetina(R.Retina):
    """원본 Retina.reset 이 눈 2 개로 고정 → 앞 축 크기를 I0 에서 받도록만 바꿈 (식은 같음)."""
    def reset(self, I0, settle_s=5.0):
        n = I0.shape[0]; z = torch.zeros(n, R.NEL, R.NAZ, device=self.dev)
        self.state = dict(v=I0.clone(), vb=I0.clone(), H=torch.zeros(n, 3, R.NEL, R.NAZ, device=self.dev), yp=torch.zeros_like(I0),
                          u50=z.clone(), u15=z.clone(), u80=z.clone(), J=torch.zeros(n, 3, R.NEL, R.NAZ, device=self.dev), Ed=z.clone(), A4=z.clone(), X4=z.clone())
        self.ybg = None
        for _ in range(int(settle_s * 1000 / R.DT)):
            self.step(I0)
        self.ybg = self.state["yp"].clone()
        for _ in range(int(1000 / R.DT)):
            self.step(I0)


class LoopRetina:
    def __init__(self, B, dev="cuda", bright=1.0, dark=0.02):
        self.B, self.dev = B, dev
        self.ray = R._rays(dev)                                    # [2 eye, 2 (x,y), 120, 164] 물고기 기준
        self.sky = torch.isnan(self.ray[:, 0])                    # [2, 120, 164]
        self.rx = torch.nan_to_num(self.ray[:, 0]); self.ry = torch.nan_to_num(self.ray[:, 1])
        self.ret = BatchRetina(dev)
        self.red = R.RED.to(dev)[None, :, None, None]
        self.bright, self.dark = bright, dark
        fr = int((R.EL < 0).sum())
        self.el_e = np.linspace(0, fr, PEL + 1).astype(int); self.az_e = np.linspace(0, NAZ0, PAZ + 1).astype(int)

    def luminance(self, X, Y, TH, theta, t, contrast=None, speed=V_GRAT, period=P_GRAT):
        """X, Y (mm), TH (rad, 물고기 머리 방향), theta (rad, 줄무늬 이동 방향), contrast ∈[0,1] — 모두 [B] 텐서. → [2B, 120, 164]"""
        if contrast is None: contrast = torch.ones_like(X)
        c, s = torch.cos(TH)[:, None, None, None], torch.sin(TH)[:, None, None, None]
        wx = X[:, None, None, None] / H_MM + c * self.rx[None] - s * self.ry[None]        # [B, 2, 120, 164]
        wy = Y[:, None, None, None] / H_MM + s * self.rx[None] + c * self.ry[None]
        ct, st = torch.cos(theta)[:, None, None, None], torch.sin(theta)[:, None, None, None]
        if torch.is_tensor(t): t = t[:, None, None, None]                    # 물고기마다 다른 시간(위상)
        ph = wx * ct + wy * st - speed * t
        sq = torch.sign(torch.sin(2 * math.pi * ph / period))
        mid, amp = (self.bright + self.dark) / 2, (self.bright - self.dark) / 2
        L = mid + amp * contrast[:, None, None, None] * sq
        L = torch.where(self.sky[None], 0.1, L)
        return L.reshape(2 * self.B, *L.shape[2:])

    def cone(self, L):
        L = F.avg_pool2d(L[:, None], 2)[:, 0]                     # [2B, 60, 82]
        return L[:, None] * self.red                              # [2B, 4, 60, 82]

    def pool(self, r):                                            # [2B, 7, 60, 82] → [B, 2, 7, 18]
        out = [r[:, :, self.el_e[i]:self.el_e[i + 1], self.az_e[j]:self.az_e[j + 1]].mean((2, 3)) for i in range(PEL) for j in range(PAZ)]
        return torch.stack(out, -1).reshape(self.B, 2, 7, PEL * PAZ)

    @torch.no_grad()
    def reset(self, settle_s=5.0):
        I0 = self.cone(torch.where(self.sky, 0.1, self.bright).repeat(self.B, 1, 1))   # 흰 바닥으로 적응 (Chen 처리와 같음)
        self.ret.reset(I0, settle_s)

    @torch.no_grad()
    def step(self, X, Y, TH, theta, t, contrast=None, full=False):
        if contrast is None: contrast = torch.ones_like(X)
        o = self.ret.step(self.cone(self.luminance(X, Y, TH, theta, t, contrast)))
        return (self.pool(o["r"]), o) if full else self.pool(o["r"])
