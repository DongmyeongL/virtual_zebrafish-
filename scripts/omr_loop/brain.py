"""Fish1 시각→하행 부분망 뇌 (subnet_K4, 13,943 LIF 세포). 학습(창 단위, lif_edge CUDA 커널)과 폐쇄 루프(1 ms 씩, torch 희소 곱) 둘 다.

식 (커널과 같음, dt = 1 ms):
  u = (1−am)v + am·(I + Σ_e w_e s_pre(e)),  z = [u > 1],  v = u − z,  x = (1−ar)x + ar·8z,  s = (1−ai)s + ai·x
  am = dt/τm (20 ms), ai = dt/τs (10 ms), ar = dt/τr (2 ms)  [가정, 모든 세포 같음]
연결 w_e = 부호(보내는 세포 E/I; 억제는 −G_INH) · G_W · c_e · exp(θ_e)
  c_e = Fish1 측정 연결은 시냅스 수 (net 의 w / 6), 거리 규칙 보충 연결은 3.8/6 (원래 비율 유지);  θ_e 학습 (초기 0)
입력 I_n(t) = G_IN · Σ_k A[g_n, k] · Σ_p X[t, 눈_n, k, p] · RF[n, p] + b_n + σ·잡음
  X = 망막 묶음 채널 (5 ms 칸, 7 유형 × 18 조각, 1 ms 단계에서는 5 번 반복), 눈_n = 반대쪽 눈, RF = subnet 의 가우스 수용장
  (hp=True 이면 X 대신 X − xbase (회색 화면 평균), A 부호 있음)
  g_n = 입력 영역 (0 시개, 1 AF9, 2 다른 AF; 입력 없는 세포는 0), A = softplus(a) ≥ 0, b_n 학습
읽기: 하행 세포 (왼 cmdL / 오른 cmdR) 의 발화율 (τ 50 ms 평활, Hz) → body_loop.drive_from_rates
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import lif_edge as LE  # noqa: E402

DT = 1.0; AM, AI, AR = DT / 20, DT / 10, DT / 2; TAU_RATE = 50.0; AC = DT / TAU_RATE
SUB = 5                         # 망막 칸 하나 = 뇌 1 ms × 5
GROUPS = ("tectum", "AF9", "AF other")


class Brain(nn.Module):
    def __init__(self, G_W=0.3, G_IN=1.0, A0=1.0, B0=0.0, sigma=0.3, G_INH=1.0, net="subnet_K4", dev="cuda", hp=False, B_IN=None):
        """hp=True (v4): 망막 입력에서 회색 화면 평균 xbase 를 뺀 변화분만 넣고 (적응), 유형 가중치 A 는 부호 있음 (A = a).
        B_IN: 입력 세포 기저 b 초기값 (없으면 B0)."""
        super().__init__()
        d = np.load(ROOT / f"data/omr_loop/{net}.npz", allow_pickle=True)
        self.NV = NV = len(d["inh"]); self.NP = NP = (NV + 255) // 256 * 256; self.dev = dev
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), device=dev, dtype=dt)
        self.pre, self.post = t(d["pre"], torch.long), t(d["post"], torch.long)
        c = np.where(d["kind"] == 2, 3.8 / 6.0, d["w"] / 6.0)           # kind 2 거리 규칙, 1 실측, 3 Kunst 기반 (model_v2)
        self.register_buffer("c", t(c)); self.register_buffer("sgn", t(np.where(d["inh"][d["pre"]] > 0, -G_INH, 1.0)))   # 억제 연결은 G_INH 배
        self.E = LE.EdgeCSR(self.pre, self.post, NP)
        self.G_W, self.G_IN, self.sigma = G_W, G_IN, sigma
        self.v2 = os.environ.get("GROUPED", "0") == "1"                      # model_v2: 묶음 세기 (coarse + fine), 묶음 bias, 입력 영역 6 개
        if self.v2:
            gg = np.load(ROOT / f"data/model_v2/groups_{net}.npz"); self.nC, self.nF = int(gg["gc"].max()) + 1, int(gg["gf"].max()) + 1
            self.gc, self.gf = t(gg["gc"], torch.long), t(np.where(gg["gf"] >= 0, gg["gf"], self.nF), torch.long)
            self.theta = nn.Parameter(torch.zeros(self.nC + self.nF, device=dev)); bgi = np.concatenate([gg["bg"], np.full(NP - NV, gg["bg"].max() + 1)]); self.bgi = t(bgi, torch.long); self.bg = nn.Parameter(torch.zeros(int(bgi.max()) + 1, device=dev))
        else:
            self.theta = nn.Parameter(torch.zeros(len(c), device=dev))
        self.hp = hp
        self.NG = 6 if self.v2 else 3
        self.a = nn.Parameter(torch.full((self.NG, 7), A0 if hp else math.log(math.expm1(A0)), device=dev))
        self.register_buffer("xbase", torch.zeros(2, 7, 18, device=dev))
        self.b = nn.Parameter(torch.full((NP,), B0, device=dev)); self.b0 = B0
        area = d["in_area"].astype(str); g = np.where(area == "AF9", 1, np.where(np.char.startswith(area, "AF"), 2, 0))
        if self.v2: g = np.select([area == "AF9", (area == "AF4") | (area == "AF1"), area == "AF5", area == "AF6", np.char.startswith(area, "AF")], [1, 2, 3, 4, 5], 0)   # AF1 (G5W1 부터) 은 AF4 묶음 = ON 만
        self.register_buffer("grp", t(g, torch.long))
        self.register_buffer("isin", t(d["is_in"].astype(np.float32)))
        self.register_buffer("eye", t(d["in_eye"], torch.long))
        self.register_buffer("RF", t(d["RF"]))                                # [NV, 18]
        # AFMASK=M1|M2 (criteria_retina_af_mask.json): [시개, AF9, AF4, AF5, AF6, 다른 AF(=AF8)] x [ON, OFF, ON-OFF, DS x3, loom] 허용 칸. AF7 은 입력 없음
        self.afm = None
        if os.environ.get("AFMASK"):
            assert self.v2
            m = np.array([[1] * 7, [1, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0], [0, 1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 1]], np.float32)
            if os.environ["AFMASK"] == "M2": m[4, 3:6] = 1
            self.afm = t(m); self.RF[t(np.where(area == "AF7")[0], torch.long)] = 0.0
        self.dsw = t(d["ds_w"]) if "ds_w" in d.files else None               # sc2_f50_AF2L: 시개 세포마다 방향 유형 3 종을 받는 세기 (SFGS1 몫). 없으면 예전과 같음
        # sc2_f50_AFD: 방향을 받는 세포마다 선호 유형 하나 (make_afd.py). 세 유형을 다 받던 때와 평균이 같게 3 배
        self.dsp = t(d["ds_pref"], torch.long) if "ds_pref" in d.files else None; self.af5w = t(d["af5_w"]) if "af5_w" in d.files else None
        # sc2_f50_G3 (make_g3.py): ds_surr = 시개 방향 입력에서 빼는 온 화면 평균의 몫 (넓은 무늬 억제), ds_tie = 시개 방향 입력 세기를 AF5 와 같은 값으로 묶음. 없으면 예전과 같음
        self.dsk = float(d["ds_surr"]) if "ds_surr" in d.files else 0.0; self.dst = bool(d["ds_tie"]) if "ds_tie" in d.files else False
        self.ska = bool(d["surr_all"]) if "surr_all" in d.files else False        # sc2_f50_G5 (make_g5.py): 온 화면 억제를 시개의 ON, OFF, ON-OFF 입력에도 (loom 은 제외)
        self.cmdL, self.cmdR = t(d["cmdL"], torch.long), t(d["cmdR"], torch.long)
        self.pad = torch.zeros(NP, device=dev, dtype=torch.bool); self.pad[NV:] = True
        # 세포 유형별 시간상수 (EITAU=1): 억제 세포 τm 10 ms, 억제 시냅스 감쇠 20 ms [가정: 포유류 빠른 발화 사이신경세포·GABA_A 범위, Fish1 실측 없음]
        self.eitau = os.environ.get("EITAU", "0") == "1"
        if self.eitau:
            ih = torch.zeros(NP, device=dev, dtype=torch.bool); ih[:NV] = t(d["inh"]) > 0
            self.AMv = torch.where(ih, torch.full((NP,), DT / 10, device=dev), torch.full((NP,), AM, device=dev))
            self.AIv = torch.where(ih, torch.full((NP,), DT / 20, device=dev), torch.full((NP,), AI, device=dev))
        else:
            self.AMv, self.AIv = AM, AI
        # LTAU=1: 흥분/억제별 τm, τs 학습 (criteria_v3_plan amendment_4). lt = [τm 공통 E, I | τs 공통 E, I], ltr = 영역 (좌우 합침) x E/I 차이. 시작 20, 10 ms
        self.ltau = os.environ.get("LTAU", "0") == "1"
        if self.ltau:
            assert not self.eitau
            rg = np.unique([r[2:] for r in d["region"].astype(str)], return_inverse=True); self.tau_regions = rg[0].tolist(); nR = len(rg[0]); ih = (d["inh"] > 0).astype(int)
            self.tg0 = t(np.r_[ih, np.zeros(NP - NV, int)], torch.long); self.tg1 = t(np.r_[rg[1].ravel() * 2 + ih, np.zeros(NP - NV, int)], torch.long)
            self.lt = nn.Parameter(torch.zeros(2, 2, device=dev)); self.ltr = nn.Parameter(torch.zeros(2, nR * 2, device=dev))
        # GSTIM=n: 자극별 영역 흥분성 gs [n 자극, 묶음] (amendment_12). 칼슘 자극 때만 bg 에 더함. 폐쇄 루프 행동에는 안 씀
        self.nst = int(os.environ.get("GSTIM", "0")); self.ext_now = None
        if self.nst: assert self.v2; self.gs = nn.Parameter(torch.zeros(self.nst, len(self.bg), device=dev))
        self.gsc = os.environ.get("GSC", "0") == "1"                             # GSC=1: gs 의 자극 평균을 0 으로 (amendment_13)
        # LOOMG=x: 망막 looming 채널의 기저 위 변화분을 x 배 (amendment_13). 줄무늬에서는 변화분이 거의 0
        self.loomg = float(os.environ.get("LOOMG", "1")); self.LOOM0 = 0.039154
        # SLOW=x: 느린 공통 변동 (OU, τ SLOW_TAU s, 표준편차 x). 뇌 공통 절반 + 영역별 (좌우 같음) 절반. 100 ms 마다 새 값. 학습·폐쇄 루프·칼슘 모두에 들어감
        self.slow = float(os.environ.get("SLOW", "0")); self.slow_a = math.exp(-0.1 / float(os.environ.get("SLOW_TAU", "5")))
        if os.environ.get("SLOW") or os.environ.get("SLOWP"): assert self.ltau; self.slow_reg = self.tg1 // 2; self.nsr = int(self.slow_reg.max()) + 1
        # SLOWP=x: 칼슘 영역 (C152) 마다 독립인 느린 변동 (같은 OU, 표준편차 x, 좌우도 따로) (amendment_15). SLOWP 가 없으면 난수 순서도 예전과 같음
        self.slowp = float(os.environ.get("SLOWP", "0")); self.nsp = 0
        if os.environ.get("SLOWP"):
            p_ = np.load(ROOT / "data/neural_fit/parcels_C152.npz", allow_pickle=True)["fish1_parcel"]; assert len(p_) == NV; p_ = np.r_[p_, np.full(NP - NV, -1)]; p_ = np.where(p_ >= 0, p_, 152 + self.slow_reg.cpu().numpy()); self.slow_par = t(p_, torch.long); self.nsp = int(p_.max()) + 1
        if B_IN is not None:
            with torch.no_grad(): self.b[:NV][self.isin.bool()] = B_IN

    def edge_theta(self):
        """연결마다의 log 세기. v2: coarse 묶음 + fine 묶음 (작은 묶음은 coarse 만)."""
        if not self.v2: return self.theta
        return self.theta[:self.nC][self.gc] + torch.cat([self.theta[self.nC:], self.theta.new_zeros(1)])[self.gf]

    def tau_ms(self):
        """세포별 (τm, τs) ms: 로그 척도, 범위 [5, 60], [2, 60] 안 (sigmoid). 학습값 0 = 20, 10 ms."""
        o = []
        for i, (lo, hi, x0) in enumerate(((5.0, 60.0, 20.0), (2.0, 60.0, 10.0))):
            L = math.log(hi / lo); f0 = math.log(x0 / lo) / L; c0 = math.log(f0 / (1 - f0)); sl = 1 / (L * f0 * (1 - f0))     # sl: 0 근처에서 학습값 = log τ 변화
            o.append(lo * torch.exp(L * torch.sigmoid(c0 + sl * (self.lt[i][self.tg0] + self.ltr[i][self.tg1]))))
        return o

    def alphas(self):
        if not self.ltau: return self.AMv, self.AIv
        m, s = self.tau_ms(); return DT / m, DT / s

    def w(self):
        return self.sgn * self.G_W * self.c * torch.exp(self.edge_theta().clamp(-6, 3))

    def bias(self):
        return self.b + self.bg[self.bgi] if self.v2 else self.b

    def ext(self, st):
        """st [n] 자극 번호 (-1 = 보류 자극: 0) → 세포별 추가 입력 [n, NP]"""
        gs = self.gs - self.gs.mean(0, keepdim=True) if self.gsc else self.gs
        return torch.cat([gs, gs.new_zeros(1, gs.shape[1])])[st][:, self.bgi]

    def slow_next(self, z, gen):
        """OU 한 칸 (100 ms). z [B, 1 + 영역] (분산 1), None 이면 정상 분포에서 시작"""
        e = torch.randn((self.B_slow, 1 + self.nsr + self.nsp), device=self.dev, generator=gen)
        return e if z is None else self.slow_a * z + math.sqrt(1 - self.slow_a ** 2) * e

    def slow_in(self, z):
        """z [..., 1 + 영역 (+ 칼슘 영역)] → 세포 입력 [..., NP]"""
        o = self.slow * math.sqrt(0.5) * (z[..., :1] + z[..., 1:1 + self.nsr])[..., self.slow_reg]
        return o + self.slowp * z[..., 1 + self.nsr:][..., self.slow_par] if self.nsp else o

    def slow_on(self): return torch.is_tensor(self.slow) or self.slow > 0 or self.nsp > 0

    def theta_reg(self):
        """세기 벌점. v2: coarse 1 배, fine 3 배, 세포별 bias 의 시작값에서 벗어남 0.3 배."""
        if not self.v2: return (self.theta ** 2).mean()
        return (self.theta[:self.nC] ** 2).mean() + 3 * (self.theta[self.nC:] ** 2).mean() + 0.3 * ((self.b - self.b0) ** 2).mean()

    def A(self):
        A = self.a if self.hp else F.softplus(self.a)
        return A if self.afm is None else A * self.afm

    def drive_in(self, X):
        """X [T5, B, 2, 7, 18] 망막 묶음 → 세포 입력 [T5, B, NP] (잡음·bias 없음)"""
        T5, B = X.shape[:2]
        if self.loomg != 1: X = torch.cat([X[..., :6, :], self.LOOM0 + self.loomg * (X[..., 6:, :] - self.LOOM0)], -2)
        X = X - self.xbase
        out = torch.zeros(T5, B, self.NP, device=self.dev)
        A = self.A()                                                          # [3 묶음, 7 유형]
        if self.dsp is not None: AD = A; A = torch.cat([A[:, :3], torch.zeros_like(A[:, 3:6]), A[:, 6:]], 1)      # 방향 유형은 아래에서 세포마다 따로
        if not hasattr(self, "_eg"):                                          # (눈, 입력 묶음) 별 입력 세포 번호
            self._eg = [[torch.where((self.eye == e) & (self.grp == g) & (self.isin > 0))[0] for g in range(self.NG)] for e in (0, 1)]
        for e in (0, 1):
            Y = torch.einsum("tbkp,gk->tbgp", X[:, :, e], A)                  # 유형 먼저 합침 [T5, B, 3, 18] (메모리 작음; 식은 같음)
            if self.ska: Y = torch.cat([Y[:, :, :1] - self.dsk * torch.einsum("tbkp,k->tbp", X[:, :, e, :3], A[0, :3]).mean(-1)[:, :, None, None], Y[:, :, 1:]], 2)
            for g in range(self.NG):
                m = self._eg[e][g]
                if len(m): out[:, :, m] = self.G_IN * torch.einsum("tbp,np->tbn", Y[:, :, g], self.RF[m])
                if len(m) and g == 0 and self.dsw is not None and self.dsp is None:                # 시개: 방향 몫에서 (1 - ds_w) 를 뺌
                    out[:, :, m] = out[:, :, m] - self.G_IN * torch.einsum("tbp,np->tbn", torch.einsum("tbkp,k->tbp", X[:, :, e, 3:6], A[0, 3:6]), self.RF[m] * (1 - self.dsw[m])[:, None])
        if self.dsp is not None:
            if not hasattr(self, "_dg"):                                      # (눈, 시개 0 / AF5 3, 유형, 세포, 몫)
                wt = {0: self.dsw * (self.grp == 0), 3: self.af5w}; self._dg = [(e, g, q, m, wt[g][m]) for e in (0, 1) for g in (0, 3) for q in range(3) for m in [torch.where((self.eye == e) & (self.isin > 0) & (wt[g] > 0) & (self.dsp == q))[0]] if len(m)]
            for e, g, q, m, v in self._dg:
                x_ = X[:, :, e, 3 + q]
                if g == 0 and self.dsk: x_ = x_ - self.dsk * x_.mean(-1, keepdim=True)
                out[:, :, m] = out[:, :, m] + 3 * self.G_IN * AD[3 if self.dst else g, 3 + q] * torch.einsum("tbp,np->tbn", x_, self.RF[m] * v[:, None])
        return out

    def current(self, X, seed=0):
        """1 ms 단계 입력 [T5·SUB, B, NP]: 망막 칸 반복 + bias + 잡음, 채움 칸은 −100."""
        Iin = self.drive_in(X).repeat_interleave(SUB, 0)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        I = Iin + self.bias() + self.sigma * torch.randn(Iin.shape, device=self.dev, generator=g)
        return torch.where(self.pad, torch.full_like(I, -100.0), I)

    def run(self, I, T0=0):
        """창 단위 (학습용): I [T, B, NP] → 발화율 trace CA [T/SUB, B, NP] (Hz), 스파이크 수 [B, NP]"""
        assert not self.ltau
        CA, NSP = LE.LIFEdge.apply(I, self.w(), self.E, SUB, T0, self.AMv, self.AIv, AR, AC)
        return CA * (1000.0 / TAU_RATE), NSP

    def run5(self, X, seed=0, T0=0, want_cnt=False, st=None):
        """전체 Fish1 용 (lif_big 커널): X [T5, B, 2, 7, 18] 망막 → 발화율 CA [T5, B, NP] (Hz), CNT (5 ms 칸 스파이크 수, 선택), NSP.
        1 ms 잡음은 커널 안 해시 (seed). 커널 한 번 B ≤ 4 → 4 개씩 나눠 이어 붙임."""
        import lif_big as LB
        if not hasattr(self, "EB"): self.EB = LB.BigCSR(self.pre, self.post, self.NP)
        I5 = self.drive_in(X) + self.bias()
        if st is not None:                                                    # st [T5] 자극 번호 → 자극별 영역 입력
            u_, iv_ = torch.unique(st, return_inverse=True); I5 = I5 + self.ext(u_)[iv_][:, None]
        if self.slow_on():
            gs_ = torch.Generator(device=self.dev).manual_seed(seed + 7_000_003); self.B_slow = I5.shape[1]; z, zz = None, []
            for _ in range((I5.shape[0] + 19) // 20): z = self.slow_next(z, gs_); zz.append(z)
            I5 = I5 + self.slow_in(torch.stack(zz)).repeat_interleave(20, 0)[:I5.shape[0]]
        I5 = torch.where(self.pad, torch.full_like(I5, -100.0), I5)
        T = I5.shape[0] * SUB; outs = []; AM_, AI_ = self.alphas()
        for c0 in range(0, I5.shape[1], 4):
            Ic = I5[:, c0:c0 + 4]
            if Ic.shape[1] == 3: Ic = torch.cat([Ic, Ic[:, :1]], 1)          # B ∈ {1, 2, 4}
            CA, CNT, NSP = LB.LIFBig.apply(Ic.contiguous(), self.w(), self.EB, T, SUB, SUB, T0, AM_, AI_, AR, AC, self.sigma, seed * 1000 + c0, want_cnt)
            k = min(4, I5.shape[1] - c0); outs.append((CA[:, :k], CNT[:, :k] if want_cnt else None, NSP[:k]))
        CA = torch.cat([o[0] for o in outs], 1) * (1000.0 / TAU_RATE)
        CNT = torch.cat([o[1] for o in outs], 1) if want_cnt else None
        return CA, CNT, torch.cat([o[2] for o in outs], 0)

    def cmd_rates(self, R):
        return R[..., self.cmdL].mean(-1), R[..., self.cmdR].mean(-1)

    # ---- 폐쇄 루프 (1 ms 씩, 기울기 없음) ----
    @torch.no_grad()
    def loop_init(self, B, seed=0):
        W = self.w().detach()
        if self.ltau: self.AMv, self.AIv = (x.detach() for x in self.alphas())
        self.WT = torch.sparse_coo_tensor(torch.stack([self.post, self.pre]), W, (self.NP, self.NP)).coalesce().to_sparse_csr()
        z = torch.zeros(B, self.NP, device=self.dev)
        self.st = dict(v=z.clone(), s=z.clone(), x=z.clone(), ca=z.clone())
        self.gen = torch.Generator(device=self.dev).manual_seed(seed); self.B = B
        self.gen_s = torch.Generator(device=self.dev).manual_seed(seed + 7_000_003); self.B_slow = B; self.zs = None; self.ks = 0

    @torch.no_grad()
    def loop_step(self, Xframe):
        """Xframe [B, 2, 7, 18] (망막 5 ms 칸 하나) → 뇌 5 ms 진행, 반환: 발화율 [B, NP] (Hz), 스파이크 수 [B, NP]"""
        S = self.st; Iin = self.drive_in(Xframe[None])[0] + self.bias()
        if self.ext_now is not None: Iin = Iin + self.ext_now
        if self.slow_on():
            if self.ks % 20 == 0: self.zs = self.slow_next(self.zs, self.gen_s); self.slow_I = self.slow_in(self.zs)
            self.ks += 1; Iin = Iin + self.slow_I
        nsp = torch.zeros(self.B, self.NP, device=self.dev)
        for _ in range(SUB):
            I = Iin + self.sigma * torch.randn(Iin.shape, device=self.dev, generator=self.gen)
            I = torch.where(self.pad, torch.full_like(I, -100.0), I)
            syn = (self.WT @ S["s"].T).T
            u = (1 - self.AMv) * S["v"] + self.AMv * (I + syn); z = (u > 1).float(); S["v"] = u - z
            S["x"] = (1 - AR) * S["x"] + AR * 8 * z; S["s"] = (1 - self.AIv) * S["s"] + self.AIv * S["x"]; S["ca"] = (1 - AC) * S["ca"] + z
            nsp += z
        return S["ca"] * (1000.0 / TAU_RATE), nsp
