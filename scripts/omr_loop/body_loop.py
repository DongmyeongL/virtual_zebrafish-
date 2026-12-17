"""1-3: 척수 + 몸 (C++) 을 물고기 B 마리 묶음으로 조금씩 진행. L = 해부학 왼쪽 (spinal_net 과 같음).
확인됨 (2026-12-11, test_open 같은 조건): 왼쪽 구동 > 오른쪽 → 머리 방향 TH 증가 = 왼쪽으로 회전.
뇌 → 척수 구동 (하행 세포 발화율 → V2a 구동) 은 drive_from_rates() 에 정의.
"""
import ctypes as C
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "swim"))
import spinal_net as SN  # noqa: E402

LIB = HERE / "libloopbody.so"
if not LIB.exists() or LIB.stat().st_mtime < (HERE / "loop_body.cpp").stat().st_mtime:
    _tmp = LIB.with_suffix(f".tmp{os.getpid()}.so")   # 새 파일로 만든 뒤 바꿔치기: 돌고 있는 다른 작업이 올린 .so 를 덮어쓰지 않음
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", f"-I{HERE.parent / 'swim'}", str(HERE / "loop_body.cpp"), "-o", str(_tmp)], check=True); os.replace(_tmp, LIB)
lib = C.CDLL(str(LIB))
lib.fish_new.restype = C.c_void_p
lib.fish_new.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 4 + [C.c_int] + [C.c_void_p] * 9 + [C.c_double] * 3
lib.fish_push.argtypes = [C.c_void_p] + [C.c_double] * 4
lib.fish_step.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
lib.fish_free.argtypes = [C.c_void_p]
lib.fish_spikes.argtypes = [C.c_void_p, C.c_void_p]
lib.fish_set_v3.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
lib.fish_set_torque.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
lib.fish_step_t.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 5
# 토크 몸 + 근육 2 기본값 [kappa0 (nN·mm/rad), tauc (s), tau_r (ms), tau_d (ms), K, n, Fmax (nN/mm²), kexp (강성 단면 지수)] — fit_muscle.py 로 학습한 값이 있으면 그것을 씀
TP0 = np.array([1e5, 2e-3, 2.0, 10.0, 1.0, 2.0, 4e5, 0.5])
def torque_params():
    f = HERE.parents[1] / "data/omr_loop/muscle_fit.json"
    if f.exists():
        import json; return np.array(json.load(open(f))["tp"])
    return TP0.copy()
# V3 몸 매개변수 (handoff; 영상 재현으로만 검증, 척수→관절 연결은 미검증)
V3_P = np.array([2.50105892660384, 17.29430024959503, 1.5672818577993897, 1.6559554158865646, 0.5109361947584227, 0.5812085957178027])
V3_MUSCLE_G = 1.2   # G 훑기 (G 0.8–3.2, tb 2/4 ms): G 1.2, tb 4 ms → 끝각 1.01–1.08 rad (실제 직진 1.0), 속도 5–11 mm/s (실제 IQR 4.4–13.5, 맞추지 않은 확인값)
def v3_geometry(which="fish100"):
    """g[59]. fish100 = 검증된 개체 기하 (individual_geometry.json), mesh = Fish1 메시에서 잰 값 (mesh_geometry_v3.json)"""
    import json; R = HERE.parents[1]
    if which == "mesh": return np.array(json.load(open(R / "data/omr_loop/mesh_geometry_v3.json"))["g"])
    d = json.load(open(R / "data/behavior_datasets/tail_physics_reference/head_tail_v3/individual_geometry.json"))["100"]
    return np.array([d["head_length_mm"], d["tail_length_mm"]] + d["width_mm"] + d["tissue_height_prior_mm"] + d["hydrodynamic_height_prior_mm"], float)
STIM0 = 2.89                    # Roussel 원본의 V2a 일정 구동 (정상 헤엄)
COL = ["X", "Y", "TH", "vx", "vy", "E", "vF", "tipY"]


class BodyBatch:
    def __init__(self, B, X0=None, Y0=None, TH0=None, prm=SN.PRM, threads=None, body=None, tp=None):
        self.body = body or os.environ.get("BODY", "old")       # old | v3 | v3mesh | v3cal
        prm = np.array(prm, np.float64)
        if self.body == "v3cal": prm[3] = V3_MUSCLE_G             # 근육 이득만 V3 몸에 맞춤 (body_v3_check: 꼬리 끝각 → 실제 직진 bout)
        self.B = B; self.prm = np.ascontiguousarray(prm, np.float64)
        X0 = np.zeros(B) if X0 is None else X0; Y0 = np.zeros(B) if Y0 is None else Y0; TH0 = np.zeros(B) if TH0 is None else TH0
        a = SN.net_args()
        self.h = [lib.fish_new(*a, SN.p(self.prm), float(X0[i]), float(Y0[i]), float(TH0[i])) for i in range(B)]
        if self.body != "old":
            P = np.ascontiguousarray(V3_P); G = np.ascontiguousarray(v3_geometry("mesh" if self.body == "v3mesh" else "fish100"))
            if self.body == "torque":                              # 관절 토크 몸 + 근육 2. tp: [B, 8] 또는 [8]
                TP = np.broadcast_to(np.asarray(torque_params() if tp is None else tp, np.float64).reshape(-1, 8), (B, 8)).copy(order="C")
                for i, h in enumerate(self.h): lib.fish_set_torque(h, SN.p(P), SN.p(G), SN.p(np.ascontiguousarray(TP[i])))
            else:
                for h in self.h: lib.fish_set_v3(h, SN.p(P), SN.p(G))
        self.ex = ThreadPoolExecutor(threads or min(B, os.cpu_count() or 32))
        self.state = np.zeros((B, 24), np.float32); self.state[:, 0], self.state[:, 1], self.state[:, 2] = X0, Y0, TH0

    def step(self, dL, dR, n_ms, torque=False):
        """dL, dR: [B] (n_ms 동안 일정) 또는 [B, n_ms]. → log [B, n_ms, 24], mn [B, n_ms, 2]"""
        dL = np.broadcast_to(np.asarray(dL, np.float32).reshape(self.B, -1), (self.B, n_ms)).copy(order="C")
        dR = np.broadcast_to(np.asarray(dR, np.float32).reshape(self.B, -1), (self.B, n_ms)).copy(order="C")
        log = np.zeros((self.B, n_ms, 24), np.float32); mn = np.zeros((self.B, n_ms, 2), np.int32); tq = np.zeros((self.B, n_ms, 15)) if torque else None
        def one(i):
            lib.fish_step_t(self.h[i], n_ms, SN.p(dL[i]), SN.p(dR[i]), SN.p(log[i]), SN.p(mn[i]), SN.p(tq[i]) if torque else None)
        list(self.ex.map(one, range(self.B)))
        self.state = log[:, -1].copy(); return (log, mn, tq) if torque else (log, mn)

    def push(self, i, dx, dy, nx, ny):
        """미로 벽: 물고기 i 머리 끝을 (dx, dy) 밀고 법선 (nx, ny) 반대로 들어가던 운동량을 없앰 (V3 몸만)"""
        lib.fish_push(self.h[i], float(dx), float(dy), float(nx), float(ny)); self.state[i, 0] += dx; self.state[i, 1] += dy

    def spikes(self, i=0):
        """물고기 i 의 척수 세포별 스파이크 수 (마지막 호출 뒤), [n] — 보기용"""
        out = np.zeros(SN.NET["n"], np.int32); lib.fish_spikes(self.h[i], SN.p(out)); return out

    def close(self):
        for h in self.h: lib.fish_free(h)
        self.h = []; self.ex.shutdown()

    def __del__(self):
        if getattr(self, "h", None): self.close()


def drive_from_rates(rL, rR, r_ref, gain=1.0, dmax=6.0):
    """하행 세포 평균 발화율 (Hz) → 척수 V2a 구동. 기준 발화율 r_ref 에서 정상 헤엄 구동 STIM0, 위쪽 포화 dmax [모델 가정]."""
    f = lambda r: dmax * np.tanh(gain * STIM0 * np.maximum(r, 0) / r_ref / dmax)
    return f(rL), f(rR)
