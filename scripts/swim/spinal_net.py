"""척수 망(Roussel 2021) 불러오기 + C++ 라이브러리 호출. L = 물고기의 해부학적 왼쪽."""
import ctypes as C
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[1]
z = np.load(R / "figures/_build/roussel_monet_net.npz", allow_pickle=True); T = ["MN", "dI6", "V0v", "V2a", "V1"]
c = lambda a, t: np.ascontiguousarray(a, t)
NET = dict(n=int(z["n"]), pre=c(z["pre"], np.int32), post=c(z["post"], np.int32), d=c(np.rint(z["delay_ms"] * 10), np.int32), w=c(z["w"], np.float32), gp=c(z["gpre"], np.int32), gq=c(z["gpost"], np.int32), gw=c(z["gw"], np.float32),
           par=c(z["params"], np.float32), inh=c(z["inh"], np.int32), type=c([T.index(t) for t in z["type"]], np.int32), side=c([0 if s == "L" else 1 for s in z["side"]], np.int32), k=c(z["k"], np.int32))
p = lambda a: a.ctypes.data_as(C.c_void_p)
def net_args():
    N = NET; return [N["n"], len(N["pre"]), p(N["pre"]), p(N["post"]), p(N["d"]), p(N["w"]), len(N["gp"]), p(N["gp"]), p(N["gq"]), p(N["gw"]), p(N["par"]), p(N["inh"]), p(N["type"]), p(N["side"]), p(N["k"])]
# 물리: 접선 점성 저항, 법선 점성 저항, 법선 압력 저항 계수 / 근육 이득, 몸 굽힘 시간상수(ms)
PRM = np.array([1.2, 8.0, 1.8, 0.8, 4.0])   # 저항 계수: baseline·loom0 영상으로 맞춤, loom1 에서 검증 (calibrate_physics.py)
def open_loop(dL, dR, prm=PRM):
    lib = C.CDLL(str(H / "libopen.so")); n = len(dL); log = np.zeros((n, 24), np.float32); mn = np.zeros((n, 2), np.int32); dL, dR, prm = c(dL, np.float32), c(dR, np.float32), c(prm, np.float64)
    lib.open_loop(n, *net_args(), p(dL), p(dR), p(prm), p(log), p(mn)); return log, mn
