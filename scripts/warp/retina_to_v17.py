"""a88: 망막 v3 (retina_w, 핵심 값 23 개) 를 V17 의 AF 무리별 자극 입력 c_E A[s,g] v_s(t) 에 맞춤.
실행 (env_v14 python): COND=F|T|T0 ITER=… python scripts/warp/retina_to_v17.py TAG
  F  = 망막 고정, 무리별 유형 가중치 W 만 (M1 마스크)
  T  = 망막 23 값 + W (M1)  — 주 결과
  T0 = 망막 + W, 마스크 없음 (참고)
출력: VZ/warp/retina_v17/{TAG}.pt (망막 u, W), {TAG}.npz (목표·모델 곡선, 망막 유형 변화), {TAG}.json (P1-P3, R1-R3 값)
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts/warp"))
import retina_w as RW

TAG = sys.argv[1]; COND = os.environ.get("COND", "T"); ITER = int(os.environ.get("ITER", 60)); dev = "cuda"
VZ = Path(os.environ.get("VZ_WORK", str(ROOT / "work"))); OUT = VZ / "warp/retina_v17"; OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

# ---------- 목표: V17 자극 입력 ----------
ext = torch.load(VZ / "warp/s3/A87V17_it150.pt", map_location="cpu", weights_only=False)["ext"]
A = ext["A"].numpy(); AI = ext["AI"].numpy(); cE = float(np.exp(ext["LCE"])); cI = float(np.exp(ext["LCI"]))
MJ = json.load(open(ROOT / "data/model_v2/warp/mou_par_stim_lit_raw.json"))["S1"]["params"]
D, DL, TU = np.array(MJ["D"]), float(MJ["d"]), float(MJ["tu"])
GK = [str(g) for g in np.load(VZ / "warp/mou/mou_par_stim_lit_raw.npz", allow_pickle=True)["GK"]]
T0S, T1S = -1.0, 6.0; NT = int(round((T1S - T0S) / 0.005)); tt = T0S + 0.005 * np.arange(NT)
KER = (0.005 / TU) * (1 - 0.005 / TU) ** np.arange(int(6 * TU / 0.005))        # vcurve 와 같은 1 차 저역 (a = dt/τ)
SH = int(round(DL / 0.005))


def filt(x):
    """x [..., NT] → 지연 DL + 저역 (인과). torch."""
    x = F.pad(x, (SH, 0))[..., :x.shape[-1]]
    k = torch.tensor(KER[::-1].copy(), device=x.device, dtype=x.dtype); sh = x.shape
    y = F.conv1d(F.pad(x.reshape(-1, 1, sh[-1]), (len(KER) - 1, 0)), k.view(1, 1, -1))
    return y.reshape(sh)


box = np.stack([1 / (1 + np.exp(-tt / .05)) / (1 + np.exp(-(D[s] - tt) / .05)) for s in range(8)])      # 상자 (지연 전)
VS = filt(torch.tensor(box, dtype=torch.float64)).numpy()                                                   # [8, NT] = v_s(t)
TGT = torch.tensor(cE * A[:, :, None] * VS[:, None], device=dev, dtype=torch.float32)                       # [8, 14, NT]
TGI = cI * AI[:, :, None] * VS[:, None]
KEEP = np.array([not g.startswith("AF7") for g in GK]); KP = torch.tensor(KEEP, device=dev)
WIN = (tt >= 0.7) & (tt < 4.7)

# ---------- 무리별 수용장 평균 ----------
d = np.load(ROOT / "data/omr_loop/sc2_f50_G5WK.npz", allow_pickle=True)
isin = d["is_in"] > 0; ia = d["in_area"].astype(str); ie = d["in_eye"]; RF = d["RF"]; dp = d["ds_pref"]; dsw = d["ds_w"]; a5 = d["af5_w"]
RFB = np.zeros((14, 7, 18), np.float32); EYE = np.zeros(14, int)
for k, g in enumerate(GK):
    ar, e = g.rsplit("_", 1); EYE[k] = int(e); m = np.where(isin & (ia == ar) & (ie == int(e)))[0]
    if not len(m): continue
    tw = np.ones((len(m), 7), np.float32)
    w = dsw[m] if ar == "tectum" else (np.where(a5[m] > 0, a5[m], 1.0) if ar == "AF5" else np.ones(len(m)))
    for q in range(3): tw[:, 3 + q] = np.where(dp[m] >= 0, 3 * w * (dp[m] == q), w)
    RFB[k] = np.einsum("np,nk->kp", RF[m], tw) / len(m)
RFB = torch.tensor(RFB, device=dev); EYE_t = torch.tensor(EYE, device=dev)
M1 = {"tectum": [1] * 7, "AF4": [1, 0, 0, 0, 0, 0, 0], "AF5": [0, 0, 0, 1, 1, 1, 0], "AF6": [0, 1, 0, 0, 0, 0, 1], "AF8": [0, 1, 0, 0, 0, 0, 1],
      "AF9": [1, 1, 0, 0, 0, 0, 0], "AF7": [0] * 7}
MASK = torch.tensor([M1[g.rsplit("_", 1)[0]] for g in GK], device=dev, dtype=torch.float32)
if COND in ("T0", "F0"): MASK = torch.ones_like(MASK) * KP[:, None]

# ---------- 망막 ----------
sc = RW.Scene(dev); ret = RW.WRetina(dev)
FLIP = True                                    # WARP 이름 → 망막 지도 기준 (GOAL_WARP, a60 FLIP 1)
RM, RA = float(os.environ.get("RANGE_M", 2.0)), float(os.environ.get("RANGE_A", 0.2))   # 학습 범위: 곱 값 ×/÷RM, 더하는 값 ±RA (retina_w 기본 2, 0.2)
def _p_wide(self=ret):
    v = torch.where(self.mul, self.b * torch.exp(math.log(RM) * torch.tanh(self.u)), self.b + RA * torch.tanh(self.u))
    return dict(zip(RW.NAMES, v))
ret.p = _p_wide
ret.u.requires_grad_(COND not in ("F", "F0"))
Wr = torch.full((14, 7), -1.0, device=dev, requires_grad=True)     # W = softplus(Wr) · MASK


def retina_dx(grad):
    X = ret.run(sc, RW.STIMS, T0S, NT, flip=FLIP, grad=grad)        # [NT, 8, 2, 7, 18]
    return X - X[:int(1.0 / 0.005)].mean(0, keepdim=True)


def group_sig(dX):
    """dX [NT, 8, 2, 7, 18] → 무리·유형 신호 Y [8, 14, 7, NT]"""
    Xe = dX[:, :, EYE_t]                                             # [NT, 8, 14, 7, 18]
    return torch.einsum("tsgkp,gkp->sgkt", Xe, RFB)


def predict(Y):
    W = F.softplus(Wr) * MASK
    return filt(torch.einsum("sgkt,gk->sgt", Y, W)), W


def lossf(U):
    return ((U - TGT) ** 2 * KP[None, :, None]).sum() / ((TGT ** 2) * KP[None, :, None]).sum()


def r_(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


if os.environ.get("RESUME"):                                        # 이어 학습 (망막 u, W)
    _ck = torch.load(os.environ["RESUME"], map_location=dev)
    with torch.no_grad():
        u0 = _ck["u"].to(dev); RM0, RA0 = _ck.get("RM", 2.0), _ck.get("RA", 0.2)     # 범위가 바뀌면 같은 값이 되도록 u 를 옮김
        th = torch.where(ret.mul, torch.tanh(u0) * math.log(RM0) / math.log(RM), torch.tanh(u0) * RA0 / RA)
        ret.u.data.copy_(torch.atanh(th.clamp(-0.999, 0.999))); Wr.data.copy_(_ck["Wr"].to(dev))
    print("이어 학습", os.environ["RESUME"], "it", _ck["it"], flush=True)
opt = torch.optim.Adam([dict(params=[Wr], lr=0.05)] + ([dict(params=[ret.u], lr=float(os.environ.get("LRU", 0.03)))] if COND not in ("F", "F0") else []))
optW = torch.optim.Adam([Wr], lr=0.05)
log = []; t0 = time.time()
if COND in ("F", "F0"):
    with torch.no_grad(): Y = group_sig(retina_dx(False))
    for it in range(3000):
        opt.zero_grad(); U, _ = predict(Y); L = lossf(U); L.backward(); opt.step()
        if it % 500 == 0: print(json.dumps(dict(it=it, loss=round(float(L), 4))), flush=True)
else:
    for it in range(ITER):
        opt.zero_grad(); Y = group_sig(retina_dx(True))
        U, _ = predict(Y); L = lossf(U); L.backward(); opt.step()
        Yd = Y.detach()                                                # 같은 망막 출력으로 W 만 몇 번 더 (빠름)
        for _ in range(20):
            optW.zero_grad(); U, _ = predict(Yd); lossf(U).backward(); optW.step()
        log.append(dict(it=it, loss=round(float(L), 4), s=round(time.time() - t0)))
        print(json.dumps(log[-1]), flush=True)
        if it % 10 == 9 or it == ITER - 1:
            torch.save(dict(u=ret.u.detach().cpu(), Wr=Wr.detach().cpu(), it=it, RM=RM, RA=RA), OUT / f"{TAG}.pt")

# ---------- 평가 ----------
with torch.no_grad():
    dX = retina_dx(False); Y = group_sig(dX); U, W = predict(Y)
Un, Tn = U.cpu().numpy(), TGT.cpu().numpy()
amp_m = Un[:, KEEP][:, :, WIN].mean(-1); amp_t = Tn[:, KEEP][:, :, WIN].mean(-1)
P1 = r_(amp_m.ravel(), amp_t.ravel()); P2 = r_(Un[:, KEEP].ravel(), Tn[:, KEEP].ravel())
# 망막 유형 변화 (자극 창 0-3 s, 시야 평균) [8, 2, 7]
W3 = torch.tensor((tt >= 0) & (tt < 3), device=dev)
R7 = dX[W3].mean((0, -1)).cpu().numpy()
S = RW.STIMS; si = {s: i for i, s in enumerate(S)}
on = R7[:, :, 0].mean(1); off = R7[:, :, 1].mean(1)
R1 = bool(on[si["Light"]] > 0 and on[si["Dark"]] < 0 and off[si["Light"]] < 0 and off[si["Dark"]] > 0)
loom = R7[:, :, 6]; mot = [si[s] for s in ("Forward", "Backward", "Right", "Left")]
loom_v = float(np.mean([loom[si["Loom_R"]].max(), loom[si["Loom_L"]].max()])); mot_v = float(loom[mot].max())
R2v = loom_v / max(mot_v, 1e-6)
ds = R7[mot][:, :, 3:6].mean(1)                                       # [4, 3]
DI = ((ds.max(0) - ds.min(0)) / (np.abs(ds.max(0)) + np.abs(ds.min(0)) + 1e-9)).tolist()
res = dict(tag=TAG, cond=COND, iters=ITER if COND not in ("F", "F0") else 0, loss=float(lossf(U)), P1=P1, P2=P2,
           ON=on.tolist(), OFF=off.tolist(), R1=R1, R2=R2v, loom_resp=loom_v, motion_max=mot_v, DI=DI,
           params={k: float(v) for k, v in ret.p().items()}, W=W.cpu().numpy().round(4).tolist(),
           light_AF8=dict(target=amp_t[si["Light"]][[i for i, g in enumerate(np.array(GK)[KEEP]) if g.startswith("AF8")]].tolist(),
                          model=amp_m[si["Light"]][[i for i, g in enumerate(np.array(GK)[KEEP]) if g.startswith("AF8")]].tolist()),
           log=log)
json.dump(res, open(OUT / f"{TAG}.json", "w"), indent=1)
np.savez(OUT / f"{TAG}.npz", U=Un, T=Tn, TI=TGI, tt=tt, GK=np.array(GK), stims=np.array(S), R7=R7, Y=Y.cpu().numpy().astype(np.float32))
print("RESULT", json.dumps({k: res[k] for k in ("cond", "loss", "P1", "P2", "R1", "R2", "DI")}), flush=True)
