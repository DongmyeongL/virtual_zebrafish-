"""a88 판: RETCUR=npz (make_retina_current.py) 이면 자극 전류를 망막 신호 UE/UI [8,14,T] 로 바꿈 (흥분 입력 세포 UE, 억제 입력 세포 UI, 세포별 DG 이득 그대로). EVAL=1 이면 평가 (6 시드) 와 곡선 저장 뒤 끝.
a74: SNN (G5WK, TM+ALIF) 을 자극 반응에 BPTT 로 직접 맞춤. 망막 모델 대신 MOU a70 (문헌 제약) 입력 방식으로 입력 세포에 전류.
학습: θ (연결 배율), 입력 a, ρ, c_E, c_I. 목표 = 덩어리 (664) 반응 곡선 (targets_stim_par, MF59+63), MF71 판정. 실행: run_snn_stim.sh TAG ITERS
변형 env: THETA0=1 (θ 0 에서 시작), KE (흥분 시냅스 시작 배율, 고정), DBETA (ALIF β 더함), LEARNA=0 (입력 고정), LRT, CE0, CI0"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts/omr_loop")); sys.path.insert(0, str(ROOT / "scripts/warp"))
import loop_run as LR, lif_big as LB, retina_w as RW, brain as BRM
TAG, ITERS = sys.argv[1], int(sys.argv[2]); SMOKE = os.environ.get("SMOKE") == "1"; EXT = os.environ.get("EXT", "0") == "1"; NOISEL = os.environ.get("NOISEL", "1") == "1"
dev = "cuda"; VZ = Path(os.environ.get("VZ_WORK", str(ROOT / "work"))); OUT = VZ / "warp/fc"; OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0); rng = np.random.default_rng(0); LB.GAM, LB.CLIP = 0.3, 1.0
br = LR.make_brain(os.environ.get("START") or None); NV, NP = br.NV, br.NP
if not hasattr(br, "EB"): br.EB = LB.BigCSR(br.pre, br.post, NP)
d = np.load(ROOT / f"data/omr_loop/{os.environ['NET']}.npz", allow_pickle=True); reg = d["region"].astype(str); assert len(reg) == NV
TF = np.load(VZ / "warp/targets_fc.npz", allow_pickle=True); G = list(TF["regions"].astype(str)); T2 = np.load(VZ / "warp/targets_2b.npz", allow_pickle=True)
P0 = int(T2["P0"]); pc = T2["par_cells"]; pc = np.where((pc >= 0) & (pc < P0), pc, -1)                              # 실측 덩어리 664 (WARP 가 찍은 모델 세포만)
gi = {g: i for i, g in enumerate(G)}; rc = np.array([gi.get(r, -1) for r in reg])
def pool(lab, n):
    cells = np.flatnonzero(lab >= 0); M = torch.zeros(n, len(cells), device=dev); M[torch.tensor(lab[cells], device=dev), torch.arange(len(cells), device=dev)] = 1.0
    return torch.tensor(cells, device=dev), M / M.sum(1, keepdim=True)
CP, MP = pool(pc, P0); CR, MR = pool(rc, len(G))
FCEI = os.environ.get("FCEI") == "1"                                                              # a42: E/I 나눈 FC2 (E–E, E–I, I–E, I–I) 로 맞춤
inhm = d["inh"] > 0; pce = np.where(pc >= 0, pc + P0 * inhm, -1); CPE, MPE = pool(pce, 2 * P0)
TE = np.load(VZ / "warp/targets_fc_ei.npz"); hasm = torch.tensor(np.bincount(pce[pce >= 0], minlength=2 * P0) > 0, device=dev)
tt = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)
iuP, iuR = torch.triu_indices(P0, P0, 1, device=dev), torch.triu_indices(len(G), len(G), 1, device=dev)
TGT = {l: tt((TF[f"fc2_{l}_59"] + TF[f"fc2_{l}_63"]) / 2) for l in ("par", "reg")}; T71 = {l: tt(TF[f"fc2_{l}_71"]) for l in ("par", "reg")}
TGT["ei"] = tt(np.nanmean([TE["fc2_59"], TE["fc2_63"]], 0)); T71["ei"] = tt(TE["fc2_71"])
RESTT = os.environ.get("RESTT") == "1"                                                           # a61: 쉼 FC (자극 + 끝난 뒤 2 s 뺀 프레임, targets_rest.npz) 로 맞춤
if RESTT:
    TRS = np.load(VZ / "warp/targets_rest.npz")
    TGT = {l: tt(np.nanmean([TRS[f"fc2_{l}_59"], TRS[f"fc2_{l}_63"]], 0)) for l in ("par", "reg")}; T71 = {l: tt(TRS[f"fc2_{l}_71"]) for l in ("par", "reg")}
    TGT["ei"] = tt(np.nanmean([TRS["fc2_59"], TRS["fc2_63"]], 0)); T71["ei"] = tt(TRS["fc2_71"])
BLK = dict(EE=(0, 0), EI=(0, 1), IE=(1, 0), II=(1, 1))
cmd = torch.cat([br.cmdL, br.cmdR])
# 정지 화면 망막 입력 (Forward 창의 자극 전 −4..0 s 평균, 바탕 무늬만) → 세포 입력 상수
scene = RW.Scene(dev); ret = RW.WRetina(dev)
with torch.no_grad(): Xr = ret.run(scene, ["Forward"], -6.0, 1200, grad=False)[400:].mean(0, keepdim=True); DRV = br.drive_in(Xr)[0, 0]          # [NP]
for q in br.parameters(): q.requires_grad_(False)
if os.environ.get("SIG"): br.sigma = float(os.environ["SIG"])   # a34: 세포 잡음 σ (켜짐/꺼짐 막기)
# 영역 입력·느린 잡음 (EXT)
rg = torch.full((NP,), len(G), device=dev, dtype=torch.long); rg[:NV] = torch.tensor(np.where(rc >= 0, rc, len(G)), device=dev)
u_reg = torch.zeros(len(G) + 1, device=dev, requires_grad=EXT); la_g = torch.tensor(math.log(float(os.environ.get("NG0", 0.05))), device=dev, requires_grad=NOISEL); la_r = torch.full((len(G) + 1,), math.log(float(os.environ.get("NR0", 0.05))), device=dev, requires_grad=NOISEL)
PARN = os.environ.get("PARNOISE") == "1"                                                      # a45: 덩어리별 독립 느린 잡음 (크기 하나, 학습)
la_p = torch.tensor(math.log(float(os.environ.get("NP0", 0.05))), device=dev, requires_grad=PARN and NOISEL)
pg = torch.full((NP,), P0, device=dev, dtype=torch.long); pg[:NV] = torch.tensor(np.where(pc >= 0, pc, P0), device=dev)
TAU_OU = 2.0; aou = math.exp(-0.005 / TAU_OU)
def ou(n, k, gen):
    e = torch.randn(n, k, device=dev, generator=gen) * math.sqrt(1 - aou ** 2); z = torch.empty(n, k, device=dev); z[0] = torch.randn(k, device=dev, generator=gen)
    for i in range(1, n): z[i] = aou * z[i - 1] + e[i]
    return z
WARM, SEC = int(os.environ.get("WARM", 800)), int(os.environ.get("SEC", 1400)); NST = WARM + SEC; NBIN = NST // 10
GTD, GTR, GHN, GK = json.loads((ROOT / "data/model_v2/gcamp_v2.json").read_text())["gcamp"]; hs = 0.05
lag = (torch.arange(NBIN, device=dev)[:, None] - torch.arange(NBIN, device=dev)[None]).float(); low = (lag >= 0).float(); lag = lag.clamp(min=0)
GL = (low * (1 - math.exp(-hs / GTR)) * torch.exp(-hs / GTR * lag)) @ (low * torch.exp(-hs / GTD * lag)); sat = lambda g: (lambda gn: gn / (gn + GK ** GHN))(g.clamp(min=1e-6) ** GHN)
def init_curve(nb):
    c = g = 1.0; d_, r_ = math.exp(-hs / GTD), math.exp(-hs / GTR); o = []
    for _ in range(nb): c *= d_; g = r_ * g + (1 - r_) * c; o.append(g)
    return torch.tensor(o, device=dev)[:, None]
GI = init_curve(NBIN) / (1 - math.exp(-hs / GTD))


TM = os.environ.get("TM") == "1"                                                               # a51 부록: 새 식 (Tsodyks–Markram + ALIF, lif_tm) 으로 자극 없는 FC 평가
if TM:
    import lif_tm as LT
    _rg = sorted(set(reg)); KIDX = torch.tensor(np.array([_rg.index(r) for r in reg]) * 2 + (d["inh"] > 0), device=dev)
    _tu = float(os.environ.get("TMU", 0.25)); lu = torch.full((2 * len(_rg),), math.log((_tu - .02) / (.95 - _tu)), device=dev); bta = torch.full((2 * len(_rg),), float(os.environ.get("BETAFIX", 0)), device=dev)
    CBV = torch.load(os.environ["TMREF"], map_location=dev)["ext"]["cbv"].to(dev)                # c̄ = S3D 와 같은 값 (FC6 원래 식, Dark·Light 평균 발화)
    TAF, TAD, TRHO = 1 / float(os.environ.get("TAUF", 300)), 1 / float(os.environ.get("TAUD", 300)), math.exp(-1 / 500)   # a75: STD 끄기 = TAUD 1
    _AFv = torch.full((NP,), TAF, device=dev); _ADv = torch.cat([torch.full((NV,), TAD, device=dev), torch.ones(NP - NV, device=dev)]); _TMC = {}
    def tm_args():
        U = torch.cat([.02 + .93 * torch.sigmoid(lu[KIDX]), torch.ones(NP - NV, device=dev)]); k_ = hash(U.cpu().numpy().tobytes())
        if k_ not in _TMC:
            _TMC.clear(); mb, u0, X0, ass = LT.steady(U, _AFv, _ADv, CBV, rho=TRHO); pad = torch.arange(NP, device=dev) >= NV
            mb, u0, X0 = [torch.where(pad, torch.ones_like(q), q) for q in (mb, u0, X0)]; _TMC[k_] = (U, 1 / mb.clamp(min=1e-3), u0, X0, ass)
            print("TM U 평균 %.3f β 평균 %.4f m̄ 중앙 %.3f" % (float(U[:NV].mean()), float(bta.mean()), float(mb[:NV].median())), flush=True)
        return _TMC[k_]

# ---------------- a74 ----------------
for q in br.parameters(): q.requires_grad_(False)
CK = os.environ["CK"]; ck = torch.load(CK, map_location=dev); br.load_state_dict({k: v for k, v in ck["state"].items() if k not in br.state_dict() or br.state_dict()[k].shape == v.shape}, strict=False)
with torch.no_grad():
    la_g.copy_(ck["ext"]["la_g"]); la_r.copy_(ck["ext"]["la_r"]); la_p.copy_(ck["ext"]["la_p"])
    lu.copy_(ck["ext"]["lu"].to(dev)); bta.copy_(ck["ext"]["bta"].to(dev) + float(os.environ.get("DBETA", 0))); bta.clamp_(0, 0.3)
    if os.environ.get("THETA0") == "1": br.theta.zero_()
JNOISE = os.environ.get("JNOISE") == "1"; la_g.requires_grad_(JNOISE); la_r.requires_grad_(JNOISE); la_p.requires_grad_(JNOISE)   # a74 V9: 잡음 크기도 학습
W0 = br.w; EXC = (br.sgn > 0).float(); KE = float(os.environ.get("KE", 1)); KI = float(os.environ.get("KI", 1)); FAC = (EXC * KE + (1 - EXC) * KI).detach(); br.w = (lambda: W0() * FAC)
assert RESTT, "snn_joint: RESTT=1 필요"; RTG, R71 = TGT, T71                                   # a74 V8: 쉼 FC 목표 (MF59+63 평균, MF71)
# 자극 목표
TG = np.load(VZ / "warp/targets_stim_par.npz", allow_pickle=True); CU = TG["curves"]; STIMS = [str(s) for s in TG["stims"]]
TR = torch.tensor(np.nanmean(CU[:2], 0), device=dev, dtype=torch.float32); T71 = torch.tensor(CU[2], device=dev, dtype=torch.float32)   # [664, 8, 14]
hasm_p = torch.tensor(np.bincount(pc[pc >= 0], minlength=P0) > 0, device=dev)
# MOU a70 입력
MJ = json.load(open(ROOT / "data/model_v2/warp/mou_par_stim_lit_raw.json"))["S1"]["params"]; MZ = np.load(VZ / "warp/mou/mou_par_stim_lit_raw.npz", allow_pickle=True)
GKN = [str(g) for g in MZ["GK"]]; Bp = torch.tensor(MZ["B"], device=dev, dtype=torch.float32)            # [664, 14] 덩어리별 입력 세포 비율 (MOU 와 같음)
grp = -np.ones(NV, int); ia = d["in_area"].astype(str); ie = d["in_eye"]; isin = d["is_in"] > 0
for k, g in enumerate(GKN):
    ar, e = g.rsplit("_", 1); grp[isin & (ia == ar) & (ie == int(e))] = k
GRP = torch.tensor(grp, device=dev); INH = torch.tensor(d["inh"] > 0, device=dev); PCC = torch.tensor(pc, device=dev)
print("입력 세포 (무리별)", np.bincount(grp[grp >= 0], minlength=len(GKN)).tolist(), flush=True)
A = torch.tensor(MJ["a"], device=dev, dtype=torch.float32).requires_grad_(os.environ.get("LEARNA", "1") == "1")
RHO = torch.tensor(np.log(np.maximum(MJ["rho"], 1e-3)), device=dev, dtype=torch.float32).requires_grad_(os.environ.get("LEARNA", "1") == "1")
LCE = torch.tensor(math.log(float(os.environ.get("CE0", 3))), device=dev, requires_grad=True); LCI = torch.tensor(math.log(float(os.environ.get("CI0", 3))), device=dev, requires_grad=True)
if os.environ.get("RESUME") == "1":                                                                  # a74 V6c: 이어 학습 (입력 값도 CK 에서)
    with torch.no_grad():
        A.copy_(ck["ext"]["A"].to(dev)); RHO.copy_(ck["ext"]["RHO"].to(dev)); LCE.copy_(ck["ext"]["LCE"].to(dev)); LCI.copy_(ck["ext"]["LCI"].to(dev))
    print("이어 학습", os.environ["CK"], "cE", float(LCE.exp()), "cI", float(LCI.exp()), flush=True)
# a80: 세포별 바이어스 DB·입력 이득 DG (체크포인트에 있으면 씀, 없으면 0 = 예전과 같음)
_ex = ck["ext"] if os.environ.get("RESUME") == "1" else {}
DB = (_ex["DB"].to(dev) if "DB" in _ex else torch.zeros(NV, device=dev)); DG = (_ex["DG"].to(dev) if "DG" in _ex else torch.zeros(NV, device=dev)); BSC = float(_ex.get("BSC", 0.0))
def dbias(): return torch.cat([BSC * DB, torch.zeros(NP - NV, device=dev)])
QP = (_ex["QP"].to(dev) if "QP" in _ex else None)                                   # a81: 억제 경로 Q (없으면 없음)
if "HI" in _ex:                                                                   # a82: 세포별 받는 억제 이득
    _HF = torch.exp(torch.cat([_ex["HI"].to(dev), torch.zeros(NP - NV, device=dev)])[br.post.long()] * (1 - EXC)).detach(); _W1 = br.w; br.w = (lambda: _W1() * _HF)
print("억제 이득 HI", "HI" in _ex, flush=True)
AIX = (_ex["AI"].to(dev) if "AI" in _ex else None); print("A_I", AIX is not None, flush=True)
if "EF" in _ex: _EF = _ex["EF"].to(dev); _W2 = br.w; br.w = (lambda: _W2() * _EF)                  # a83: AF 억제 출력 배율
_CSP = [None]
if "EFS" in _ex: _EFS = _ex["EFS"].to(dev).float(); _W3 = br.w; br.w = (lambda: _W3() * (_EFS[_CSP[0]] / _EF if _CSP[0] is not None else 1.0))   # a87: 자극별 AF 억제 출력
print("AF 억제 출력 EF", "EF" in _ex, flush=True)
print("세포별 바이어스·이득", "DB" in _ex, "BSC", BSC, flush=True)
DS, DL, TU = torch.tensor(MJ["D"], device=dev), float(MJ["d"]), float(MJ["tu"])
tt_ = (torch.arange(NST, device=dev) - (WARM + 400)) * 0.005                                     # 자극 시작 = 데우기 + 2 s
def vcurve(s):
    box = torch.sigmoid((tt_ - DL) / 0.05) * torch.sigmoid((DL + DS[s] - tt_) / 0.05); v = torch.zeros_like(box); a_ = 0.005 / TU; acc = 0.0
    out = []
    for k in range(NST): acc = acc + a_ * (float(box[k]) - acc); out.append(acc)
    return torch.tensor(out, device=dev)
VC = [vcurve(s) for s in range(8)]
def stim_current(s):
    a = A[s]; ce, ci = torch.exp(LCE), torch.exp(LCI)
    aI = AIX[s] if AIX is not None else a                                                         # a83: 억제 입력 세포 몫
    cellE = torch.where(GRP >= 0, torch.where(INH, aI[GRP.clamp(min=0)], a[GRP.clamp(min=0)]), torch.zeros(NV, device=dev))
    g = Bp @ a                                                                                       # [664] 덩어리 입력
    gi = torch.where((PCC >= 0) & INH, g[PCC.clamp(min=0)], torch.zeros(NV, device=dev)) * torch.exp(RHO[s])
    if QP is not None: gq = torch.nn.functional.softplus(QP) @ a; gi = gi + torch.where((PCC >= 0) & INH, gq[PCC.clamp(min=0)], torch.zeros(NV, device=dev))
    w_ = torch.cat([torch.exp(DG) * (ce * cellE + ci * gi), torch.zeros(NP - NV, device=dev)])
    return VC[s][:, None] * w_[None]                                                                 # [T, NP]
RETCUR = os.environ.get("RETCUR")
if RETCUR:
    _RC = np.load(RETCUR); _ix = torch.round((tt_ - float(_RC["tt"][0])) / 0.005).long(); _ok = (_ix >= 0) & (_ix < _RC["UE"].shape[-1]); _ix = _ix.clamp(0, _RC["UE"].shape[-1] - 1)
    _UE = torch.tensor(_RC["UE"], device=dev)[:, :, _ix] * _ok; _UI = torch.tensor(_RC["UI"], device=dev)[:, :, _ix] * _ok      # [8, 14, NST]
    def stim_current(s):
        g = GRP.clamp(min=0); M = (GRP >= 0).float()
        cur = torch.where(INH[None], _UI[s][g].T, _UE[s][g].T) * M[None] * torch.exp(DG)[None]                         # [NST, NV]
        return torch.cat([cur, torch.zeros(cur.shape[0], NP - NV, device=dev)], 1)
    print("망막 전류", RETCUR, flush=True)
def sim_stim(s, seed, grad=True):
    _CSP[0] = int(s)
    gen = torch.Generator(device=dev).manual_seed(seed + 99991); T5 = NST
    with torch.no_grad(): zg = ou(T5, 1, gen); zr = ou(T5, len(G) + 1, gen); zp = ou(T5, P0 + 1, gen)
    if True:
        N5 = (DRV + br.bias() + dbias())[None].expand(T5, NP) + torch.exp(la_g) * zg + torch.exp(la_r)[rg][None] * zr[:, rg] + torch.exp(la_p) * zp[:, pg]
    I5 = N5 + stim_current(s); I5 = torch.where(br.pad, torch.full_like(I5, -100.0), I5)[:, None].contiguous(); AM_, AI_ = br.alphas()
    U_, mbi_, u0_, X0_, ass_ = tm_args()
    _, CNT, _ = LT.LIFTm.apply(I5, br.w(), U_, torch.cat([bta[KIDX], torch.zeros(NP - NV, device=dev)]), br.EB, T5 * BRM.SUB, BRM.SUB, BRM.SUB, WARM * 5, AM_, AI_, BRM.AR, BRM.AC, br.sigma, seed * 1000, True, _AFv, _ADv, mbi_, ass_, u0_, X0_, TRHO)
    n = CNT[:, 0].reshape(NBIN, 10, NP).sum(1); rate = CNT[WARM:, 0, :NV].mean(0) / 0.005
    x = n[:, CP]; g_ = GL @ x + GI * x[:WARM // 10].mean(0, keepdim=True); F_ = sat(g_) @ MP.T
    F_ = F_.reshape(NBIN // 10, 10, -1).mean(1)[WARM // 100:][:14]; F_ = F_ - F_[:4].mean(0, keepdim=True)   # [14, 664]
    return F_.T, rate
def rr(X, T):
    ok = torch.isfinite(T).all(1) & hasm_p; X, T = X[ok].reshape(-1), T[ok].reshape(-1); X = X - X.mean(); T = T - T.mean(); return (X * T).sum() / (X.norm() * T.norm() + 1e-9)
NONIN = torch.tensor((MZ["B"].sum(1) == 0), device=dev)
@torch.no_grad()
def evaluate(nseed=3):
    o = dict(train={}, mf71={}, mf71_noninput={}); rates = []
    for s in range(8):
        X = 0
        for k in range(nseed): X_, rt = sim_stim(s, 900000 + 97 * s + k, False); X = X + X_ / nseed; rates.append(rt)
        o["train"][STIMS[s]] = round(float(rr(X, TR[:, s])), 4); o["mf71"][STIMS[s]] = round(float(rr(X, T71[:, s])), 4)
        Tn = T71[:, s].clone(); Tn[~NONIN] = float("nan"); o["mf71_noninput"][STIMS[s]] = round(float(rr(X, Tn)), 4)
    for k in ("train", "mf71", "mf71_noninput"): o[k]["median"] = round(float(np.median([o[k][s] for s in STIMS])), 4)
    rt = torch.stack(rates).mean(0); o["rate"] = round(float(rt.mean()), 3); o["over50"] = round(float((rt > 50).float().mean()), 4); return o
if os.environ.get("EVAL") == "1":
    with torch.no_grad():
        XX = np.zeros((P0, 8, 14), np.float32); NS = int(os.environ.get("NSEED", 6)); o = dict(train={}, mf71={}); rates = []
        for s_ in range(8):
            X = 0
            for k in range(NS): X_, rt = sim_stim(s_, 900000 + 97 * s_ + k, False); X = X + X_ / NS; rates.append(rt)
            XX[:, s_] = X.cpu().numpy(); o["train"][STIMS[s_]] = round(float(rr(X, TR[:, s_])), 4); o["mf71"][STIMS[s_]] = round(float(rr(X, T71[:, s_])), 4)
        for k in ("train", "mf71"): o[k]["median"] = round(float(np.median([o[k][q] for q in STIMS])), 4)
        rt = torch.stack(rates).mean(0); o["rate"] = round(float(rt.mean()), 3); o["over50"] = round(float((rt > 50).float().mean()), 4)
    np.savez(VZ / f"warp/retina_v17/{TAG}_curves.npz", X=XX, TR=TR.cpu().numpy(), T71=T71.cpu().numpy(), stims=np.array(STIMS))
    json.dump(o, open(VZ / f"warp/retina_v17/{TAG}_eval.json", "w"), indent=1); print("EVAL", json.dumps(o), flush=True); sys.exit(0)
if os.environ.get("CURVES") == "1":                                                                 # 그림용: 체크포인트 곡선만 저장하고 끝
    with torch.no_grad():
        XX = np.zeros((P0, 8, 14), np.float32); NS = int(os.environ.get("NSEED", 6))
        for s_ in range(8):
            X = 0
            for k in range(NS): X_, _ = sim_stim(s_, 900000 + 97 * s_ + k, False); X = X + X_ / NS
            XX[:, s_] = X.cpu().numpy()
    np.savez(VZ / f"warp/s3/{TAG}_curves.npz", X=XX, TR=TR.cpu().numpy(), T71=T71.cpu().numpy(), stims=np.array(STIMS), ck=os.environ["CK"])
    print("곡선 저장", TAG, flush=True); sys.exit(0)
# ---- a74 V8: 쉼 FC (자극 없음, RSEC 창, 3 s 조각 평균 빼기, 명령 회귀) ----
RSEC = int(os.environ.get("RSEC", 3000)); NST2 = WARM + RSEC; NBIN2 = NST2 // 10; NFR2 = RSEC // 100; NPC2 = NFR2 // 6
lag2 = (torch.arange(NBIN2, device=dev)[:, None] - torch.arange(NBIN2, device=dev)[None]).float(); low2 = (lag2 >= 0).float(); lag2 = lag2.clamp(min=0)
GL2 = (low2 * (1 - math.exp(-hs / GTR)) * torch.exp(-hs / GTR * lag2)) @ (low2 * torch.exp(-hs / GTD * lag2)); GI2 = init_curve(NBIN2) / (1 - math.exp(-hs / GTD)); del lag2, low2
def sim_rest(seed):
    _CSP[0] = None
    gen = torch.Generator(device=dev).manual_seed(seed + 99991); T5 = NST2
    with torch.no_grad(): zg = ou(T5, 1, gen); zr = ou(T5, len(G) + 1, gen); zp = ou(T5, P0 + 1, gen)
    if True:
        N5 = (DRV + br.bias() + dbias())[None].expand(T5, NP) + torch.exp(la_g) * zg + torch.exp(la_r)[rg][None] * zr[:, rg] + torch.exp(la_p) * zp[:, pg]
    I5 = torch.where(br.pad, torch.full_like(N5, -100.0), N5)[:, None].contiguous(); AM_, AI_ = br.alphas(); U_, mbi_, u0_, X0_, ass_ = tm_args()
    _, CNT, _ = LT.LIFTm.apply(I5, br.w(), U_, torch.cat([bta[KIDX], torch.zeros(NP - NV, device=dev)]), br.EB, T5 * BRM.SUB, BRM.SUB, BRM.SUB, WARM * 5, AM_, AI_, BRM.AR, BRM.AC, br.sigma, seed * 1000, True, _AFv, _ADv, mbi_, ass_, u0_, X0_, TRHO)
    n = CNT[:, 0].reshape(NBIN2, 10, NP).sum(1); rate = CNT[WARM:, 0, :NV].mean(0) / 0.005
    x = n[:, CP]; g_ = GL2 @ x + GI2 * x[:WARM // 10].mean(0, keepdim=True); F_ = sat(g_) @ MP.T
    F_ = F_.reshape(NBIN2 // 10, 10, -1).mean(1)[WARM // 100:][:NPC2 * 6].reshape(NPC2, 6, -1); F_ = F_ - F_.mean(1, keepdim=True)
    sw = n[:, cmd].float().mean(-1).reshape(NBIN2 // 10, 10).mean(1)[WARM // 100:][:NPC2 * 6].reshape(NPC2, 6); sw = sw - sw.mean(1, keepdim=True)
    return F_, sw, rate
iuP2 = torch.triu_indices(P0, P0, 1, device=dev)
def fc_rest(segs):
    X = torch.cat([q[0] for q in segs]).reshape(-1, P0); S = torch.cat([q[1] for q in segs]).reshape(-1)
    Z = torch.stack([torch.cat([torch.zeros(L, device=dev), S[:S.numel() - L]]) for L in range(5)] + [torch.ones(S.numel(), device=dev)], 1)
    X = X - Z @ torch.linalg.lstsq(Z, X).solution; X = X - X.mean(0); X = X / (X.norm(dim=0, keepdim=True) + 1e-9); return X.T @ X
def vcn(a, b):
    ok = torch.isfinite(a) & torch.isfinite(b); a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); return (a * b).sum() / (a.norm() * b.norm() + 1e-9)
def rest_r(FP, T): return vcn(FP[iuP2[0], iuP2[1]], T["par"][iuP2[0], iuP2[1]])
LAMR = float(os.environ.get("LAMR", 1)); KB = int(os.environ.get("KB", 29)); BANK = []
with torch.no_grad():
    for k in range(KB): F_, sw_, _ = sim_rest(500000 + k); BANK.append((F_, sw_))
    FP0 = fc_rest(BANK); print("쉼 FC (창 %d, 학습 전) train %.4f mf71 %.4f" % (KB, float(rest_r(FP0, RTG)), float(rest_r(FP0, R71))), flush=True)
ev = evaluate(); hist = [dict(it=0, **ev)]; print("평가", json.dumps(hist[-1]), flush=True)
br.theta.requires_grad_(True)
PG = ([dict(params=[la_g, la_r, la_p], lr=float(os.environ.get("LRN", 1e-2)))] if JNOISE else []) + [dict(params=[br.theta], lr=float(os.environ.get("LRT", 3e-3))), dict(params=[LCE, LCI] + ([A, RHO] if A.requires_grad else []), lr=float(os.environ.get("LRI", 1e-2)))]
opt = torch.optim.Adam(PG); rng2 = np.random.default_rng(1); t0 = time.time(); RL = []
for it in range(1, ITERS + 1):
    opt.zero_grad(); Ls = []; rts = []
    for s in rng2.permutation(8):
        X, rt = sim_stim(int(s), int(rng2.integers(0, 10 ** 6))); lr_ = torch.log(rt.mean().clamp(min=1e-3))
        pen = torch.relu(lr_ - math.log(20)) ** 2 + torch.relu(-lr_) ** 2 + (torch.relu(rt - 50) / 50).mean() * 10
        L = ((1 - rr(X, TR[:, s])) + pen + 1e-3 * (br.theta ** 2).mean()) / 8; L.backward(); Ls.append(float(L) * 8); rts.append(float(rt.mean()))
    F_, sw_, rtr = sim_rest(int(rng2.integers(0, 10 ** 6))); FPr = fc_rest(BANK + [(F_, sw_)]); rtr_ = float(rest_r(FPr, RTG)); r71_ = float(rest_r(FPr, R71))
    lrr = torch.log(rtr.mean().clamp(min=1e-3)); penr = torch.relu(lrr - math.log(20)) ** 2 + torch.relu(-lrr) ** 2 + (torch.relu(rtr - 50) / 50).mean() * 10
    (LAMR * (1 - rest_r(FPr, RTG)) + penr).backward(); BANK = BANK[1:] + [(F_.detach(), sw_.detach())]; RL.append(dict(it=it, rest_train=round(rtr_, 4), rest_mf71=round(r71_, 4)))
    torch.nn.utils.clip_grad_norm_([br.theta], 1.0); opt.step()
    print(json.dumps(dict(it=it, loss=round(float(np.mean(Ls)), 4), rate=round(float(np.mean(rts)), 2), ce=round(float(torch.exp(LCE)), 3), ng=round(float(torch.exp(la_g)), 4), npar=round(float(torch.exp(la_p)), 4), ci=round(float(torch.exp(LCI)), 3), **{k: v for k, v in RL[-1].items() if k != 'it'}, s=round(time.time() - t0))), flush=True)
    if it % 25 == 0 or it == ITERS:
        ev = evaluate(); hist.append(dict(it=it, **ev, rest_bank=RL[-1])); print("평가", json.dumps(hist[-1]), flush=True)
        torch.save(dict(state=br.state_dict(), ext=dict(la_g=la_g.detach().cpu(), la_r=la_r.detach().cpu(), la_p=la_p.detach().cpu(), lu=lu.cpu(), bta=bta.cpu(), A=A.detach().cpu(), RHO=RHO.detach().cpu(), LCE=LCE.detach().cpu(), LCI=LCI.detach().cpu(), KE=KE)), VZ / f"warp/s3/{TAG}_it{it}.pt")
        json.dump(dict(tag=TAG, env={k: os.environ.get(k) for k in ("THETA0", "KE", "DBETA", "LEARNA", "LRT", "CE0", "CI0", "NET", "TAUF", "TAUD", "KI")}, history=hist), open(ROOT / f"data/model_v2/warp/{TAG}.json", "w"), indent=1)
best = max(hist[1:] or hist, key=lambda h: h["train"]["median"]); h0 = hist[0]["mf71"]["median"]
v = "STIM_OK" if best["mf71"]["median"] >= .55 and 1 <= best["rate"] <= 20 and best["over50"] < .01 else "FAIL"
json.dump(dict(tag=TAG, env={k: os.environ.get(k) for k in ("THETA0", "KE", "DBETA", "LEARNA", "LRT", "CE0", "CI0", "NET", "TAUF", "TAUD", "KI")}, history=hist, best_it=best["it"], verdict=v), open(ROOT / f"data/model_v2/warp/{TAG}.json", "w"), indent=1)
print("판정", v, "best it", best["it"], json.dumps(best["mf71"]), flush=True)
