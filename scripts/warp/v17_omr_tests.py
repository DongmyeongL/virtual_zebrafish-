"""a89: V17 OMR 시험 T1-T5 (criteria_naumann.json amendment_89). run_a89.sh 로 실행 (env 는 run_a88_eval.sh 와 같음, RETCUR=cur_box.npz).
자극 = V17 원래 AF 무리 입력. 한 눈 자극 = 한쪽 눈 무리만. 명령 세포·전시개·시개 발화를 5 ms 단위로 모아 판정."""
import os, sys, json, math
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; __file__ = str(ROOT / "scripts/warp/snn_curves_ret.py")
sys.argv = [__file__, "a89", "0"]
src = open(__file__).read(); src = src[:src.index("@torch.no_grad()\ndef evaluate")]
exec(compile(src, "snn_curves_ret_defs", "exec"))
NS = int(os.environ.get("NSEED", 6)); OUTD = VZ / "warp/a89"; OUTD.mkdir(exist_ok=True)
reg = d["region"].astype(str)
cmdL, cmdR = br.cmdL.long(), br.cmdR.long()
PTL = torch.tensor(np.where(reg == "L_pretectum")[0], device=dev); PTR = torch.tensor(np.where(reg == "R_pretectum")[0], device=dev)
TEL = torch.tensor(np.where(reg == "L_tectum")[0], device=dev); TER = torch.tensor(np.where(reg == "R_tectum")[0], device=dev)
PT = torch.cat([PTL, PTR])
k0 = WARM + 400; BASE = slice(k0 - 400, k0); WINS = slice(k0 + 200, k0 + 800)          # 자극 전 2 s, 자극 1-4 s
GKN_ = GKN; E0 = torch.tensor([g.endswith("_0") for g in GKN_], device=dev); E1 = ~E0
TEC = torch.tensor([g.startswith("tectum") for g in GKN_], device=dev)
SI = {s: i for i, s in enumerate(STIMS)}
UE0, UI0 = _UE.clone(), _UI.clone()


def combo(left, right):
    """left/right = WARP 자극 이름 또는 None → (UE, UI) [14, NST]"""
    z = torch.zeros_like(UE0[0])
    ue = (UE0[SI[left]] * E0[:, None] if left else z) + (UE0[SI[right]] * E1[:, None] if right else z)
    ui = (UI0[SI[left]] * E0[:, None] if left else z) + (UI0[SI[right]] * E1[:, None] if right else z)
    return ue, ui


# 글자 = 왼눈, 오른눈. 'Right' = 왼쪽으로 흐름 → 오른눈 M, 왼눈 L. 'Left' → 왼눈 M, 오른눈 L
NAU = dict(SS=(None, None), SM=(None, "Right"), MS=("Left", None), LS=("Right", None), SL=(None, "Left"),
           MM=("Left", "Right"), LL=("Right", "Left"), LM=("Right", "Right"), ML=("Left", "Left"))
W0fn = br.w
PRE, POST = br.pre.long(), br.post.long()
isPL = torch.zeros(NP, dtype=torch.bool, device=dev); isPL[PTL] = True; isPR = torch.zeros(NP, dtype=torch.bool, device=dev); isPR[PTR] = True
CUT = ((isPL[PRE] & isPR[POST]) | (isPR[PRE] & isPL[POST])).float()
print("좌우 전시개 연결", int(CUT.sum()), flush=True)


@torch.no_grad()
def run(ue, ui, seed, csp=None, lesion=None):
    """→ dict: 명령 L/R, 전시개 L/R, 시개 L/R 평균 발화 시간곡선 [NST] (Hz), 전시개 세포별 (기준, 자극창) 발화"""
    global _UE, _UI
    _UE, _UI = ue[None].expand(8, -1, -1).contiguous(), ui[None].expand(8, -1, -1).contiguous()
    _CSP[0] = csp
    br.w = (lambda: W0fn() * (1 - CUT)) if lesion == "commissure" else W0fn
    gen = torch.Generator(device=dev).manual_seed(seed + 99991); T5 = NST
    zg = ou(T5, 1, gen); zr = ou(T5, len(G) + 1, gen); zp = ou(T5, P0 + 1, gen)
    N5 = (DRV + br.bias() + dbias())[None].expand(T5, NP) + torch.exp(la_g) * zg + torch.exp(la_r)[rg][None] * zr[:, rg] + torch.exp(la_p) * zp[:, pg]
    I5 = N5 + stim_current(0)
    if lesion == "pretectum": I5[:, PT] = I5[:, PT] - 5.0
    I5 = torch.where(br.pad, torch.full_like(I5, -100.0), I5)[:, None].contiguous(); AM_, AI_ = br.alphas()
    U_, mbi_, u0_, X0_, ass_ = tm_args()
    _, CNT, _ = LT.LIFTm.apply(I5, br.w(), U_, torch.cat([bta[KIDX], torch.zeros(NP - NV, device=dev)]), br.EB, T5 * BRM.SUB, BRM.SUB, BRM.SUB, WARM * 5, AM_, AI_, BRM.AR, BRM.AC, br.sigma, seed * 1000, True, _AFv, _ADv, mbi_, ass_, u0_, X0_, TRHO)
    C = CNT[:, 0].float() / 0.005
    br.w = W0fn
    o = {k: C[:, ix].mean(1).cpu().numpy() for k, ix in (("cmdL", cmdL), ("cmdR", cmdR), ("ptL", PTL), ("ptR", PTR), ("teL", TEL), ("teR", TER))}
    o["pt_cells"] = torch.stack([C[BASE][:, PT].mean(0), C[WINS][:, PT].mean(0)]).cpu().numpy()
    return o


def stats(o):
    b = lambda x: float(x[WINS].mean() - x[BASE].mean())
    return dict(turn=b(o["cmdL"]) - b(o["cmdR"]), fwd=(b(o["cmdL"]) + b(o["cmdR"])) / 2, ptL=b(o["ptL"]), ptR=b(o["ptR"]), teL=b(o["teL"]), teR=b(o["teR"]))


R = {}
def cond(name, ue, ui, csp=None, lesion=None):
    outs = [run(ue, ui, 700000 + 31 * k, csp, lesion) for k in range(NS)]
    R[name] = dict(st=[stats(o) for o in outs], pt=np.stack([o["pt_cells"] for o in outs]),
                   tc={k: np.mean([o[k] for o in outs], 0)[::10] for k in ("cmdL", "cmdR", "ptL", "ptR", "teL", "teR")})
    m = {k: float(np.mean([s[k] for s in R[name]["st"]])) for k in R[name]["st"][0]}
    print(name, json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)
    return m


M = {}
for s in STIMS: M["W_" + s] = cond("W_" + s, UE0[SI[s]], UI0[SI[s]], csp=SI[s])          # T1: V17 그대로 (자극별 SOS)
PART = os.environ.get("PART", "all")                                                       # PART=15: 1·5 번만 먼저
for n, (l, r) in NAU.items():
    if PART == "15" and n in ("MM", "LL"): continue
    M[n] = cond(n, *combo(l, r))                                                          # T2-T4 (SOS 없음)
if PART != "15":
    for n in ("Forward", "Backward"): M["N_" + n] = cond("N_" + n, *combo(n, n))
for les in ("pretectum", "commissure"):
    for n in ("LM", "ML", "SM", "MS", "LS", "SL", "SS"): M[f"{les}:{n}"] = cond(f"{les}:{n}", *combo(*NAU[n]), lesion=les)
TECOFF = (~TEC).float()[:, None]
for n in ("LM", "ML", "SS"):
    ue, ui = combo(*NAU[n]); M[f"tectoff:{n}"] = cond(f"tectoff:{n}", ue * TECOFF, ui * TECOFF)

# ---------- 판정 ----------
def turn(n, p=""): return M[p + n]["turn"] - M[p + "SS"]["turn"]
res = {}
sw = np.load(VZ / "warp/targets_2b.npz")["swim"].mean(0)
fw = np.array([M["W_" + s]["fwd"] for s in STIMS]); r1 = float(np.corrcoef(fw, sw)[0, 1])
res["T1"] = dict(fwd=fw.round(3).tolist(), swim=sw.round(2).tolist(), r=r1, top=STIMS[int(fw.argmax())], PASS=bool(r1 >= .6 and fw.argmax() == SI["Forward"]))
C = (turn("LM") - turn("ML")) / 2
seeds = [((R["LM"]["st"][k]["turn"] - R["ML"]["st"][k]["turn"]) > 0) for k in range(NS)]
res["T2"] = dict(C=C, seeds_pos=int(sum(seeds)), PASS=bool(C > 0 and sum(seeds) >= 5))
inn = (turn("SM") - turn("MS")) / 2 / C if C else float("nan"); out = (turn("LS") - turn("SL")) / 2 / C if C else float("nan")
A_ok = bool(turn("SM") > 0 and turn("MS") < 0 and turn("LS") > 0 and turn("SL") < 0 and .55 <= inn <= .95 and .15 <= out <= .55)
B_ok = None if PART == "15" else bool(abs(turn("MM")) / abs(C) <= .25 and abs(turn("LL")) / abs(C) <= .25 and M["MM"]["fwd"] > M["SS"]["fwd"] > M["LL"]["fwd"]) if C else False
res["T4"] = dict(SM=turn("SM"), MS=turn("MS"), LS=turn("LS"), SL=turn("SL"), MM=turn("MM") if "MM" in M else None, LL=turn("LL") if "LL" in M else None, inward=inn, outward=out,
                 A=A_ok, B=B_ok)
res["T3"] = {}
if PART != "15":
    # T3 (b) 구분: 전시개 세포 변화 (시드별) 로 4 움직임 자극 맞히기 (한 시드 빼고 평균 → 최근접)
    mv = ["W_Forward", "W_Backward", "W_Right", "W_Left"]
    X = {n: R[n]["pt"][:, 1] - R[n]["pt"][:, 0] for n in mv}                                  # [NS, ncell]
    hit = 0
    for k in range(NS):
        cen = {n: np.delete(X[n], k, 0).mean(0) for n in mv}
        for n in mv:
            pred = min(mv, key=lambda q: np.linalg.norm(X[n][k] - cen[q])); hit += pred == n
    acc = hit / (NS * 4)
    # T3 (c) Naumann 유형: 8 자극 (SS 제외), 반응 = 시드 평균 변화 > 1.8 × 기준선 SD (시드·자극 전체)
    n8 = ["SM", "MS", "LS", "SL", "MM", "LL", "LM", "ML"]
    dv = np.stack([(R[n]["pt"][:, 1] - R[n]["pt"][:, 0]).mean(0) for n in n8])               # [8, ncell]
    sd = np.concatenate([R[n]["pt"][:, 0] for n in n8 + ["SS"]]).std(0) + 1e-6
    resp = dv > 1.8 * sd / math.sqrt(NS)
    types = {"M_R(오른눈 안쪽)": ["SM", "LM", "MM"], "M_L(왼눈 안쪽)": ["MS", "ML", "MM"], "L_R(오른눈 바깥)": ["SL", "LL", "ML"], "L_L(왼눈 바깥)": ["LS", "LL", "LM"],
             "LM 방향 (두 눈, 왼쪽 흐름)": ["LM", "SM", "LS"], "ML 방향": ["ML", "MS", "SL"], "MM 수렴": ["MM"], "LL 발산": ["LL"]}
    pat = ["".join("1" if x else "0" for x in resp[:, c]) for c in range(resp.shape[1])]
    code = lambda ns: "".join("1" if n in ns else "0" for n in n8)
    tc = {k: code(v) for k, v in types.items()}
    anyr = resp.any(0); frac = float(np.mean([p in tc.values() for p, a in zip(pat, anyr) if a])) if anyr.any() else 0.0
    rng = np.random.default_rng(0); fr_sh = []
    for _ in range(50):
        sh = np.stack([rng.permutation(resp[:, c]) for c in range(resp.shape[1])], 1)
        ps = ["".join("1" if x else "0" for x in sh[:, c]) for c in range(sh.shape[1])]; fr_sh.append(np.mean([p in tc.values() for p, a in zip(ps, anyr) if a]) if anyr.any() else 0)
    res["T3"] = dict(decode_acc=acc, decode_PASS=bool(acc >= .75), responsive_frac=float(anyr.mean()), type_frac=frac, shuffle_frac=float(np.mean(fr_sh)),
                     type_PASS=bool(frac >= .66 and frac > np.mean(fr_sh)),
                     type_counts={k: int(sum(p == v for p, a in zip(pat, anyr) if a)) for k, v in tc.items()},
                     top_patterns=sorted([(p, int(sum(q == p for q, a in zip(pat, anyr) if a))) for p in set(pat) if p != "0" * 8], key=lambda x: -x[1])[:8],
                     flow={n: dict(te=(M[n]["teL"] + M[n]["teR"]) / 2, pt=(M[n]["ptL"] + M[n]["ptR"]) / 2, turn=M[n]["turn"]) for n in ("LM", "ML", "N_Forward")},
                     mono_ipsi_contra={n: dict(ptL=M[n]["ptL"], ptR=M[n]["ptR"]) for n in ("SM", "MS", "LS", "SL")})
Cp = (turn("LM", "pretectum:") - turn("ML", "pretectum:")) / 2
Ct = ((M["tectoff:LM"]["turn"] - M["tectoff:SS"]["turn"]) - (M["tectoff:ML"]["turn"] - M["tectoff:SS"]["turn"])) / 2
Cc = (turn("LM", "commissure:") - turn("ML", "commissure:")) / 2
inn_c = (turn("SM", "commissure:") - turn("MS", "commissure:")) / 2; out_c = (turn("LS", "commissure:") - turn("SL", "commissure:")) / 2
inn0 = (turn("SM") - turn("MS")) / 2; out0 = (turn("LS") - turn("SL")) / 2
res["T5"] = dict(pretectum_C=Cp, pretectum_drop=1 - Cp / C if C else None, a_PASS=bool(C and 1 - Cp / C >= .5),
                 tectoff_C=Ct, tectoff_keep=Ct / C if C else None, b_PASS=bool(C and Ct / C >= .5),
                 commissure_C=Cc, inward_drop=1 - inn_c / inn0 if inn0 else None, outward_drop=1 - out_c / out0 if out0 else None,
                 c_PASS=bool(out0 and inn0 and 1 - out_c / out0 >= .5 and 1 - inn_c / inn0 <= .3),
                 contra_pt={n: dict(intact=dict(ptL=M[n]["ptL"], ptR=M[n]["ptR"]), cut=dict(ptL=M["commissure:" + n]["ptL"], ptR=M["commissure:" + n]["ptR"])) for n in ("SM", "MS", "LS", "SL")})
TG_ = os.environ.get("OTAG", "a89"); json.dump(res, open(OUTD / f"{TG_}_result.json", "w"), indent=1, ensure_ascii=False, default=float)
np.savez(OUTD / f"{TG_}_tc.npz", **{f"{n}__{k}": v for n in R for k, v in R[n]["tc"].items()})
print("RESULT", json.dumps({k: {q: v for q, v in res[k].items() if "PASS" in q or q in ("A", "B", "r", "C", "decode_acc", "type_frac")} for k in res}, default=float), flush=True)
