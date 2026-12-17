"""a88 2 단계 준비: 학습한 망막 → AF 무리별 자극 전류 (흥분 입력 세포 UE, 억제 입력 세포 UI). env_v14 python.
  python scripts/warp/make_retina_current.py RUN   (RUN = a88T0 등; RUN=box 이면 V17 원래 입력 c_E A v_s, c_I A_I v_s 를 같은 형식으로 = 배관 점검용)
UE 는 학습 때의 W (흥분 목표), UI 는 같은 망막 출력에 W_I (≥0) 를 새로 맞춤 (목표 c_I A_I v_s). 출력 VZ/warp/retina_v17/cur_RUN.npz: UE, UI [8, 14, NT], tt"""
import os, sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
RUN = sys.argv[1]; os.environ["COND"] = "F0"; sys.argv = [sys.argv[0], "_cur_" + RUN]
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts/warp"))
VZ = Path(os.environ.get("VZ_WORK", str(ROOT / "work"))); OUT = VZ / "warp/retina_v17"
src = open(ROOT / "scripts/warp/retina_to_v17.py").read(); src = src[:src.index("opt = torch.optim.Adam")]   # 정의만 불러옴 (학습 부분 제외)
exec(compile(src, "retina_to_v17_defs", "exec"))
TI = torch.tensor(TGI, device=dev, dtype=torch.float32)
if RUN == "box":
    UE, UI = TGT.cpu().numpy(), TI.cpu().numpy(); info = {}
else:
    ck = torch.load(OUT / f"{RUN}.pt", map_location=dev)
    with torch.no_grad():
        ret.u.data = ck["u"].to(dev); Wr.data = ck["Wr"].to(dev)
        if "M1" in json.load(open(OUT / f"{RUN}.json")).get("cond", "") or json.load(open(OUT / f"{RUN}.json"))["cond"] == "T":
            MASK.copy_(torch.tensor([M1[g.rsplit("_", 1)[0]] for g in GK], device=dev, dtype=torch.float32))
        Y = group_sig(retina_dx(False)); UEt, _ = predict(Y)
    WIr = torch.full((14, 7), -1.0, device=dev, requires_grad=True); o = torch.optim.Adam([WIr], lr=0.05)
    den = ((TI ** 2) * KP[None, :, None]).sum()
    for it in range(3000):
        o.zero_grad(); UIt = filt(torch.einsum("sgkt,gk->sgt", Y, F.softplus(WIr) * MASK)); L = (((UIt - TI) ** 2) * KP[None, :, None]).sum() / den; L.backward(); o.step()
    UE, UI = UEt.detach().cpu().numpy(), UIt.detach().cpu().numpy()
    a_m = UI[:, KEEP][:, :, WIN].mean(-1); a_t = TGI[:, KEEP][:, :, WIN].mean(-1)
    info = dict(UI_loss=float(L), UI_P1=r_(a_m.ravel(), a_t.ravel()))
np.savez(OUT / f"cur_{RUN}.npz", UE=UE.astype(np.float32), UI=UI.astype(np.float32), tt=tt)
print("저장", RUN, json.dumps(info), flush=True)
