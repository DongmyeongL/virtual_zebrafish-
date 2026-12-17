"""폐쇄 루프 실행: 망막 v3 (반구) → Fish1 부분망 뇌 → 하행 발화율 → 척수 구동 → Roussel 척수 + 몸 → 망막.
run(brain, dirs, seeds, ...) — 물고기 B 마리 묶음 (방향 × seed), 5 ms 칸마다: 망막 1 칸 → 뇌 5 ms → 몸 5 ms.
  locked=True: 줄무늬 방향을 물고기 기준으로 고정 (C2 속도 시험).
  ablate: 세포 번호 목록 → 그 세포 입력을 −100 (침묵).
기록 (5 ms 칸): X, Y, TH, rL, rR, dL, dR ; 꼬리 각 15 (20 ms 마다)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import body_loop as BL  # noqa: E402
import brain as BR  # noqa: E402
import retina_loop as RL  # noqa: E402

W = Path(os.environ.get("VZ_WORK", str(Path(__file__).resolve().parents[2] / "work"))) / "omr_loop"
dev = "cuda"
R_REF = 20.0


def make_brain(state=None):
    p = json.loads((ROOT / "data/omr_loop/brain_init.json").read_text())["best"]
    if os.environ.get("GAIN"): p = dict(p, **{k: v for k, v in json.loads((ROOT / os.environ["GAIN"]).read_text())["best"].items() if k in ("G_W", "G_INH")})   # model_v2: 다시 정한 전체 이득
    if os.environ.get("HP", "0") == "1" or (state is not None and "hp" in str(state)):   # v4 입력 (변화분 + 부호 있는 A)
        br = BR.Brain(G_W=p["G_W"], G_IN=p["G_IN"], B0=p["B0"], G_INH=p["G_INH"], sigma=0.3, hp=True,
                      A0=float(os.environ.get("HP_A0", 2.5)), B_IN=float(os.environ.get("HP_BIN", 0.85)))
        g = np.load(W / "train_retina_v1.npz"); cg = g["conds"][:, 0] < 0
        br.xbase.copy_(torch.tensor(g["X"][200:, cg].astype(np.float32).mean((0, 1)), device=dev))
    else:
        br = BR.Brain(G_W=p["G_W"], G_IN=p["G_IN"], B0=p["B0"], G_INH=p["G_INH"], sigma=0.3, net=os.environ.get("NET", "subnet_K4"))   # NET: 커넥톰 대조 (재배선)
    if state is not None:
        sd_ = torch.load(state, map_location=dev); assert ("lt" in sd_) <= br.ltau, "시간 상수를 학습한 뇌: LTAU=1 로 불러야 함"; br.load_state_dict(sd_, strict=False)
    return br


_FLOW = None
def flow_readout():
    """망막 DS 3 유형 (묶음 채널) → 물고기 기준 흐름 (복소수: 실수 = 앞으로 흐름, 허수 = 왼쪽). retina_dir8 (8 방향 줄무늬) 로 정한 선호 방향·기준값.
    test_body_loop.py 의 손 규칙과 같은 읽기. 크기 1 ≈ 시험 줄무늬 (10 mm/s) 하나가 만드는 흐름."""
    global _FLOW
    if _FLOW is None:
        d8 = np.load(W / "retina_dir8.npz"); m8 = d8["R"].mean(-1)[:, :, 3:6]; ang = np.deg2rad(d8["dirs"])
        BASE = m8.mean(0); z = ((m8 - BASE) * np.exp(1j * ang)[:, None, None]).sum(0)
        _FLOW = (torch.tensor(np.exp(1j * np.angle(z)), dtype=torch.complex64, device=dev), torch.tensor(BASE, device=dev), float(1 / np.abs(z).mean()))
    return _FLOW


RET_MODEL = None              # retina_learn.RetinaL (학습된 망막) — None 이면 고정 망막 v3


def run(br, dirs, seeds, T_s=20.0, r_ref=R_REF, locked=False, ablate=None, verbose=True, vis_gain=None, adapt=None, g0=None, maze=None, thermo=None, tail_every=4, fine_log=False, bout=None):
    """vis_gain: t(s) → 시각 되먹임 이득 (스칼라). 망막에 넘기는 위치를 X_ret += g_v·ΔX 로 누적 (방향은 그대로).
    adapt: dict(eta, pi, lam, gmin, gmax, tau_f, f0, [tau_u, u0]) 면 실시간 운동 이득 학습 dg/dt = eta·pi·ε·m, ε = 앞쪽 흐름 (사전 믿음: 흐름 0), m = 평균 구동/2.89.
    g0: [B] 시작 운동 이득 (기본 1). 결과에 g [NS, B], flow [NS, B] 추가."""
    B = len(dirs); dirs = np.asarray(dirs, float); seeds = np.asarray(seeds)
    TH0 = np.deg2rad(np.array([np.random.default_rng(int(s)).uniform(-10, 10) for s in seeds]))
    L = RL.LoopRetina(B, dev)
    if RET_MODEL is not None:                                   # 학습된 망막 (retina_learn.RetinaL) 으로 바꿔 끼움
        import retina_learn as RLN; L.ret = RLN.Wrap(RET_MODEL)
    L.reset(3.0)
    if maze is not None:   # G4 흐름 안내 미로: 시작 칸 중심, 방향 = 시작 칸 흐름 방향 ± 10°
        X0, Y0 = np.full(B, maze.start_xy[0]), np.full(B, maze.start_xy[1]); TH0 = TH0 + np.deg2rad(maze.dir_deg(X0, Y0))
        body = BL.BodyBatch(B, X0=X0, Y0=Y0, TH0=TH0); exit_t = np.full(B, np.nan); nhit = np.zeros(B, int)
    elif thermo is not None:   # T0 온도 기울기: 상자 안 무작위 시작
        body = BL.BodyBatch(B, X0=thermo.X0, Y0=thermo.Y0, TH0=thermo.TH0); Trec = np.zeros((int(T_s / 0.005), B), np.float32)
    else:
        body = BL.BodyBatch(B, TH0=TH0)
    br.loop_init(B, seed=int(seeds[0]) * 1000 + B)
    if ablate is not None:
        keep_b = br.b.data.clone(); br.b.data[torch.as_tensor(ablate, device=dev)] = -100.0
    tt = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float32)
    th_rel = tt(np.deg2rad(dirs)); NS = int(T_s / 0.005)
    rec = np.zeros((NS, B, 7), np.float32); tail = np.zeros((NS // tail_every + 1, B, 15), np.float16); fine = np.zeros((NS * 5, B, 18), np.float32) if fine_log else None   # 1 ms 마다 X Y TH ang[15]
    u = np.zeros(B); eff = np.zeros(B); pas = np.zeros(B, bool); urec = np.zeros((NS, B), np.float32)
    bE = np.zeros(B); b_on = np.full(B, -9.0); b_end = np.full(B, -9.0); nb = np.zeros(B, int)
    g = np.ones(B) if g0 is None else np.array(g0, float).copy(); grec = np.zeros((NS, B), np.float32); frec = np.zeros((NS, B), np.float32)
    EP, BT, GR = flow_readout(); fl = np.zeros(B); Xr = body.state[:, 0].astype(float).copy(); Yr = body.state[:, 1].astype(float).copy(); Xp, Yp = Xr.copy(), Yr.copy()
    t0 = time.time()
    try:
        for k in range(NS):
            st = body.state
            TH = tt(st[:, 2])
            th = th_rel + TH if locked else th_rel
            if maze is not None: th = tt(np.deg2rad(maze.dir_deg(st[:, 0], st[:, 1])))   # 지금 칸의 바닥 흐름 방향 (세계 좌표)
            gv = 1.0 if vis_gain is None else float(vis_gain(k * 0.005))
            dX, dY = st[:, 0] - Xp, st[:, 1] - Yp; Xp, Yp = st[:, 0].astype(float).copy(), st[:, 1].astype(float).copy()
            if locked:   # 물고기 기준 줄무늬: 물고기 좌표계에서 그림 (앞·옆 이동량을 머리 방향 기준으로 누적). 2026-12-11 고침 — 전에는 세계 위치 × 머리 흔들림이 가짜 흐름을 만듦
                c_, s_ = np.cos(st[:, 2]), np.sin(st[:, 2]); Xr += gv * (dX * c_ + dY * s_); Yr += gv * (-dX * s_ + dY * c_)
                X = L.step(tt(Xr), tt(Yr), tt(np.zeros(B)), th_rel, k * 0.005)
            else:
                Xr += gv * dX; Yr += gv * dY
                if thermo is not None and getattr(thermo, "static_retina", False):   # 균일 바닥: 망막 출력이 상수 → 2 s 안정 뒤 고정 (같은 값, 계산만 줄임)
                    if k < 400: X = L.step(tt(Xr), tt(Yr), TH, th, k * 0.005, contrast=tt(np.zeros(B)))
                elif maze is not None and hasattr(maze, "contrast"):   # T2: 칸마다 대비 (갈림길 0)
                    X = L.step(tt(Xr), tt(Yr), TH, th, k * 0.005, contrast=tt(maze.contrast(st[:, 0], st[:, 1])))
                else:
                    X = L.step(tt(Xr), tt(Yr), TH, th, k * 0.005, contrast=tt(np.zeros(B)) if thermo is not None else None)
            v = (((X[:, :, 3:6].mean(-1) - BT).to(torch.complex64) * EP).sum((1, 2)) * GR).real.cpu().numpy()   # 앞쪽 흐름
            tf = (adapt or {}).get("tau_f", 0.1); fl += (v - fl) * (0.005 / tf)
            R, _ = br.loop_step(X)
            rL, rR = (v_.cpu().numpy() for v_ in br.cmd_rates(R))
            dL, dR = BL.drive_from_rates(rL, rR, r_ref, gain=g)
            if adapt is not None and adapt.get("u0"):   # 헛수고 누적 (G3): 헤엄쳤는데 흐름 오차가 남으면 u 가 쌓이고 구동을 줄임 [가정: NE + 성상세포]
                if adapt.get("u_off") is not None:   # 스위치 (히스테리시스): u > u0 → 수동 상태 (구동 × s_pas), u < u_off 까지 유지 [가정: 성상세포 → 후뇌 억제 세포, Mu 2019]
                    pas = np.where(u > adapt["u0"], True, np.where(u < adapt["u_off"], False, pas)); sup = np.where(pas, adapt.get("s_pas", 0.2), 1.0)
                else:
                    sup = 1.0 / (1.0 + (u / adapt["u0"]) ** adapt.get("nexp", 4))
                dL, dR = dL * sup, dR * sup
                eff_in = eff if adapt.get("effort") == "mn" else (dL + dR) / 2 / BL.STIM0   # "mn": 노력 = 직전 5 ms 운동 뉴런 발화 여부 (헤엄 안 하면 u 가 줄어듦) — 2026-12-11 수정
                if adapt.get("tau_d"):   # 비대칭: 헤엄칠 때만 오차 쪽으로 (τ_u), 쉴 때는 천천히 사라짐 (τ_d) [가정: 성상세포 칼슘의 느린 감쇠]
                    u += 0.005 * (eff_in * (np.maximum(fl - adapt.get("f0", 0.0), 0) - u) / adapt["tau_u"] - (1 - eff_in) * u / adapt["tau_d"])
                else:
                    u += 0.005 * (eff_in * np.maximum(fl - adapt.get("f0", 0.0), 0) - u) / adapt["tau_u"]
            urec[k] = u
            if adapt is not None:
                m = (dL + dR) / 2 / BL.STIM0
                eps = fl - adapt.get("f0", 0.0)        # 오차 = 감각 − (세상이 정지했을 때의 예측 읽기 f0)
                # 자유에너지 F = ½π ε² + ½λ (g − 1)² 의 기울기: 오차 항 + 타고난 값 (g = 1) 쪽으로 당기는 사전 분포 항
                g = np.clip(g + 0.005 * adapt["eta"] * (adapt.get("pi", 1.0) * eps * m - adapt.get("lam", 0.0) * (g - 1.0)), adapt.get("gmin", 0.5), adapt.get("gmax", 4.0))
            grec[k] = g; frec[k] = fl
            if bout is not None:   # bout 단위 헤엄 [가정: 후뇌 증거 적분 → 문턱 → bout, Dragomir 2020 / Bahl & Engert 2020]
                tnow = k * 0.005; me = (dL + dR) / 2 / BL.STIM0
                rest = tnow >= b_end + bout.get("refr", 0.2)
                bE = np.where(rest, bE + 0.005 * (me - bE / bout.get("tau", 1.0)), 0.0)
                go = rest & (bE >= bout.get("thr", 0.45)) & (tnow >= b_end)
                b_on = np.where(go, tnow, b_on); b_end = np.where(go, tnow + bout.get("dur", 0.3), b_end); bE = np.where(go, 0.0, bE)
                inb = tnow < b_end
                dif = bout.get("turn", 2.0) * (dL - dR) / 2; base = np.where(tnow - b_on < 0.02, bout.get("kick", 5.0), bout.get("floor", 4.0))
                dL = np.where(inb, np.clip(base + dif, 0, 8), 0.0); dR = np.where(inb, np.clip(base - dif, 0, 8), 0.0)
                nb += go
            if thermo is not None:
                aL, aR = thermo.drive(k * 0.005, st[:, 0].astype(float), st[:, 2].astype(float)); dL, dR = dL + aL, dR + aR; Trec[k] = thermo.temp(st[:, 0])
            if maze is not None and hasattr(maze, "drive"):
                aL, aR = maze.drive(k * 0.005, st[:, 0].astype(float), st[:, 1].astype(float), st[:, 2].astype(float)); dL, dR = dL + aL, dR + aR
            if maze is not None or thermo is not None: pre_xy = body.state[:, :2].astype(float).copy()
            lg, mn_ = body.step(dL, dR, 5); eff = (mn_.sum((1, 2)) > 0).astype(float)
            if thermo is not None:
                for i in range(B):
                    hit = thermo.collide(pre_xy[i], lg[i, -1, :2].astype(float))
                    if hit is not None: body.push(i, *hit); lg[i, -1, :2] = body.state[i, :2]
            if maze is not None:
                for i in range(B):
                    hit = maze.collide(pre_xy[i], lg[i, -1, :2].astype(float))
                    if hit is not None:
                        body.push(i, *hit); lg[i, -1, :2] = body.state[i, :2]; nhit[i] += 1
                    if np.isnan(exit_t[i]) and maze.at_exit(*body.state[i, :2]):
                        exit_t[i] = (k + 1) * 0.005
                        if hasattr(maze, "on_exit"): maze.on_exit(i, *body.state[i, :2], exit_t[i])
            rec[k] = np.c_[lg[:, -1, :3], rL, rR, dL, dR]
            if maze is not None and hasattr(maze, "on_exit") and not np.isnan(exit_t).any():   # T2: 모두 도착하면 시행 끝
                rec, grec = rec[:k + 1], grec[:k + 1]; break
            if k % tail_every == 0: tail[k // tail_every] = lg[:, -1, 8:23]
            if fine_log: fine[5 * k:5 * k + 5] = np.concatenate([lg[:, :, :3], lg[:, :, 8:23]], 2).transpose(1, 0, 2)
    finally:
        body.close()
        if ablate is not None: br.b.data.copy_(keep_b)
    if verbose: print(f"  루프 {B} 마리 × {T_s:.0f} s: {time.time() - t0:.0f} s", flush=True)
    out = dict(rec=rec, tail=tail, dirs=dirs, seeds=seeds, locked=locked, g=grec, flow=frec, u=urec)
    if fine_log: out['fine'] = fine
    if bout is not None: out['n_bouts'] = nb
    if maze is not None: out.update(exit_t=exit_t, nhit=nhit)
    if thermo is not None: out.update(T=Trec, bouts=np.array(thermo.log))
    return out


def heading_success(rec, dirs, t_from=15.0, tol=45.0):
    k = int(t_from / 0.005)
    th = rec[k:, :, 2]; m = np.angle(np.exp(1j * th).mean(0))
    err = (np.degrees(m) - dirs + 180) % 360 - 180
    return np.abs(err) <= tol, err


def run_many(br, dirs, seeds, chunk=32, **kw):
    """방향 × seed 모든 조합 (묶음 chunk 마리씩)"""
    D, S = np.meshgrid(dirs, seeds, indexing="ij"); D, S = D.ravel(), S.ravel()
    outs = [run(br, D[i:i + chunk], S[i:i + chunk], **kw) for i in range(0, len(D), chunk)]
    return dict(rec=np.concatenate([o["rec"] for o in outs], 1), tail=np.concatenate([o["tail"] for o in outs], 1), dirs=D, seeds=S)
