// 1-3: 척수(Roussel 2021, 150 세포) + 근육 + 2차원 물속 몸을 "조금씩" 진행하는 C 인터페이스 (폐쇄 루프용).
// 식·매개변수는 scripts/swim/body_spinal.hpp 그대로 (open_loop.cpp 와 같은 한 ms 처리). 물고기마다 핸들 하나.
// 빌드: g++ -O3 -shared -fPIC -I../swim loop_body.cpp -o libloopbody.so
#include "body_spinal.hpp"
#include "body_torque.hpp"
// 근육 2 (토크 몸용): 운동뉴런 스파이크 → 쌍지수 twitch (오름 τr, 내림 τd, 봉우리 1 로 정규화) → 활성 a = c^n/(c^n+K^n) → 힘 = Fmax·너비·높이·a
//   → 관절 토크 = 모멘트 팔 (반폭) × (왼 - 오른).  tp = [kappa0, tauc(s), tau_r(ms), tau_d(ms), K, n, Fmax, kexp]
struct Muscle2 { double xr[15][2] = {{0}}, xd[15][2] = {{0}}, tp[8], arm[15], area[15], norm = 1, dr = 0, dd = 0;
  void setup(const double* tp_, const double* geo) { for (int i = 0; i < 8; i++) tp[i] = tp_[i];
    dr = exp(-.1 / tp[2]); dd = exp(-.1 / tp[3]); double tpk = tp[2] * tp[3] / (tp[3] - tp[2]) * log(tp[3] / tp[2]); norm = 1 / (exp(-tpk / tp[3]) - exp(-tpk / tp[2]));
    const int NH = Body::NH, N = Body::N; for (int j = 0; j < 15; j++) { double w = .5 * (geo[2 + NH + j - (j > 0)] + geo[2 + NH + j]), h = .5 * (geo[2 + N + NH + j - (j > 0)] + geo[2 + N + NH + j]); arm[j] = w / 2; area[j] = w * h; } }
  void step(const char* sp, const int* type, const int* side, const int* k, int n, double* tau, double* act) {
    for (int j = 0; j < 15; j++) for (int s = 0; s < 2; s++) { xr[j][s] *= dr; xd[j][s] *= dd; }
    for (int i = 0; i < n; i++) if (sp[i] && type[i] == 0) { xr[k[i]][side[i]] += 1; xd[k[i]][side[i]] += 1; }
    for (int j = 0; j < 15; j++) { double a[2]; for (int s = 0; s < 2; s++) { double c = std::max(0.0, norm * (xd[j][s] - xr[j][s])), cn = pow(c, tp[5]); a[s] = cn / (cn + pow(tp[4], tp[5])); }
      tau[j] = tp[6] * area[j] * arm[j] * (a[0] - a[1]); if (act) { act[2 * j] = a[0]; act[2 * j + 1] = a[1]; } } }
};
struct Fish { Spinal S; Body B; Muscle M; double tgt[15]; const int *type, *side, *k; int n; double prm[5]; int cnt[1024] = {0};
  BodyT* T = nullptr; Muscle2 M2; double tau[15] = {0}; ~Fish() { delete T; } };   // cnt: 세포별 스파이크 수 (fish_spikes 로 읽고 지움, 보기용 — 동역학 영향 없음)
extern "C" void* fish_new(int n, int ns, const int* pre, const int* post, const int* d, const float* w, int ng, const int* gp, const int* gq, const float* gw,
                          const float* par, const int* inh, const int* type, const int* side, const int* k, const double* prm, double X0, double Y0, double TH0) {
  Fish* f = new Fish(); f->S.init(n, ns, pre, post, d, w, ng, gp, gq, gw, par, inh); f->B.init(prm[0], prm[1], prm[2]);
  f->B.X = X0; f->B.Y = Y0; f->B.TH = TH0; f->type = type; f->side = side; f->k = k; f->n = n; for (int i = 0; i < 5; i++) f->prm[i] = prm[i];
  for (double& x : f->tgt) x = 0; return f;
}

// V3 몸 (zebrafish_body_physics_handoff.md): fit_head_tail_v3.cpp replay_v3 와 같은 조각 초기화. p[6]=[kt,kn,cd,Ca,Ch,Cha], g[59]=[Lh,Lt,width19,tissue19,hydro19]
// X, Y, TH 는 그대로 둠 (TH=머리 방향, X/Y=머리 끝). 척수·근육은 바꾸지 않음.
void init_v3(Body& b, const double* p, const double* g) {
  b.init(p[0], p[1], p[2]); const double Lh = g[0], Lt = g[1];
  for (int i = 0; i < Body::N; i++) { bool H = i < Body::NH; double s = H ? (i + .5) / Body::NH : (i - Body::NH + .5) * 3. / Body::NT;
    double w0 = H ? .55 : .50 * pow(1 - s / 3.2, 1.6) + .03, h0 = H ? .60 : .55 - .20 * s / 3;
    double width = g[2 + i], height = g[2 + Body::N + i], hydro = g[2 + 2 * Body::N + i];
    b.ds[i] = H ? Lh / Body::NH : Lt / Body::NT;
    b.m[i] = M_PI / 4 * width * height * b.ds[i]; b.ma[i] = M_PI / 4 * hydro * hydro * b.ds[i] * p[3];
    b.ct[i] = p[0] * b.ds[i] * width / w0; b.cn[i] = p[1] * b.ds[i] * hydro / h0; b.cq[i] = .5 * p[2] * hydro * b.ds[i];
    if (H) { b.ct[i] *= p[4]; b.cn[i] *= p[4]; b.cq[i] *= p[4]; b.ma[i] *= p[5]; } }
}
// 토크 몸으로 바꿈: V3 계수·기하 + 근육 2. 위치·방향은 유지, 정지에서 시작.
extern "C" void fish_set_torque(void* h, const double* p, const double* g, const double* tp) { Fish* f = (Fish*)h; delete f->T; f->T = new BodyT();
  init_v3(f->T->g, p, g); f->T->g.X = f->B.X; f->T->g.Y = f->B.Y; f->T->g.TH = f->B.TH; f->T->setup_g(tp[0], tp[1], g, tp[7]); f->M2.setup(tp, g); }
extern "C" void fish_set_v3(void* h, const double* p, const double* g) { Fish* f = (Fish*)h; double X = f->B.X, Y = f->B.Y, TH = f->B.TH; init_v3(f->B, p, g); f->B.X = X; f->B.Y = Y; f->B.TH = TH; }
// 미로 벽 (G4): 머리 끝을 (dx, dy) 만큼 밀어내고, 벽 안쪽 법선 n 쪽으로 들어가던 선운동량 성분을 없앰 (비탄성, 머리 끝 한 점만 검사 [단순화]).
extern "C" void fish_push(void* h, double dx, double dy, double nx, double ny) { Fish* f = (Fish*)h; f->B.X += dx; f->B.Y += dy;
  double pn = f->B.P[0] * nx + f->B.P[1] * ny; if (pn < 0) { f->B.P[0] -= pn * nx; f->B.P[1] -= pn * ny; } }
extern "C" void fish_free(void* h) { delete (Fish*)h; }
// n_ms 동안 하행 구동 dL[t], dR[t] (ms 마다) 로 진행. log [n_ms x 24]: X Y TH vx vy E vF tipY ang[15] ; mn [n_ms x 2] 운동뉴런 스파이크 (왼, 오른)
extern "C" void fish_step_t(void* h, int n_ms, const float* dL, const float* dR, float* log, int* mn, double* taulog);
extern "C" void fish_step(void* h, int n_ms, const float* dL, const float* dR, float* log, int* mn) { fish_step_t(h, n_ms, dL, dR, log, mn, nullptr); }
// taulog [n_ms x 15]: ms 평균 관절 근육 토크 (토크 몸일 때만, nN·mm)
extern "C" void fish_step_t(void* h, int n_ms, const float* dL, const float* dR, float* log, int* mn, double* taulog) {
  Fish* f = (Fish*)h; Spinal& S = f->S; Body& B0 = f->B;
  for (int t = 0; t < n_ms; t++) { mn[2 * t] = mn[2 * t + 1] = 0; Body& B = f->T ? f->T->g : B0;
    for (int q = 0; q < 10; q++) { S.step(f->type, f->side, f->k, dL[t], dR[t]);
      if (f->T) { f->M2.step(S.sp.data(), f->type, f->side, f->k, f->n, f->tau, nullptr); if (S.t < 3000) for (double& x : f->tau) x = 0; f->T->step(1e-4, f->tau);
        if (taulog) for (int j = 0; j < 15; j++) taulog[15 * t + j] += f->tau[j] / 10; }
      else { f->M.step(S.sp.data(), f->type, f->side, f->k, f->n, f->tgt, f->prm[3]); if (S.t < 3000) for (double& x : f->tgt) x = 0; B.step(1e-4, f->tgt, f->prm[4] * 1e-3); }
      for (int i = 0; i < f->n; i++) if (S.sp[i]) { f->cnt[i]++; if (f->type[i] == 0) mn[2 * t + f->side[i]]++; } }
    float* L = log + 24 * t; L[0] = B.X; L[1] = B.Y; L[2] = B.TH; L[3] = B.vx_cm; L[4] = B.vy_cm; L[5] = B.E; double c = cos(B.TH), s = sin(B.TH); L[6] = c * B.vx_cm + s * B.vy_cm; L[7] = B.py[Body::N - 1];
    for (int j = 0; j < 15; j++) L[8 + j] = B.ang[j]; }
}
// 마지막 호출 뒤 세포별 스파이크 수를 out[n] 에 복사하고 0 으로
extern "C" void fish_spikes(void* h, int* out) { Fish* f = (Fish*)h; for (int i = 0; i < f->n; i++) { out[i] = f->cnt[i]; f->cnt[i] = 0; } }
