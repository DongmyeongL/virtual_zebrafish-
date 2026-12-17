#include "body_spinal.hpp"
extern "C" void open_loop(int T_ms, int n, int ns, const int* pre, const int* post, const int* d, const float* w, int ng, const int* gp, const int* gq, const float* gw, const float* par, const int* inh, const int* type, const int* side, const int* k,
  const float* dL, const float* dR, const double* prm, float* log /* T x 24 */, int* mn /* T x 2 */) {
  Spinal S; S.init(n, ns, pre, post, d, w, ng, gp, gq, gw, par, inh); Body B; B.init(prm[0], prm[1], prm[2]); Muscle M; double tgt[15];
  for (int t = 0; t < T_ms; t++) { mn[2 * t] = mn[2 * t + 1] = 0; for (int q = 0; q < 10; q++) { S.step(type, side, k, dL[t], dR[t]); M.step(S.sp.data(), type, side, k, n, tgt, prm[3]); if (S.t < 3000) for (double& x : tgt) x = 0; B.step(1e-4, tgt, prm[4] * 1e-3); for (int i = 0; i < n; i++) if (S.sp[i] && type[i] == 0) mn[2 * t + side[i]]++; }
    float* L = log + 24 * t; L[0] = B.X; L[1] = B.Y; L[2] = B.TH; L[3] = B.vx_cm; L[4] = B.vy_cm; L[5] = B.E; double c = cos(B.TH), s = sin(B.TH); L[6] = c * B.vx_cm + s * B.vy_cm; L[7] = B.py[Body::N - 1]; for (int j = 0; j < 15; j++) L[8 + j] = B.ang[j]; }
}
// 꼬리 각도를 직접 지정 (물리만 검증): ang_t [T_ms+1, 15]
extern "C" void replay(int T_ms, const float* at, const double* prm, float* log) { Body B; B.init(prm[0], prm[1], prm[2]); double tgt[15];
  for (int t = 0; t < T_ms; t++) { for (int q = 0; q < 10; q++) { for (int j = 0; j < 15; j++) tgt[j] = at[15 * t + j] + (at[15 * (t + 1) + j] - at[15 * t + j]) * q / 10.; B.step(1e-4, tgt, 1e-3); } float* L = log + 4 * t; L[0] = B.X; L[1] = B.Y; L[2] = B.TH; L[3] = B.E; } }
