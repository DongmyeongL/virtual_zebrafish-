// 관절 토크 몸 (2026-12-11). 일반화 좌표 q = [X, Y, TH, a0..a14] (18 자유도) 를 라그랑주 운동 방정식으로 푼다.
//  - 운동 에너지 T = Σ_i ½ u_iᵀ A_i u_i + ½ I_i ω_i² ,  A_i = m_i I + ma_i N_i N_iᵀ (몸 질량 + 법선 부가 질량), I_i = m_i ds_i²/12
//    u_i = J_i(q) q̇ (조각 중심 속도), ω_i = 조각 각속도.  ∂T/∂q 는 중심 차분 (TH 와 관절 각; X, Y 에는 무관).
//  - 물 저항 (Body 와 같은 식): f_i = -(cn_i + cq_i |u_n|) u_n N - ct_i u_t T   → 일반화 힘 Σ J_iᵀ f_i (반-음해: |u_n| 만 이전 값)
//  - 관절 j: τ_j(근육) - κ_j a_j - c_j ȧ_j  (탄성·점성 음해)
//  적분 (운동량 형태, 반-음해 오일러):  p ← p + dt (∂T/∂q + Q),  M(q_pred) q̇_new = p_new,  q ← q + dt q̇_new
//  기하·계수는 Body (init 또는 init_v3) 에서 그대로 가져온다. 좌표 규약도 Body 와 같다 (X, Y = 머리 끝, TH = 머리 방향, ang>0 = 왼쪽 굽음).
#pragma once
#include "body_spinal.hpp"
struct BodyT {
  static const int N = Body::N, NH = Body::NH, NT = Body::NT, D = 3 + NT;
  Body g;                                  // 기하·계수·로그용 (g.ang, g.px … 를 현재 상태로 맞춰 둔다)
  double q[D] = {0}, qd[D] = {0}, p[D] = {0}, kap[NT], cj[NT], I[N];
  double E = 0, vx_cm = 0, vy_cm = 0; bool started = false;
  double J[N][2][D], JW[N][D], NX[N], NY[N];   // 현재 q 에서의 자코비안·법선 (world)
  double RX[N], RY[N], PX[NT + 1], PY[NT + 1];  // world 조각 중심, 회전축 (0 = 머리 끝 (TH), 1+j = 관절 j)
  int mode = 2;                             // 2 = 속도 형태 선형화 음해 (기본), 1 = 운동량 형태 + 해석 F 선형화, 0 = 중심 차분 + 양해 (시험용)
  // kappa0: 첫 관절 강성 (mg mm²/s² = nN·mm 단위계와 같음), 뒤쪽은 단면 (너비·높이³) 비례. tauc: 점성/탄성 시간 (s)
  void setup_g(double kappa0, double tauc, const double* geo, double kexp = 1) { setup(kappa0, tauc, geo + 2, geo + 2 + N, kexp); }   // geo = V3 g[59]
  void setup(double kappa0, double tauc, const double* width, const double* height, double kexp = 1) {   // κ_j = κ0 (단면 w h³ / 첫 관절)^kexp
    double r0 = width[NH] * pow(height[NH], 3);
    for (int j = 0; j < NT; j++) { double w = .5 * (width[NH + j - (j > 0)] + width[NH + j]), h = .5 * (height[NH + j - (j > 0)] + height[NH + j]);
      kap[j] = kappa0 * pow(w * h * h * h / r0, kexp); cj[j] = kap[j] * tauc; }
    for (int i = 0; i < N; i++) I[i] = g.m[i] * g.ds[i] * g.ds[i] / 12;
  }
  void kin(const double* qq) {             // qq 에서 J, JW, N 계산 (g 의 px/py/tha 도 갱신)
    for (int j = 0; j < NT; j++) g.ang[j] = qq[3 + j]; g.shape();
    double c = cos(qq[2]), s = sin(qq[2]);
    double jx[NT], jy[NT];                  // 관절 위치 (몸 좌표) = 꼬리 조각 NH+j 의 시작점
    for (int j = 0; j < NT; j++) { int i = NH + j; jx[j] = g.px[i] - .5 * g.ds[i] * cos(g.tha[i]); jy[j] = g.py[i] - .5 * g.ds[i] * sin(g.tha[i]);
      PX[1 + j] = qq[0] + c * jx[j] - s * jy[j]; PY[1 + j] = qq[1] + s * jx[j] + c * jy[j]; }
    PX[0] = qq[0]; PY[0] = qq[1];
    for (int i = 0; i < N; i++) {
      double rx = c * g.px[i] - s * g.py[i], ry = s * g.px[i] + c * g.py[i]; RX[i] = qq[0] + rx; RY[i] = qq[1] + ry;
      for (int k = 0; k < D; k++) { J[i][0][k] = J[i][1][k] = 0; JW[i][k] = 0; }
      J[i][0][0] = 1; J[i][1][1] = 1; J[i][0][2] = -ry; J[i][1][2] = rx; JW[i][2] = 1;
      for (int j = 0; j < NT && NH + j <= i; j++) {   // 관절 j 가 +δ → 먼 쪽이 -δ 회전
        double dx = g.py[i] - jy[j], dy = -(g.px[i] - jx[j]);
        J[i][0][3 + j] = c * dx - s * dy; J[i][1][3 + j] = s * dx + c * dy; JW[i][3 + j] = -1; }
      NX[i] = c * g.nx[i] - s * g.ny[i]; NY[i] = s * g.nx[i] + c * g.ny[i];
    }
  }
  // 해석적 ∂T/∂q (F) 와 그 q̇ 미분 G = ∂F/∂q̇ (kin(q) 뒤에 호출). 회전축 c 의 부호 sc: TH +1, 관절 -1; 조각 i 는 축 c 의 먼 쪽이면 영향.
  void FG(const double* v, double* F, double G[D][D]) {
    for (int a = 0; a < D; a++) { F[a] = 0; for (int b = 0; b < D; b++) G[a][b] = 0; }
    for (int i = 0; i < N; i++) {
      int nc = i < NH ? 1 : 2 + (i - NH);                   // 이 조각에 영향 주는 회전축 수 (0..nc-1)
      double ux = 0, uy = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * v[k]; uy += J[i][1][k] * v[k]; }
      double un = ux * NX[i] + uy * NY[i], m = g.m[i], ma = g.ma[i];
      double Aux = m * ux + ma * un * NX[i], Auy = m * uy + ma * un * NY[i];
      double w[NT + 1], sc[NT + 1]; for (int c = 0; c < nc; c++) { sc[c] = c ? -1 : 1; w[c] = sc[c] * v[2 + c]; }
      double Sx[NT + 2], Sy[NT + 2], Wc[NT + 1]; Sx[nc] = Sy[nc] = 0;      // Sx[k] = Σ_{c≥k} w_c (r - P_c) , Wc[k] = Σ_{c<k} w_c
      for (int c = nc - 1; c >= 0; c--) { Sx[c] = Sx[c + 1] + w[c] * (RX[i] - PX[c]); Sy[c] = Sy[c + 1] + w[c] * (RY[i] - PY[c]); }
      double acc = 0; for (int c = 0; c < nc; c++) { Wc[c] = acc; acc += w[c]; }
      for (int k = 0; k < nc; k++) {
        double sk = sc[k], dux = -sk * ((Wc[k] + w[k]) * (RX[i] - PX[k]) + Sx[k + 1]), duy = -sk * ((Wc[k] + w[k]) * (RY[i] - PY[k]) + Sy[k + 1]);
        double dNx = -sk * NY[i], dNy = sk * NX[i], udN = ux * dNx + uy * dNy;
        F[2 + k] += Aux * dux + Auy * duy + ma * un * udN;
        for (int b = 0; b < D; b++) {
          double jx = J[i][0][b], jy = J[i][1][b]; if (jx == 0 && jy == 0) continue;
          double jn = jx * NX[i] + jy * NY[i], Ajx = m * jx + ma * jn * NX[i], Ajy = m * jy + ma * jn * NY[i];
          double djx = 0, djy = 0;
          if (b >= 2) { int cb = b - 2; int pv = cb > k ? cb : k; djx = -sc[cb] * sk * (RX[i] - PX[pv]); djy = -sc[cb] * sk * (RY[i] - PY[pv]); }
          G[2 + k][b] += Ajx * dux + Ajy * duy + Aux * djx + Auy * djy + ma * jn * udN + ma * un * (jx * dNx + jy * dNy);
        } } }
  }
  double Tval(const double* qq, const double* v) {
    kin(qq); double T = 0;
    for (int i = 0; i < N; i++) { double ux = 0, uy = 0, w = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * v[k]; uy += J[i][1][k] * v[k]; w += JW[i][k] * v[k]; }
      double un = ux * NX[i] + uy * NY[i]; T += .5 * (g.m[i] * (ux * ux + uy * uy) + g.ma[i] * un * un + I[i] * w * w); }
    return T;
  }
  void mass(double M[D][D]) {              // 현재 kin 상태에서 M
    for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) M[a][b] = 0;
    for (int i = 0; i < N; i++) { double A00 = g.m[i] + g.ma[i] * NX[i] * NX[i], A01 = g.ma[i] * NX[i] * NY[i], A11 = g.m[i] + g.ma[i] * NY[i] * NY[i];
      for (int a = 0; a < D; a++) { double x = A00 * J[i][0][a] + A01 * J[i][1][a], y = A01 * J[i][0][a] + A11 * J[i][1][a];
        for (int b = a; b < D; b++) M[a][b] += x * J[i][0][b] + y * J[i][1][b] + I[i] * JW[i][a] * JW[i][b]; } }
    for (int a = 0; a < D; a++) for (int b = 0; b < a; b++) M[a][b] = M[b][a];
  }
  void start(const double* v0 = nullptr) {  // g.X/Y/TH/ang/angv 에서 상태 시작. v0 = [Ẋ, Ẏ, TḢ] (머리 끝, world) 또는 정지
    q[0] = g.X; q[1] = g.Y; q[2] = g.TH; for (int j = 0; j < NT; j++) { q[3 + j] = g.ang[j]; qd[3 + j] = g.angv[j]; }
    for (int k = 0; k < 3; k++) qd[k] = v0 ? v0[k] : 0;
    kin(q); double M[D][D]; mass(M); for (int a = 0; a < D; a++) { p[a] = 0; for (int b = 0; b < D; b++) p[a] += M[a][b] * qd[b]; } started = true;
  }
  // dt 초, 관절 토크 tau[NT] (근육). drag=false 면 물 저항 끔 (보존 시험용), joint=false 면 관절 탄성·점성 끔
  int nsub = 1;                             // 한 step 을 nsub 개로 쪼갬 (원심력 항이 양해라 dt 가 크면 발산)
  void step(double dt, const double* tau, bool drag = true, bool joint = true) { for (int s = 0; s < nsub; s++) step1(dt / nsub, tau, drag, joint); }
  void step1(double dt, const double* tau, bool drag, bool joint) {
    if (!started) start();
    if (mode == 2) { step2(dt, tau, drag, joint); return; }
    double F[D] = {0}, Dm[D][D] = {{0}}, h = 1e-6, qq[D], Gm[D][D] = {{0}};
    if (mode == 0) for (int k = 2; k < D; k++) { std::memcpy(qq, q, sizeof q); qq[k] += h; double Tp = Tval(qq, qd); qq[k] -= 2 * h; double Tm = Tval(qq, qd); F[k] = (Tp - Tm) / (2 * h); }
    kin(q); if (mode == 1) FG(qd, F, Gm); double pw = 0;
    if (drag) for (int i = 0; i < N; i++) {
      double ux = 0, uy = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * qd[k]; uy += J[i][1][k] * qd[k]; }
      double tx = NY[i], ty = -NX[i], un = ux * NX[i] + uy * NY[i], ut = ux * tx + uy * ty, kn = g.cn[i] + g.cq[i] * fabs(un), kt = g.ct[i];
      pw += kn * un * un + kt * ut * ut;
      double K00 = kn * NX[i] * NX[i] + kt * tx * tx, K01 = kn * NX[i] * NY[i] + kt * tx * ty, K11 = kn * NY[i] * NY[i] + kt * ty * ty;
      for (int a = 0; a < D; a++) { double x = K00 * J[i][0][a] + K01 * J[i][1][a], y = K01 * J[i][0][a] + K11 * J[i][1][a];
        for (int b = 0; b < D; b++) Dm[a][b] += x * J[i][0][b] + y * J[i][1][b]; } }
    // F(q̇_new) ≈ F + G (q̇_new - q̇) 이고 F 는 q̇ 의 2차식이라 G q̇ = 2F → 우변 p + dt(F - G q̇) = p - dt F, 좌변에 -dt G
    double rhs[D]; for (int k = 0; k < D; k++) rhs[k] = p[k] + (mode == 1 ? -dt * F[k] : dt * F[k]);
    double L[D][D]; for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) L[a][b] = dt * (Dm[a][b] - Gm[a][b]);
    for (int j = 0; j < NT; j++) { int k = 3 + j; rhs[k] += dt * tau[j]; if (joint) { rhs[k] -= dt * kap[j] * q[k]; L[k][k] += dt * cj[j] + dt * dt * kap[j]; } }
    double qp[D]; for (int k = 0; k < D; k++) qp[k] = q[k] + dt * qd[k]; kin(qp); double M[D][D]; mass(M);
    for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) L[a][b] += M[a][b];
    double x[D]; if (mode == 1) lu(L, rhs, x); else chol(L, rhs, x);
    for (int a = 0; a < D; a++) { double s = 0; for (int b = 0; b < D; b++) s += M[a][b] * x[b]; p[a] = s; qd[a] = x[a]; }
    for (int k = 0; k < D; k++) q[k] += dt * qd[k];
    E += pw * dt; sync();
  }
  void sync() {                             // g 를 현재 상태로 (로그·그림용)
    g.X = q[0]; g.Y = q[1]; g.TH = q[2]; for (int j = 0; j < NT; j++) { g.ang[j] = q[3 + j]; g.angv[j] = qd[3 + j]; } g.vx = qd[0]; g.vy = qd[1]; g.om = qd[2];
    kin(q); double mx = 0, my = 0, mt = 0; for (int i = 0; i < N; i++) { double ux = 0, uy = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * qd[k]; uy += J[i][1][k] * qd[k]; } mx += g.m[i] * ux; my += g.m[i] * uy; mt += g.m[i]; }
    vx_cm = mx / mt; vy_cm = my / mt; g.vx_cm = vx_cm; g.vy_cm = vy_cm; g.E = E;
  }
  // 속도 형태: M q̈ + c(q,q̇) = Q,  c = Ṁq̇ - ∂T/∂q = Gᵀq̇ - F.  c 를 q̇ 에 대해 선형화 (Jc = Gᵀ + Ṁ - G, Jc q̇ = 2c) 해 음해 오일러:
  //   (M + dt (Jc + D + C + dt K)) q̇_new = M q̇ + dt (τ - K q + c)
  void step2(double dt, const double* tau, bool drag, bool joint) {
    static thread_local double Mp[D][D], Mm[D][D], M[D][D], Gm[D][D], L[D][D];
    double nv = 0; for (int k = 0; k < D; k++) nv += qd[k] * qd[k]; nv = sqrt(nv); double h = 1e-6 / (nv + 1e-9), qq[D];
    for (int k = 0; k < D; k++) qq[k] = q[k] + h * qd[k]; kin(qq); mass(Mp);
    for (int k = 0; k < D; k++) qq[k] = q[k] - h * qd[k]; kin(qq); mass(Mm);
    kin(q); mass(M); double F[D]; FG(qd, F, Gm);
    double c[D], rhs[D];
    for (int a = 0; a < D; a++) { double s = -F[a], r = 0; for (int k = 0; k < D; k++) { s += Gm[k][a] * qd[k]; r += M[a][k] * qd[k]; } c[a] = s; rhs[a] = r + dt * s; }
    for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) L[a][b] = M[a][b] + dt * (Gm[b][a] + (Mp[a][b] - Mm[a][b]) / (2 * h) - Gm[a][b]);
    double pw = 0;
    if (drag) for (int i = 0; i < N; i++) {
      double ux = 0, uy = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * qd[k]; uy += J[i][1][k] * qd[k]; }
      double tx = NY[i], ty = -NX[i], un = ux * NX[i] + uy * NY[i], ut = ux * tx + uy * ty, kn = g.cn[i] + g.cq[i] * fabs(un), kt = g.ct[i];
      pw += kn * un * un + kt * ut * ut;
      double K00 = kn * NX[i] * NX[i] + kt * tx * tx, K01 = kn * NX[i] * NY[i] + kt * tx * ty, K11 = kn * NY[i] * NY[i] + kt * ty * ty;
      for (int a = 0; a < D; a++) { double x = K00 * J[i][0][a] + K01 * J[i][1][a], y = K01 * J[i][0][a] + K11 * J[i][1][a]; if (x == 0 && y == 0) continue;
        for (int b = 0; b < D; b++) L[a][b] += dt * (x * J[i][0][b] + y * J[i][1][b]); } }
    for (int j = 0; j < NT; j++) { int k = 3 + j; rhs[k] += dt * tau[j]; if (joint) { rhs[k] -= dt * kap[j] * q[k]; L[k][k] += dt * cj[j] + dt * dt * kap[j]; } }
    double x[D]; lu(L, rhs, x);
    for (int k = 0; k < D; k++) { qd[k] = x[k]; q[k] += dt * qd[k]; }
    for (int a = 0; a < D; a++) { double s = 0; for (int b = 0; b < D; b++) s += M[a][b] * qd[b]; p[a] = s; }   // 보고용 운동량 (이전 q 의 M)
    E += pw * dt; sync();
  }
  // 역동역학: 주어진 q, q̇, q̈ 를 만들려면 필요한 일반화 힘 Q = M q̈ + c(q,q̇) - (물 저항). 관절 성분 = 몸 안 (근육 + 탄성·점성) 이 내야 할 토크,
  // 몸 성분 (X, Y, TH) = 아무것도 밀어 주지 않으므로 0 이어야 함 → 잔차는 몸 모델과 데이터의 불일치.
  void invdyn(const double* qq, const double* v, const double* acc, double* Q) {
    static thread_local double Mp[D][D], Mm[D][D], M[D][D], Gm[D][D]; double F[D];
    kin(qq); mass(M); FG(v, F, Gm);
    for (int a = 0; a < D; a++) { double s = -F[a]; for (int k = 0; k < D; k++) s += Gm[k][a] * v[k] + M[a][k] * acc[k]; Q[a] = s; }
    for (int i = 0; i < N; i++) {
      double ux = 0, uy = 0; for (int k = 0; k < D; k++) { ux += J[i][0][k] * v[k]; uy += J[i][1][k] * v[k]; }
      double tx = NY[i], ty = -NX[i], un = ux * NX[i] + uy * NY[i], ut = ux * tx + uy * ty, kn = g.cn[i] + g.cq[i] * fabs(un), kt = g.ct[i];
      double fx = -kn * un * NX[i] - kt * ut * tx, fy = -kn * un * NY[i] - kt * ut * ty;
      for (int a = 0; a < D; a++) Q[a] -= J[i][0][a] * fx + J[i][1][a] * fy; }
  }
  double energy(bool joint = true) { double e = Tval(q, qd); if (joint) for (int j = 0; j < NT; j++) e += .5 * kap[j] * q[3 + j] * q[3 + j]; return e; }
  static void lu(double A[D][D], const double* b, double* x) {
    double M[D][D + 1]; for (int i = 0; i < D; i++) { for (int j = 0; j < D; j++) M[i][j] = A[i][j]; M[i][D] = b[i]; }
    for (int i = 0; i < D; i++) { int p = i; for (int k = i + 1; k < D; k++) if (fabs(M[k][i]) > fabs(M[p][i])) p = k; if (p != i) for (int j = 0; j <= D; j++) std::swap(M[i][j], M[p][j]);
      for (int k = i + 1; k < D; k++) { double f = M[k][i] / M[i][i]; if (f != 0) for (int j = i; j <= D; j++) M[k][j] -= f * M[i][j]; } }
    for (int i = D - 1; i >= 0; i--) { double s = M[i][D]; for (int k = i + 1; k < D; k++) s -= M[i][k] * x[k]; x[i] = s / M[i][i]; }
  }
  static void chol(double A[D][D], const double* b, double* x) {
    double Lc[D][D] = {{0}}; for (int i = 0; i < D; i++) for (int j = 0; j <= i; j++) { double s = A[i][j]; for (int k = 0; k < j; k++) s -= Lc[i][k] * Lc[j][k]; Lc[i][j] = i == j ? sqrt(s) : s / Lc[j][j]; }
    double y[D]; for (int i = 0; i < D; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= Lc[i][k] * y[k]; y[i] = s / Lc[i][i]; }
    for (int i = D - 1; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < D; k++) s -= Lc[k][i] * x[k]; x[i] = s / Lc[i][i]; }
  }
};
