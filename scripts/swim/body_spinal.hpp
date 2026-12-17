// 척수 SNN (Roussel 2021, 150 세포) + 근육 + 2차원 유체 속 몸.  단위: mm, s, mg (물 밀도 1 mg/mm^3, 점도 1 mg/(mm s))
#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstring>
struct Spinal {                       // dt = 0.1 ms
  int n, ns, ng; const int *pre, *post, *dly, *gp, *gq; const float *w, *gw, *par; const int *inh;
  std::vector<double> v, u, ea, eb, ia, ib, gi, vs; std::vector<std::vector<int>> out; static const int B = 1024;
  std::vector<float> qe, qi; std::vector<char> sp; long t = 0;
  std::vector<float> dL, dR; static const int DB = 1024;      // 하행 구동 지연선
  void init(int n_, int ns_, const int* pr, const int* po, const int* d, const float* w_, int ng_, const int* a, const int* b, const float* g, const float* p, const int* ih) {
    n = n_; ns = ns_; pre = pr; post = po; dly = d; w = w_; ng = ng_; gp = a; gq = b; gw = g; par = p; inh = ih;
    v.resize(n); u.resize(n); ea.assign(n, 0); eb = ea; ia = ea; ib = ea; gi = ea; vs = ea; sp.assign(n, 0); out.resize(n); qe.assign((size_t)n * B, 0); qi = qe; dL.assign(DB, 0); dR = dL;
    for (int i = 0; i < n; i++) { v[i] = par[11 * i + 9]; u[i] = par[11 * i + 10]; } for (int s = 0; s < ns; s++) out[pre[s]].push_back(s);
  }
  // type: 0 MN 1 dI6 2 V0v 3 V2a 4 V1 ; side 0 L 1 R
  void step(const int* type, const int* side, const int* k, float driveL, float driveR) {
    const double dt = 0.1; int h = t % B; dL[t % DB] = driveL; dR[t % DB] = driveR;
    for (int i = 0; i < n; i++) gi[i] = 0; for (int g = 0; g < ng; g++) gi[gq[g]] += gw[g] * (v[gp[g]] - v[gq[g]]);
    for (int i = 0; i < n; i++) {
      double E = 5.0 * qe[(size_t)i * B + h], I = 5.0 * qi[(size_t)i * B + h]; qe[(size_t)i * B + h] = qi[(size_t)i * B + h] = 0; if (t < 500) E = I = 0;
      ea[i] += E; eb[i] += E; ia[i] += I; ib[i] += I; ea[i] -= dt * ea[i] / 1.0; eb[i] -= dt * eb[i] / .5; ia[i] -= dt * ia[i] / 1.0; ib[i] -= dt * ib[i] / .5;
      double S = (ea[i] - eb[i]) * (0 - v[i]) + (ia[i] - ib[i]) * (-70 - v[i]) + gi[i];
      if (type[i] == 3) { long q = t - 180 - 32 * k[i]; if (q >= 0) S += (side[i] ? dR : dL)[q % DB]; }
      const float* p = par + 11 * i; sp[i] = 0;
      if (v[i] < p[4]) { double vo = v[i]; v[i] += dt / p[8] * (p[7] * (v[i] - p[5]) * (v[i] - p[6]) - u[i] + S); u[i] += dt * p[0] * (p[1] * (vo - p[5]) - u[i]); }
      else { v[i] = p[2]; u[i] += p[3]; sp[i] = 1; }
    }
    for (int i = 0; i < n; i++) if (sp[i]) for (int s : out[i]) { int d = std::max(1, std::min(B - 1, dly[s])); (inh[i] ? qi : qe)[(size_t)post[s] * B + (h + d) % B] += w[s]; }
    t++;
  }
};
struct Body {                         // 머리 1 mm(단단함) + 꼬리 3 mm 를 15 마디. 각 조각: 무게 m, 가로 부가 질량 ma, 저항
  static const int NT = 15, NH = 4, N = NT + NH; double ds[N], m[N], ma[N], ct[N], cn[N], cq[N], tl, ang[NT], angv[NT], act[NT][2]; double X = 0, Y = 0, TH = 0, P[3] = {0, 0, 0}, vx = 0, vy = 0, om = 0, E = 0; double px[N], py[N], nx[N], ny[N], qx[N], qy[N], qt[N], tha[N]; bool first = true;
  double vx_cm = 0, vy_cm = 0;
  void init(double kt, double kn, double cd) {
    for (int i = 0; i < N; i++) { bool H = i < NH; double s = H ? (i + .5) / NH : 1 + (i - NH + .5) * 3. / NT; ds[i] = H ? 1. / NH : 3. / NT;
      double wd = H ? .55 : .50 * std::pow(1 - (s - 1) / 3.2, 1.6) + .03, ht = H ? .60 : .55 - .20 * (s - 1) / 3 ;                       // 너비, 높이(지느러미 막 포함)
      double hb = H ? .6 : .5 * std::pow(1 - (s - 1) / 3.2, 1.2) + .05; m[i] = M_PI / 4 * wd * hb * ds[i]; ma[i] = M_PI / 4 * ht * ht * ds[i]; ct[i] = kt * ds[i]; cn[i] = kn * ds[i]; cq[i] = .5 * cd * ht * ds[i]; }
    std::memset(ang, 0, sizeof ang); std::memset(angv, 0, sizeof angv); std::memset(act, 0, sizeof act);
  }
  void shape() {                      // 몸 좌표계: 원점 = 머리 끝, 앞 = +x, 왼쪽 = +y. 꼬리는 -x 쪽. ang > 0 = 왼쪽으로 굽음
    double x = 0, y = 0, th = M_PI; for (int i = 0; i < N; i++) { if (i >= NH) th -= ang[i - NH]; double c = cos(th), s = sin(th); px[i] = x + .5 * ds[i] * c; py[i] = y + .5 * ds[i] * s; x += ds[i] * c; y += ds[i] * s; tha[i] = th; nx[i] = -s; ny[i] = c; }
  }
  // dt 초, 굽힘 목표 = G*A*(왼근 - 오른근)
  void step(double dt, const double* tgt, double tb) {
    double ox[N], oy[N]; shape(); std::memcpy(ox, px, sizeof px); std::memcpy(oy, py, sizeof py);
    for (int j = 0; j < NT; j++) { double a = (tgt[j] - ang[j]) / (tb * tb) - 2 * angv[j] / tb; angv[j] += dt * a; ang[j] += dt * angv[j]; } shape();
    double c = cos(TH), s = sin(TH), M[3][3] = {{0}}, b[3] = {0}; double ux[N], uy[N], rx[N], ry[N], NX[N], NY[N], sx[N], sy[N];
    for (int i = 0; i < N; i++) { rx[i] = c * px[i] - s * py[i]; ry[i] = s * px[i] + c * py[i]; NX[i] = c * nx[i] - s * ny[i]; NY[i] = s * nx[i] + c * ny[i]; double dx = (px[i] - ox[i]) / dt, dy = (py[i] - oy[i]) / dt; sx[i] = c * dx - s * dy; sy[i] = s * dx + c * dy;
      // 질량 행렬 A = m I + ma n n^T ; v = V + om x r + s
      double A00 = m[i] + ma[i] * NX[i] * NX[i], A01 = ma[i] * NX[i] * NY[i], A11 = m[i] + ma[i] * NY[i] * NY[i]; double J[2][3] = {{1, 0, -ry[i]}, {0, 1, rx[i]}}; double AJ[2][3]; for (int q = 0; q < 3; q++) { AJ[0][q] = A00 * J[0][q] + A01 * J[1][q]; AJ[1][q] = A01 * J[0][q] + A11 * J[1][q]; }
      for (int p = 0; p < 3; p++) { for (int q = 0; q < 3; q++) M[p][q] += J[0][p] * AJ[0][q] + J[1][p] * AJ[1][q]; b[p] += J[0][p] * (A00 * sx[i] + A01 * sy[i]) + J[1][p] * (A01 * sx[i] + A11 * sy[i]); } }
    // 운동량 P(머리 끝 기준) = M q + b  → q
    double r[3] = {P[0] - b[0], P[1] - b[1], P[2] - b[2]}, q[3]; solve(M, r, q); vx = q[0]; vy = q[1]; om = q[2];
    double F[3] = {0}, D[3][3] = {{0}}, pw = 0;                       // 저항은 준음해법
    for (int i = 0; i < N; i++) { ux[i] = vx - om * ry[i] + sx[i]; uy[i] = vy + om * rx[i] + sy[i]; double un = ux[i] * NX[i] + uy[i] * NY[i], tx = NY[i], ty = -NX[i], ut = ux[i] * tx + uy[i] * ty; double kn_ = cn[i] + cq[i] * fabs(un), kt_ = ct[i];
      double fx = -kn_ * un * NX[i] - kt_ * ut * tx, fy = -kn_ * un * NY[i] - kt_ * ut * ty; F[0] += fx; F[1] += fy; F[2] += rx[i] * fy - ry[i] * fx; pw -= fx * ux[i] + fy * uy[i];
      double pax = ma[i] * un * NX[i], pay = ma[i] * un * NY[i]; F[2] += ux[i] * pay - uy[i] * pax; }
    // 머리 끝(움직이는 기준점) 모멘트 보정: dL/dt = tau - V x P
    F[2] -= vx * P[1] - vy * P[0]; for (int p = 0; p < 3; p++) P[p] += dt * F[p]; E += pw * dt; X += vx * dt; Y += vy * dt; TH += om * dt;
    double mx = 0, my = 0, mt = 0; for (int i = 0; i < N; i++) { mx += m[i] * ux[i]; my += m[i] * uy[i]; mt += m[i]; } vx_cm = mx / mt; vy_cm = my / mt;
  }
  static void solve(double A[3][3], double* b, double* x) { double M[3][4]; for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) M[i][j] = A[i][j]; M[i][3] = b[i]; } for (int i = 0; i < 3; i++) { int p = i; for (int k = i + 1; k < 3; k++) if (fabs(M[k][i]) > fabs(M[p][i])) p = k; for (int j = 0; j < 4; j++) std::swap(M[i][j], M[p][j]); for (int k = 0; k < 3; k++) if (k != i) { double f = M[k][i] / M[i][i]; for (int j = i; j < 4; j++) M[k][j] -= f * M[i][j]; } } for (int i = 0; i < 3; i++) x[i] = M[i][3] / M[i][i]; }
};
struct Muscle { double a[15][2] = {{0}}; void step(const char* sp, const int* type, const int* side, const int* k, int n, double* tgt, double G) { const double d = exp(-.1 / 10.); static const double A[9] = {.168, .152, .148, .155, .171, .198, .213, .24, .278}; for (int j = 0; j < 15; j++) { a[j][0] *= d; a[j][1] *= d; } for (int i = 0; i < n; i++) if (sp[i] && type[i] == 0) a[k[i]][side[i]] += 1; for (int j = 0; j < 15; j++) { double z = j / 14. * 8; int q = std::min(7, (int)z); double Aj = (A[q] + (z - q) * (A[q + 1] - A[q])) * 9 / 15.; tgt[j] = Aj * 1.3 * tanh(G * (a[j][0] - a[j][1])); } } };
