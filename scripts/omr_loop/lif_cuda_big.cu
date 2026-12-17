// 전체 Fish1 (7만 세포) BPTT 용 희소 LIF 커널. 식은 lif_cuda_omr.cu 와 같음:
//   u = (1−am)v + am(I + Σ_e w_e s_pre),  z = u > 1,  v = u − z,  x = (1−ar)x + ar·8z,  s = (1−ai)s + ai·x,  ca = (1−ac)ca + z
// 바뀐 점 (속도·메모리):
//   - 보내는 쪽 s 를 공유 메모리가 아니라 전역 이중 버퍼 [2][NP][BB] (L2) 에서 읽음 → 세포 수 제한 없음.
//   - 블록 하나 = 세포 묶음 하나 × 배치 전체 (BB ≤ 4). 연결 목록 (col, val) 을 배치마다 다시 읽지 않음. 상태는 레지스터.
//   - 배치가 안쪽 차원 ([NP][BB]) → 한 세포의 배치 값이 한 캐시 줄 (float4).
//   - 한 행 (받는 세포의 입력 연결들) = 8 lane (평균 연결 ≈ 10).
//   - 입력 I5 는 5 ms 칸 [T/SUB][BB][NP]; 1 ms 잡음은 커널 안에서 해시로 만듦 (PyTorch 에 같은 함수 → 시험 가능).
//   - 역전파용 저장: U, S 를 fp16 [T][NP][BB] 로만. dw 는 역전파 커널 안에서 연결마다 누적 (L2 에 다 들어감). dI 는 5 ms 칸 합으로.
//   - 출력 CA (frame 끝 ca), CNT (SPF 칸 스파이크 수, 선택) — 둘 다 기울기 받음.
// AM/AI 는 세포별 값, 기울기 있음 (DTAU [2][NP]): dL/dam = Σ gu·(u−v_prev)/am,  dL/dai = Σ gs·(s−s_prev)/ai  (U16, S16 에서 되살림). AR 은 기울기 없음.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define NT 1024

__device__ __forceinline__ float sg(float u) { float d = 1.f + 10.f * fabsf(u - 1.f); return 1.f / (d * d); }
__device__ __forceinline__ unsigned hsh(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ float gnoise(unsigned seedh, int t, int b, int NP, int n) {
    unsigned k = ((unsigned)t * 0x9E3779B1U) ^ hsh((unsigned)(b * NP + n) ^ seedh);
    unsigned h1 = hsh(k), h2 = hsh(k ^ 0x68E31DA4U);
    float u1 = ((float)h1 + 0.5f) * 2.3283064365386963e-10f;
    float u2 = (float)h2 * 2.3283064365386963e-10f;
    return sqrtf(-2.f * logf(u1)) * cosf(6.283185307179586f * u2);
}

template <int BB> __device__ __forceinline__ void ldv(const float* p, float* o) {
#pragma unroll
    for (int b = 0; b < BB; ++b) o[b] = __ldcg(p + b);
}
template <> __device__ __forceinline__ void ldv<4>(const float* p, float* o) {
    float4 q = __ldcg(reinterpret_cast<const float4*>(p)); o[0] = q.x; o[1] = q.y; o[2] = q.z; o[3] = q.w;
}
template <> __device__ __forceinline__ void ldv<2>(const float* p, float* o) {
    float2 q = __ldcg(reinterpret_cast<const float2*>(p)); o[0] = q.x; o[1] = q.y;
}

// 받는 쪽 행 합: out[r][b] = Σ_k val[k] · src[col[k]][b]  (행 r = 이 블록 세포 r, 8 lane 이 한 행)
template <int BB> __device__ __forceinline__ void rowsum(const int* __restrict__ rp, const int* __restrict__ col, const float* __restrict__ val,
                                                         const float* src, float* out, int lo, int nown) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, gl = lane & 7;
    for (int rb = warp * 4; rb < nown; rb += nw * 4) {          // 워프 전체가 같이 돎 (shfl 안전)
        int r = rb + (lane >> 3);
        float acc[BB];
#pragma unroll
        for (int b = 0; b < BB; ++b) acc[b] = 0.f;
        if (r < nown) {
            int a = __ldg(rp + lo + r), e = __ldg(rp + lo + r + 1);
            for (int k = a + gl; k < e; k += 8) {
                float w = __ldg(val + k), q[BB];
                ldv<BB>(src + (size_t)__ldg(col + k) * BB, q);
#pragma unroll
                for (int b = 0; b < BB; ++b) acc[b] += w * q[b];
            }
        }
#pragma unroll
        for (int b = 0; b < BB; ++b) {
            acc[b] += __shfl_xor_sync(0xffffffff, acc[b], 4);
            acc[b] += __shfl_xor_sync(0xffffffff, acc[b], 2);
            acc[b] += __shfl_xor_sync(0xffffffff, acc[b], 1);
        }
        if (r < nown && gl == 0) {
#pragma unroll
            for (int b = 0; b < BB; ++b) out[r * BB + b] = acc[b];
        }
    }
}

template <int BB>
__global__ void __launch_bounds__(NT, 1) fwd_k(const float* __restrict__ I5, const int* __restrict__ rp, const int* __restrict__ col, const float* __restrict__ val,
                      float* Sbuf, __half* U16, __half* S16, float* CA, float* CNT, float* NSP,
                      int T, int NP, int SPF, int SUB, int NPB, const float* __restrict__ AM, const float* __restrict__ AI, const float* __restrict__ AR,
                      float ac, float sigma, unsigned seedh, int want_cnt) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float sh[];                                     // R [NPB][BB]
    int lo = blockIdx.x * NPB, nown = max(0, min(NP, lo + NPB) - lo), j = threadIdx.x, n = lo + j;
    bool own = j < nown;
    float v[BB], s[BB], x[BB], ca[BB], cnt[BB], tot[BB], am = 0.f, ai = 0.f, ar = 0.f;
#pragma unroll
    for (int b = 0; b < BB; ++b) { v[b] = 0.f; s[b] = 0.f; x[b] = 0.f; ca[b] = 0.f; cnt[b] = 0.f; tot[b] = 0.f; }
    if (own) {
        am = AM[n]; ai = AI[n]; ar = AR[n];
#pragma unroll
        for (int b = 0; b < BB; ++b) { Sbuf[(size_t)n * BB + b] = 0.f; S16[(size_t)n * BB + b] = __float2half(0.f); }
    }
    grid.sync();
    for (int t = 0; t < T; ++t) {
        const float* sb = Sbuf + (size_t)(t & 1) * NP * BB;
        float* sn = Sbuf + (size_t)((t + 1) & 1) * NP * BB;
        rowsum<BB>(rp, col, val, sb, sh, lo, nown);
        __syncthreads();
        if (own) {
            int f = t / SUB; bool frame = (t + 1) % SPF == 0;
#pragma unroll
            for (int b = 0; b < BB; ++b) {
                float I = __ldg(I5 + ((size_t)f * BB + b) * NP + n);
                if (sigma > 0.f) I = __fadd_rn(I, __fmul_rn(sigma, gnoise(seedh, t, b, NP, n)));   // FMA 로 합치지 않음 (PyTorch 와 같은 반올림)
                float u = (1.f - am) * v[b] + am * (I + sh[j * BB + b]);
                float z = u > 1.f ? 1.f : 0.f;
                x[b] = (1.f - ar) * x[b] + ar * 8.f * z;
                v[b] = u - z; s[b] = (1.f - ai) * s[b] + ai * x[b]; ca[b] = (1.f - ac) * ca[b] + z; cnt[b] += z; tot[b] += z;
                __half hu = __float2half(u); if (z > 0.f && __half2float(hu) <= 1.f) hu = __float2half(1.0009765625f);   // 반올림으로 발화가 사라지지 않게 (역전파에서 v = u − z 를 되살림)
                U16[((size_t)t * NP + n) * BB + b] = hu;
                S16[((size_t)(t + 1) * NP + n) * BB + b] = __float2half(s[b]);
                __stcg(sn + (size_t)n * BB + b, s[b]);
                if (frame) {
                    size_t o = ((size_t)(t / SPF) * BB + b) * NP + n;
                    CA[o] = ca[b];
                    if (want_cnt) CNT[o] = cnt[b];
                    cnt[b] = 0.f;
                }
            }
        }
        grid.sync();
    }
    if (own) {
#pragma unroll
        for (int b = 0; b < BB; ++b) NSP[(size_t)b * NP + n] = tot[b];
    }
}

template <int BB>
__global__ void __launch_bounds__(NT, 1) bwd_k(const float* __restrict__ GCA, const float* __restrict__ GCNT, const __half* __restrict__ U16, const __half* __restrict__ S16,
                      const int* __restrict__ rpf, const int* __restrict__ colf, float* dwf,
                      const int* __restrict__ rpb, const int* __restrict__ colb, const float* __restrict__ valb,
                      float* Hbuf, float* DI5, float* DTAU, int T, int T0, int NP, int SPF, int SUB, int NPB,
                      const float* __restrict__ AM, const float* __restrict__ AI, const float* __restrict__ AR, float ac, float gam, float clip, int has_cnt) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float sh[];
    float* hown = sh; float* gsh = sh + NPB * BB;
    int lo = blockIdx.x * NPB, nown = max(0, min(NP, lo + NPB) - lo), j = threadIdx.x, n = lo + j;
    bool own = j < nown;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, gl = lane & 7;
    float gv[BB], gs[BB], gx[BB], gca[BB], di[BB], am = 0.f, ai = 0.f, ar = 0.f, dam = 0.f, dai = 0.f;
#pragma unroll
    for (int b = 0; b < BB; ++b) { gv[b] = 0.f; gs[b] = 0.f; gx[b] = 0.f; gca[b] = 0.f; di[b] = 0.f; }
    if (own) { am = AM[n]; ai = AI[n]; ar = AR[n]; }
    for (int t = T - 1; t >= T0; --t) {
        float* Hp = Hbuf + (size_t)(t & 1) * NP * BB;
        if (own) {
            bool frame = (t + 1) % SPF == 0; int fr = t / SPF;
#pragma unroll
            for (int b = 0; b < BB; ++b) {
                size_t o = ((size_t)fr * BB + b) * NP + n;
                if (frame) gca[b] += __ldg(GCA + o);
                float gc = has_cnt ? __ldg(GCNT + o) : 0.f;
                float u = __half2float(U16[((size_t)t * NP + n) * BB + b]);
                size_t q0 = ((size_t)t * NP + n) * BB + b, q1 = q0 + (size_t)NP * BB;
                dai += gs[b] * (__half2float(S16[q1]) - __half2float(S16[q0]));
                float gxt = gx[b] + ai * gs[b];
                gx[b] = (1.f - ar) * gxt;
                float gz = gca[b] + gc + ar * 8.f * gxt;
                gca[b] *= (1.f - ac);
                float gu = gv[b] + gz * gam * sg(u);
                if (clip > 0.f) gu = fminf(fmaxf(gu, -clip), clip);
                float up = t > 0 ? __half2float(U16[q0 - (size_t)NP * BB]) : 0.f;
                dam += gu * (u - (up > 1.f ? up - 1.f : up));
                float h = am * gu;
                gv[b] = (1.f - am) * gu;
                di[b] += h;
                __stcg(Hp + (size_t)n * BB + b, h);
                hown[j * BB + b] = h;
            }
            if (t % SUB == 0) {
#pragma unroll
                for (int b = 0; b < BB; ++b) { DI5[((size_t)(t / SUB) * BB + b) * NP + n] = di[b]; di[b] = 0.f; }
            }
        }
        __syncthreads();
        // dw_e += Σ_b h_post(t) · s_pre(t−1)   (S16[t] = s_{t−1}); 연결 e 는 이 블록 (받는 세포) 소유 → 원자 연산 없음
        for (int rb = warp * 4; rb < nown; rb += nw * 4) {
            int r = rb + (lane >> 3);
            if (r < nown) {
                float hr[BB];
#pragma unroll
                for (int b = 0; b < BB; ++b) hr[b] = hown[r * BB + b];
                int a = __ldg(rpf + lo + r), e = __ldg(rpf + lo + r + 1);
                const __half* Sp = S16 + (size_t)t * NP * BB;
                for (int k = a + gl; k < e; k += 8) {
                    const __half* q = Sp + (size_t)__ldg(colf + k) * BB;
                    float acc = 0.f;
#pragma unroll
                    for (int b = 0; b < BB; ++b) acc += hr[b] * __half2float(q[b]);
                    dwf[k] += acc;
                }
            }
        }
        grid.sync();
        rowsum<BB>(rpb, colb, valb, Hp, gsh, lo, nown);               // 보내는 세포 기준: Σ_post w · h_post
        __syncthreads();
        if (own) {
#pragma unroll
            for (int b = 0; b < BB; ++b) gs[b] = (1.f - ai) * gs[b] + gsh[j * BB + b];
        }
    }
    if (own) { DTAU[n] = dam / am; DTAU[NP + n] = dai / ai; }
    if (own && T0 % SUB != 0) {
#pragma unroll
        for (int b = 0; b < BB; ++b) DI5[((size_t)(T0 / SUB) * BB + b) * NP + n] = di[b];
    }
}

static int coop_cap(const void* fn, size_t shmem) {
    int dev; cudaGetDevice(&dev);
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (shmem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    int per = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, NT, shmem);
    return nsm * per;
}

static void launch(const void* fn, int G, size_t shmem, void** args) {
    if (shmem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    auto err = cudaLaunchCooperativeKernel(fn, dim3(G), dim3(NT), args, shmem, c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == cudaSuccess, "cooperative launch: ", cudaGetErrorString(err));
}

static void pickG(const void* fn, int NP, int per_floats, int& G, int& NPB, size_t& shmem) {
    // 블록 수 G = 동시 상주 한도 (SM 수 × SM당 블록). 블록당 세포 NPB ≤ NT.
    int G0 = (NP + NT - 1) / NT;
    size_t sh0 = (size_t)per_floats * ((NP + G0 - 1) / G0) * 4;
    int cap = coop_cap(fn, sh0);
    TORCH_CHECK(cap >= G0, "NP=", NP, ": need ", G0, " co-resident blocks, cap ", cap);
    G = cap; NPB = (NP + G - 1) / G; G = (NP + NPB - 1) / NPB; shmem = (size_t)per_floats * NPB * 4;
}

template <int BB>
std::vector<torch::Tensor> fwd_t(torch::Tensor I5, torch::Tensor rp, torch::Tensor col, torch::Tensor val, int64_t T, int64_t SPF, int64_t SUB,
                                 torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, double sigma, int64_t seed, bool want_cnt) {
    int NP = I5.size(2);
    auto f = I5.options(); auto h = f.dtype(torch::kHalf);
    auto Sbuf = torch::empty({2, NP, BB}, f), U16 = torch::empty({T, NP, BB}, h), S16 = torch::empty({T + 1, NP, BB}, h);
    auto CA = torch::empty({T / SPF, BB, NP}, f), CNT = want_cnt ? torch::empty({T / SPF, BB, NP}, f) : torch::empty({1}, f), NSP = torch::empty({BB, NP}, f);
    const void* fn = (const void*)fwd_k<BB>;
    int G, NPB; size_t shmem; pickG(fn, NP, BB, G, NPB, shmem);
    const float* Ip = I5.data_ptr<float>(); const int* rpp = rp.data_ptr<int>(); const int* cp = col.data_ptr<int>(); const float* vp = val.data_ptr<float>();
    float* Sb = Sbuf.data_ptr<float>(); __half* Up = (__half*)U16.data_ptr<at::Half>(); __half* Sp = (__half*)S16.data_ptr<at::Half>();
    float *CAp = CA.data_ptr<float>(), *CNp = CNT.data_ptr<float>(), *Np = NSP.data_ptr<float>();
    int iT = T, iNP = NP, iSPF = SPF, iSUB = SUB, iNPB = NPB, iw = want_cnt ? 1 : 0; float fac = ac, fs = sigma;
    unsigned sh_ = (unsigned)seed; sh_ ^= sh_ >> 16; sh_ *= 0x7feb352dU; sh_ ^= sh_ >> 15; sh_ *= 0x846ca68bU; sh_ ^= sh_ >> 16;
    const float *amp = AM.data_ptr<float>(), *aip = AI.data_ptr<float>(), *arp = AR.data_ptr<float>();
    void* args[] = {&Ip, &rpp, &cp, &vp, &Sb, &Up, &Sp, &CAp, &CNp, &Np, &iT, &iNP, &iSPF, &iSUB, &iNPB, &amp, &aip, &arp, &fac, &fs, &sh_, &iw};
    launch(fn, G, shmem, args);
    return {CA, CNT, NSP, U16, S16};
}

template <int BB>
std::vector<torch::Tensor> bwd_t(torch::Tensor GCA, torch::Tensor GCNT, torch::Tensor U16, torch::Tensor S16, torch::Tensor rpf, torch::Tensor colf, int64_t E,
                                 torch::Tensor rpb, torch::Tensor colb, torch::Tensor valb, int64_t T0, int64_t SPF, int64_t SUB,
                                 torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, double gam, double clip, bool has_cnt) {
    int T = U16.size(0), NP = U16.size(1);
    auto f = GCA.options();
    auto dwf = torch::zeros({E}, f), Hbuf = torch::zeros({2, NP, BB}, f), DI5 = torch::zeros({(T + SUB - 1) / SUB, BB, NP}, f), DTAU = torch::zeros({2, NP}, f);
    const void* fn = (const void*)bwd_k<BB>;
    int G, NPB; size_t shmem; pickG(fn, NP, 2 * BB, G, NPB, shmem);
    const float *Gp = GCA.data_ptr<float>(), *GNp = has_cnt ? GCNT.data_ptr<float>() : GCA.data_ptr<float>();
    const __half *Up = (const __half*)U16.data_ptr<at::Half>(), *Sp = (const __half*)S16.data_ptr<at::Half>();
    const int *rfp = rpf.data_ptr<int>(), *cfp = colf.data_ptr<int>(), *rbp = rpb.data_ptr<int>(), *cbp = colb.data_ptr<int>();
    const float* vbp = valb.data_ptr<float>();
    float *dwp = dwf.data_ptr<float>(), *Hp = Hbuf.data_ptr<float>(), *DIp = DI5.data_ptr<float>(), *DTp = DTAU.data_ptr<float>();
    int iT = T, iT0 = T0, iNP = NP, iSPF = SPF, iSUB = SUB, iNPB = NPB, ihc = has_cnt ? 1 : 0; float fac = ac, fg = gam, fc = clip;
    const float *amp = AM.data_ptr<float>(), *aip = AI.data_ptr<float>(), *arp = AR.data_ptr<float>();
    void* args[] = {&Gp, &GNp, &Up, &Sp, &rfp, &cfp, &dwp, &rbp, &cbp, &vbp, &Hp, &DIp, &DTp, &iT, &iT0, &iNP, &iSPF, &iSUB, &iNPB, &amp, &aip, &arp, &fac, &fg, &fc, &ihc};
    launch(fn, G, shmem, args);
    return {DI5, dwf, DTAU};
}

std::vector<torch::Tensor> fwd(torch::Tensor I5, torch::Tensor rp, torch::Tensor col, torch::Tensor val, int64_t T, int64_t SPF, int64_t SUB,
                               torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, double sigma, int64_t seed, bool want_cnt) {
    int B = I5.size(1);
    switch (B) {
        case 1: return fwd_t<1>(I5, rp, col, val, T, SPF, SUB, AM, AI, AR, ac, sigma, seed, want_cnt);
        case 2: return fwd_t<2>(I5, rp, col, val, T, SPF, SUB, AM, AI, AR, ac, sigma, seed, want_cnt);
        case 4: return fwd_t<4>(I5, rp, col, val, T, SPF, SUB, AM, AI, AR, ac, sigma, seed, want_cnt);
        default: TORCH_CHECK(false, "B must be 1, 2 or 4 (got ", B, ")");
    }
}

std::vector<torch::Tensor> bwd(torch::Tensor GCA, torch::Tensor GCNT, torch::Tensor U16, torch::Tensor S16, torch::Tensor rpf, torch::Tensor colf, int64_t E,
                               torch::Tensor rpb, torch::Tensor colb, torch::Tensor valb, int64_t T0, int64_t SPF, int64_t SUB,
                               torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, double gam, double clip, bool has_cnt) {
    int B = U16.size(2);
    switch (B) {
        case 1: return bwd_t<1>(GCA, GCNT, U16, S16, rpf, colf, E, rpb, colb, valb, T0, SPF, SUB, AM, AI, AR, ac, gam, clip, has_cnt);
        case 2: return bwd_t<2>(GCA, GCNT, U16, S16, rpf, colf, E, rpb, colb, valb, T0, SPF, SUB, AM, AI, AR, ac, gam, clip, has_cnt);
        case 4: return bwd_t<4>(GCA, GCNT, U16, S16, rpf, colf, E, rpb, colb, valb, T0, SPF, SUB, AM, AI, AR, ac, gam, clip, has_cnt);
        default: TORCH_CHECK(false, "B must be 1, 2 or 4");
    }
}

__global__ void noise_k(float* out, unsigned seedh, int t, int B, int NP) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= B * NP) return;
    out[i] = gnoise(seedh, t, i / NP, NP, i % NP);
}
torch::Tensor noise(int64_t seed, int64_t t, int64_t B, int64_t NP) {       // 시험용: 커널과 같은 잡음 [B, NP]
    auto out = torch::empty({B, NP}, torch::dtype(torch::kFloat).device(torch::kCUDA));
    unsigned sh_ = (unsigned)seed; sh_ ^= sh_ >> 16; sh_ *= 0x7feb352dU; sh_ ^= sh_ >> 15; sh_ *= 0x846ca68bU; sh_ ^= sh_ >> 16;
    int n = B * NP; noise_k<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(out.data_ptr<float>(), sh_, (int)t, (int)B, (int)NP);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fwd", &fwd); m.def("bwd", &bwd); m.def("noise", &noise); }
