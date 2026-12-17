// [omr_loop 판] lif_cuda_rise.cu 와 순전파 같음. 역전파만: 대리 기울기 ×GAM, dL/du_t 를 ±CLIP 로 자름 (CLIP ≤ 0 이면 안 자름). GAM=1, CLIP=0 이면 원본과 같음.
// 희소 LIF 망 CUDA 커널 + 시냅스 상승 (이중 지수). x = (1−ar)x + ar·8z (상승), s = (1−ai)s + ai·x (감쇠). ar = 1 이면 lif_cuda_ell 과 같음.
// AR[n] = DT/τr (보내는 뉴런 n 의 시냅스 상승).
// 창(window) b 하나를 블록 G 개가 나눠 맡음 (뉴런 NP/G 개씩). 매 스텝 끝에 grid.sync (협력 실행).
// 뉴런마다 다른 상수: AM[n] = DT/τm (받는 뉴런 막), AI[n] = DT/τs (그 뉴런이 내보내는 시냅스 trace). 역전파는 둘의 기울기도 (창별) 냄.
// 연결: CSR (받는 쪽 기준 = 순전파, 보내는 쪽 기준 = 역전파), warp 하나가 뉴런 한 줄을 lane 나눠 더함.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ float sg(float u) { float d = 1.f + 10.f * fabsf(u - 1.f); return 1.f / (d * d); }

__device__ __forceinline__ void rows(const int* __restrict__ rp, const int* __restrict__ col, const float* __restrict__ val,
                                     const float* x_sh, float* out_sh, int lo, int NPB) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int r = wid; r < NPB; r += nw) {
        int a = rp[lo + r], e = rp[lo + r + 1];
        float acc = 0.f;
        for (int k = a + lane; k < e; k += 32) acc += __ldg(val + k) * x_sh[__ldg(col + k)];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) out_sh[r] = acc;
    }
}

__global__ void fwd_k(const float* __restrict__ I, const int* __restrict__ rp, const int* __restrict__ col, const float* __restrict__ val,
                      float* CA, float* U, float* S, float* X, float* NSP, int T, int B, int NP, int SPF, int G, const float* __restrict__ AM, const float* __restrict__ AI, const float* __restrict__ AR, float ac) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float sh[];
    int NPB = NP / G;
    float* s_sh = sh; float* R = sh + NP; float* v = R + NPB; float* s = v + NPB; float* ca = s + NPB; float* cnt = ca + NPB; float* x = cnt + NPB;
    int b = blockIdx.x / G, lo = (blockIdx.x % G) * NPB;
    for (int i = threadIdx.x; i < NPB; i += blockDim.x) { v[i] = 0.f; s[i] = 0.f; ca[i] = 0.f; cnt[i] = 0.f; x[i] = 0.f; S[(size_t)b * NP + lo + i] = 0.f; X[(size_t)b * NP + lo + i] = 0.f; }
    grid.sync();
    for (int t = 0; t < T; ++t) {
        const float* srow = S + ((size_t)t * B + b) * NP;
        for (int i = threadIdx.x; i < NP; i += blockDim.x) s_sh[i] = srow[i];
        __syncthreads();
        rows(rp, col, val, s_sh, R, lo, NPB);
        __syncthreads();
        bool frame = (t + 1) % SPF == 0;
        for (int i = threadIdx.x; i < NPB; i += blockDim.x) {
            size_t o = ((size_t)t * B + b) * NP + lo + i;
            float am = __ldg(AM + lo + i), ai = __ldg(AI + lo + i), ar = __ldg(AR + lo + i);
            float u = (1.f - am) * v[i] + am * (I[o] + R[i]);
            float z = u > 1.f ? 1.f : 0.f;
            x[i] = (1.f - ar) * x[i] + ar * 8.f * z;
            v[i] = u - z; s[i] = (1.f - ai) * s[i] + ai * x[i]; ca[i] = (1.f - ac) * ca[i] + z; cnt[i] += z;
            U[o] = u; S[o + (size_t)B * NP] = s[i]; X[o + (size_t)B * NP] = x[i];
            if (frame) CA[((size_t)((t + 1) / SPF - 1) * B + b) * NP + lo + i] = ca[i];
        }
        grid.sync();
    }
    for (int i = threadIdx.x; i < NPB; i += blockDim.x) NSP[(size_t)b * NP + lo + i] = cnt[i];
}

__global__ void bwd_k(const float* __restrict__ GCA, const float* __restrict__ U, const int* __restrict__ rp, const int* __restrict__ col,
                      const float* __restrict__ val, const float* __restrict__ S, const float* __restrict__ X, float* DI, float* H, float* DAM, float* DAI, float* DAR,
                      int T, int T0, int B, int NP, int SPF, int G, const float* __restrict__ AM, const float* __restrict__ AI, const float* __restrict__ AR, float ac, float gam, float clip) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float sh[];
    int NPB = NP / G;
    float* h_sh = sh; float* Gs = sh + NP; float* gv = Gs + NPB; float* gs = gv + NPB; float* gca = gs + NPB; float* dam = gca + NPB; float* dai = dam + NPB; float* gx = dai + NPB; float* dar = gx + NPB;
    int b = blockIdx.x / G, lo = (blockIdx.x % G) * NPB;
    for (int i = threadIdx.x; i < NPB; i += blockDim.x) { gv[i] = 0.f; gs[i] = 0.f; gca[i] = 0.f; dam[i] = 0.f; dai[i] = 0.f; gx[i] = 0.f; dar[i] = 0.f; }
    for (int t = T - 1; t >= T0; --t) {
        float* Hp = H + ((size_t)(t & 1) * B + b) * NP;      // 짝/홀 두 칸 (앞선 블록이 다음 스텝을 써도 안전)
        bool frame = (t + 1) % SPF == 0;
        for (int i = threadIdx.x; i < NPB; i += blockDim.x) {
            size_t o = ((size_t)t * B + b) * NP + lo + i;
            float am = __ldg(AM + lo + i), ai = __ldg(AI + lo + i), ar = __ldg(AR + lo + i);
            if (frame) gca[i] += GCA[((size_t)((t + 1) / SPF - 1) * B + b) * NP + lo + i];
            float u = U[o], z = u > 1.f ? 1.f : 0.f;
            float up = t > 0 ? U[o - (size_t)B * NP] : 0.f, vp = t > 0 ? up - (up > 1.f ? 1.f : 0.f) : 0.f;   // v_{t-1}
            float sp = S[o];                                                                             // s_{t-1} (S[t])
            float xt = X[o + (size_t)B * NP], xp = X[o];                                                 // x_t, x_{t-1}
            dai[i] += gs[i] * (xt - sp);                                                                 // ∂s_t/∂ai
            float gxt = gx[i] + ai * gs[i];                                                              // dL/dx_t
            dar[i] += gxt * (8.f * z - xp);                                                              // ∂x_t/∂ar
            gx[i] = (1.f - ar) * gxt;
            float gz = gca[i] + ar * 8.f * gxt;
            gca[i] *= (1.f - ac);
            float gu = gv[i] + gz * gam * sg(u);
            if (clip > 0.f) gu = fminf(fmaxf(gu, -clip), clip);
            dam[i] += gu * (u - vp) / am;                                                                // ∂u_t/∂am = (I+R) − v_{t-1}
            float h = am * gu;
            DI[o] = h; Hp[lo + i] = h;
            gv[i] = (1.f - am) * gu;
        }
        grid.sync();
        for (int i = threadIdx.x; i < NP; i += blockDim.x) h_sh[i] = Hp[i];
        __syncthreads();
        rows(rp, col, val, h_sh, Gs, lo, NPB);
        __syncthreads();
        for (int i = threadIdx.x; i < NPB; i += blockDim.x) gs[i] = (1.f - __ldg(AI + lo + i)) * gs[i] + Gs[i];
    }
    for (int i = threadIdx.x; i < NPB; i += blockDim.x) { DAM[(size_t)b * NP + lo + i] = dam[i]; DAI[(size_t)b * NP + lo + i] = dai[i]; DAR[(size_t)b * NP + lo + i] = dar[i]; }
}

static int pick_G(int B, int NP, int threads, size_t shmem, const void* fn) {
    int dev; cudaGetDevice(&dev);
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (shmem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);   // 48 KB 넘으면 먼저 허용해야 점유율 계산이 0 이 안 됨
    int per; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, threads, shmem);
    int cap = nsm * per, G = 1;
    for (int g = 1; g <= 64; ++g) if (B * g <= cap && NP % g == 0 && NP / g >= 32) G = g;
    return G;
}

static void launch(const void* fn, int B, int G, int threads, size_t shmem, void** args) {
    if (shmem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    auto err = cudaLaunchCooperativeKernel(fn, dim3(B * G), dim3(threads), args, shmem, c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == cudaSuccess, "cooperative launch: ", cudaGetErrorString(err));
}

std::vector<torch::Tensor> fwd(torch::Tensor I, torch::Tensor rp, torch::Tensor col, torch::Tensor val, int64_t SPF, torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, int64_t G) {
    int T = I.size(0), B = I.size(1), NP = I.size(2);
    auto f = I.options();
    auto CA = torch::empty({T / SPF, B, NP}, f), U = torch::empty({T, B, NP}, f), S = torch::empty({T + 1, B, NP}, f), X = torch::empty({T + 1, B, NP}, f), NSP = torch::empty({B, NP}, f);
    int threads = 1024;
    const void* fn = (const void*)fwd_k;
    if (G <= 0) G = pick_G(B, NP, threads, (NP + 6 * (NP / 4)) * 4, fn);
    int NPB = NP / G; size_t shmem = (size_t)(NP + 6 * NPB) * 4;
    const float* Ip = I.data_ptr<float>(); const int* rpp = rp.data_ptr<int>(); const int* cp = col.data_ptr<int>(); const float* vp = val.data_ptr<float>();
    float *CAp = CA.data_ptr<float>(), *Up = U.data_ptr<float>(), *Sp = S.data_ptr<float>(), *Xp = X.data_ptr<float>(), *Np = NSP.data_ptr<float>();
    int iT = T, iB = B, iNP = NP, iSPF = SPF, iG = G; float fac = ac;
    const float *amp = AM.data_ptr<float>(), *aip = AI.data_ptr<float>(), *arp = AR.data_ptr<float>();
    void* args[] = {&Ip, &rpp, &cp, &vp, &CAp, &Up, &Sp, &Xp, &Np, &iT, &iB, &iNP, &iSPF, &iG, &amp, &aip, &arp, &fac};
    launch(fn, B, G, threads, shmem, args);
    return {CA, NSP, U, S, X};
}

std::vector<torch::Tensor> bwd(torch::Tensor GCA, torch::Tensor U, torch::Tensor S, torch::Tensor X, torch::Tensor rp, torch::Tensor col, torch::Tensor val, int64_t T0, int64_t SPF, torch::Tensor AM, torch::Tensor AI, torch::Tensor AR, double ac, int64_t G, double gam, double clip) {
    int T = U.size(0), B = U.size(1), NP = U.size(2);
    auto DI = torch::zeros_like(U); auto H = torch::zeros({2, B, NP}, U.options());
    auto DAM = torch::zeros({B, NP}, U.options()), DAI = torch::zeros({B, NP}, U.options()), DAR = torch::zeros({B, NP}, U.options());
    int threads = 1024;
    const void* fn = (const void*)bwd_k;
    if (G <= 0) G = pick_G(B, NP, threads, (NP + 8 * (NP / 4)) * 4, fn);
    int NPB = NP / G; size_t shmem = (size_t)(NP + 8 * NPB) * 4;
    const float *Gp = GCA.data_ptr<float>(), *Up = U.data_ptr<float>(), *Sp = S.data_ptr<float>(), *Xp = X.data_ptr<float>(), *vp = val.data_ptr<float>();
    const int *rpp = rp.data_ptr<int>(), *cp = col.data_ptr<int>();
    float *DIp = DI.data_ptr<float>(), *Hp = H.data_ptr<float>(), *DAMp = DAM.data_ptr<float>(), *DAIp = DAI.data_ptr<float>(), *DARp = DAR.data_ptr<float>();
    int iT = T, iT0 = T0, iB = B, iNP = NP, iSPF = SPF, iG = G; float fac = ac, fg = gam, fc = clip;
    const float *amp = AM.data_ptr<float>(), *aip = AI.data_ptr<float>(), *arp = AR.data_ptr<float>();
    void* args[] = {&Gp, &Up, &rpp, &cp, &vp, &Sp, &Xp, &DIp, &Hp, &DAMp, &DAIp, &DARp, &iT, &iT0, &iB, &iNP, &iSPF, &iG, &amp, &aip, &arp, &fac, &fg, &fc};
    launch(fn, B, G, threads, shmem, args);
    return {DI, DAM, DAI, DAR};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd); m.def("bwd", &bwd);
}
