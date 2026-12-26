// This header file contains GPU-related declarations and functions
// used for CUDA processing.

// CUDA (GPU) part. Included by wavefront.cpp only when compiled with nvcc.

// ===================== 6. CUDA helpers (Part C) ============================

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); \
    exit(1); } } while (0)

// best cell packed in 64 bits: score | (MASK - i) | (MASK - j)
// larger key = higher score, then smaller i, then smaller j (N, M < 2^21)
#define MASK 0x1FFFFFull
#define K 4              // rows per thread in cuda_opt
typedef unsigned long long u64;

__device__ static inline u64 make_key(int v, int i, int j) {
    return v > 0 ? ((u64)v << 42) | ((MASK - i) << 21) | (MASK - j) : 0ull;
}

__device__ static inline int score_cell(int diag, int up, int left, char a, char b,
                                        int match, int mismatch, int gap) {
    int h = diag + (a == b ? match : mismatch);
    h = max(h, up + gap);
    h = max(h, left + gap);
    return max(h, 0);
}

// reduction: threads -> shared memory -> one global atomic per block
__device__ static inline void block_reduce(unsigned int sum, u64 key,
                                           unsigned int *gsum, u64 *gkey) {
    __shared__ unsigned int ssum;
    __shared__ u64 skey;
    if (threadIdx.x == 0) { ssum = 0; skey = 0; }
    __syncthreads();
    atomicAdd(&ssum, sum);
    atomicMax(&skey, key);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(gsum, ssum);
        atomicMax(gkey, skey);
    }
}

// ===================== 7. CUDA kernels =====================================

__global__ void gen_kernel(char *s, uint32_t sid, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k <= n) s[k] = seq_char(sid, (uint32_t)k);
}

// C1: one launch per anti-diagonal, one thread per cell
__global__ void diag_kernel(const char *A, const char *B, const int *prev2, const int *prev,
                            int *cur, int d, int lo, int hi, int match, int mismatch, int gap,
                            unsigned int *gsum, u64 *gkey) {
    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int sum = 0;
    u64 key = 0;
    if (i <= hi) {
        int h = score_cell(prev2[i-1], prev[i-1], prev[i], A[i], B[d - i], match, mismatch, gap);
        cur[i] = h;
        sum = (unsigned int)h;
        key = make_key(h, i, d - i);
    }
    block_reduce(sum, key, gsum, gkey);
}

// C2: one block per T x T tile, one thread per tile row, shared-memory diagonals
__global__ void tile_kernel(const char *A, const char *B, int *top, int *left, int *corner,
                            int N, int M, int T, int d, int first_row,
                            int match, int mismatch, int gap,
                            unsigned int *gsum, u64 *gkey) {
    extern __shared__ int sh[];          // 3 diagonals of T+1 values
    int r = first_row + blockIdx.x, c = d - r;
    int i0 = r * T, j0 = c * T;
    int h = min(T, N - i0), w = min(T, M - j0);
    int li = threadIdx.x + 1;            // my row inside the tile

    int *prev2 = sh, *prev = sh + (T + 1), *cur = sh + 2 * (T + 1);
    if (threadIdx.x == 0) {
        prev2[0] = corner[r];
        corner[r] = top[j0 + w];         // corner for the tile to the right
        prev[0] = top[j0 + 1];
        prev[1] = left[i0 + 1];
    }
    __syncthreads();

    unsigned int sum = 0;
    u64 key = 0;
    for (int s = 2; s <= h + w; s++) {   // anti-diagonals inside the tile
        int lj = s - li;
        if (threadIdx.x == 0 && s <= w) cur[0] = top[j0 + s];
        if (li == s && s <= h) cur[li] = left[i0 + li];
        if (li <= h && lj >= 1 && lj <= w) {
            int i = i0 + li, j = j0 + lj;
            int v = score_cell(prev2[li-1], prev[li-1], prev[li], A[i], B[j], match, mismatch, gap);
            cur[li] = v;
            sum += (unsigned int)v;
            key = max(key, make_key(v, i, j));
            if (li == h) top[j] = v;     // bottom border
            if (lj == w) left[i] = v;    // right border
        }
        __syncthreads();
        int *tmp = prev2; prev2 = prev; prev = cur; cur = tmp;
    }
    block_reduce(sum, key, gsum, gkey);
}

// C3: each thread owns K rows and computes K x K cells per step in registers
__global__ void opt_kernel(const char *A, const char *B, int *top, int *left, int *corner,
                           int N, int M, int T, int d, int first_row,
                           int match, int mismatch, int gap,
                           unsigned int *gsum, u64 *gkey) {
    extern __shared__ int row[];         // last computed value of each column
    int r = first_row + blockIdx.x, c = d - r;
    int i0 = r * T, j0 = c * T;
    int h = min(T, N - i0), w = min(T, M - j0);
    int t = threadIdx.x, n = blockDim.x; // n = T / K threads

    for (int x = t; x < w; x += n) row[x] = top[j0 + 1 + x];

    int base = i0 + t * K;               // row just before my strip
    int diag, lf[K];
    char a[K];
    for (int k = 0; k < K; k++) {
        bool used = t * K + k < h;
        lf[k] = used ? left[base + 1 + k] : 0;
        a[k]  = used ? A[base + 1 + k] : 0;
    }
    if (t == 0) diag = corner[r];
    else diag = (t * K <= h) ? left[base] : 0;
    __syncthreads();                     // all reads before any write
    if (t == 0) corner[r] = top[j0 + w];

    unsigned int sum = 0;
    u64 key = 0;
    int mine = min(K, h - t * K);        // rows I really own (may be <= 0)
    for (int s = 0; s <= 2 * n - 2; s++) {
        int seg = s - t;
        if (seg >= 0 && seg < n && mine > 0) {
            for (int q = 0; q < K; q++) {
                int x = seg * K + q;
                if (x >= w) break;
                int j = j0 + 1 + x;
                char b = B[j];
                int up = row[x], dg = diag;
                diag = up;
                for (int k = 0; k < mine; k++) {
                    int v = score_cell(dg, up, lf[k], a[k], b, match, mismatch, gap);
                    dg = lf[k];
                    lf[k] = v;
                    up = v;
                    sum += (unsigned int)v;
                    key = max(key, make_key(v, base + 1 + k, j));
                }
                row[x] = up;
                if (t * K + mine == h) top[j] = up;
            }
        }
        __syncthreads();
    }
    for (int k = 0; k < mine; k++) left[base + 1 + k] = lf[k];
    block_reduce(sum, key, gsum, gkey);
}

// ===================== 8. CUDA host code ===================================

template <class V> static V *device_zeros(size_t n) {
    V *p;
    CHECK(cudaMalloc(&p, n * sizeof(V)));
    CHECK(cudaMemset(p, 0, n * sizeof(V)));
    return p;
}

static char *device_seq(uint32_t sid, int n) {
    char *s = device_zeros<char>((size_t)n + 1);
    int blocks = (n + 255) / 256;
    gen_kernel<<<blocks, 256>>>(s, sid, n);
    CHECK(cudaGetLastError());
    return s;
}

// version: 1 = naive, 2 = tiled, 3 = optimized
static void run_cuda(const Params &p, int version, int T) {
    char *A = device_seq(2 * p.seed, p.N);
    char *B = device_seq(2 * p.seed + 1, p.M);
    unsigned int *gsum = device_zeros<unsigned int>(1);
    u64 *gkey = device_zeros<u64>(1);

    int rows = (p.N - 1) / T + 1, cols = (p.M - 1) / T + 1;
    int *prev2 = device_zeros<int>(p.N + 1), *prev = device_zeros<int>(p.N + 1),
        *cur = device_zeros<int>(p.N + 1);                       // naive
    int *top = device_zeros<int>(p.M + 1), *left = device_zeros<int>(p.N + 1),
        *corner = device_zeros<int>(rows);                       // tiled: borders only
    size_t shmem = (version == 2 ? 3 * (size_t)(T + 1) : (size_t)T) * sizeof(int);

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t0));
    if (version == 1) {
        for (int d = 2; d <= p.N + p.M; d++) {
            int lo = std::max(1, d - p.M), hi = std::min(p.N, d - 1);
            int blocks = (hi - lo + 256) / 256;
            diag_kernel<<<blocks, 256>>>(A, B, prev2, prev, cur, d, lo, hi,
                                         p.match, p.mismatch, p.gap, gsum, gkey);
            int *tmp = prev2; prev2 = prev; prev = cur; cur = tmp;
        }
    } else {
        for (int d = 0; d <= rows + cols - 2; d++) {
            int lo = std::max(0, d - (cols - 1)), hi = std::min(d, rows - 1);
            if (version == 2)
                tile_kernel<<<hi - lo + 1, T, shmem>>>(A, B, top, left, corner, p.N, p.M, T, d, lo,
                                                       p.match, p.mismatch, p.gap, gsum, gkey);
            else
                opt_kernel<<<hi - lo + 1, T / K, shmem>>>(A, B, top, left, corner, p.N, p.M, T, d, lo,
                                                          p.match, p.mismatch, p.gap, gsum, gkey);
        }
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));

    unsigned int sum;
    u64 key;
    CHECK(cudaMemcpy(&sum, gsum, sizeof(sum), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&key, gkey, sizeof(key), cudaMemcpyDeviceToHost));
    Best b = {0, 0, 0};
    if (key)
        b = {(int)(key >> 42), (int)(MASK - ((key >> 21) & MASK)), (int)(MASK - (key & MASK))};
    print_result(b, sum, ms / 1000.0);
}

