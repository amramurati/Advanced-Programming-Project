// Runs the main algorithm.
// Uses parallel processing.
// Calculates the final results.

#include <omp.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#include <mpi.h>
#define HD
#endif

// ---------- 1. Shared by all versions ----------

// sequence generator, exactly as given in the project (section 2.1)
HD static inline uint32_t fmix32(uint32_t x) { /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
HD static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

struct Params { int N, M, id, match, mismatch, gap; uint32_t seed; };

static Params make_params(int N, int M, int id) {
    const int MA[8] = { 2, 3, 2, 3, 2, 3, 2, 3};
    const int MI[8] = {-3,-3,-2,-4,-4,-3,-3,-4};
    const int GA[8] = {-4,-5,-4,-5,-3,-6,-5,-6};
    return {N, M, id, MA[id % 8], MI[id % 8], GA[id % 8], 1000u * (uint32_t)id + 17u};
}

// returns s with s[k] = seq_char(sid, first + k) for k = 1..n
static std::vector<char> make_seq(uint32_t sid, int first, int n) {
    std::vector<char> s(n + 1);
    for (int k = 1; k <= n; k++) s[k] = seq_char(sid, (uint32_t)(first + k));
    return s;
}

struct Best { int score, i, j; };

// tie-break: higher score, then smaller i, then smaller j
static inline bool better(const Best &a, const Best &b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.i != b.i) return a.i < b.i;
    return a.j < b.j;
}

// the recurrence
static inline int cell(int diag, int up, int left, char a, char b, const Params &p) {
    int h = diag + (a == b ? p.match : p.mismatch);
    h = std::max(h, up + p.gap);
    h = std::max(h, left + p.gap);
    return std::max(h, 0);
}

static void print_result(const Best &b, uint32_t sum, double sec) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", b.score, b.i, b.j, sum, sec);
}

// ---------- 2. Sequential: row by row (Part A1) ----------

static void run_seq(const Params &p) {
    auto A = make_seq(2 * p.seed, 0, p.N);
    auto B = make_seq(2 * p.seed + 1, 0, p.M);
    std::vector<int> prev(p.M + 1, 0), cur(p.M + 1, 0);   // two rows only
    Best best = {0, 0, 0};
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    for (int i = 1; i <= p.N; i++) {
        for (int j = 1; j <= p.M; j++) {
            int h = cell(prev[j-1], prev[j], cur[j-1], A[i], B[j], p);
            cur[j] = h;
            sum += (uint32_t)h;
            if (h > best.score) best = {h, i, j};   // row-major: first one wins
        }
        std::swap(prev, cur);
    }
    print_result(best, sum, omp_get_wtime() - t0);
}

// ---------- 3. OpenMP: one anti-diagonal at a time (Part A2) ----------

static void run_omp_diag(const Params &p) {
    auto A = make_seq(2 * p.seed, 0, p.N);
    auto B = make_seq(2 * p.seed + 1, 0, p.M);
    std::vector<int> d0(p.N + 1, 0), d1(p.N + 1, 0), d2(p.N + 1, 0); // three diagonals
    Best best = {0, 0, 0};
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int *prev2 = d0.data(), *prev = d1.data(), *cur = d2.data(); // private
        Best mine = {0, 0, 0};
        uint32_t mysum = 0;

        for (int d = 2; d <= p.N + p.M; d++) {     // d = i + j
            int lo = std::max(1, d - p.M), hi = std::min(p.N, d - 1);
            #pragma omp for schedule(static)       // barrier at the end
            for (int i = lo; i <= hi; i++) {
                int h = cell(prev2[i-1], prev[i-1], prev[i], A[i], B[d - i], p);
                cur[i] = h;
                mysum += (uint32_t)h;
                Best c = {h, i, d - i};
                if (h > 0 && better(c, mine)) mine = c;
            }
            int *tmp = prev2; prev2 = prev; prev = cur; cur = tmp;
        }
        #pragma omp critical
        {
            sum += mysum;
            if (better(mine, best)) best = mine;
        }
    }
    print_result(best, sum, omp_get_wtime() - t0);
}

// ---------- 4. OpenMP tiles: anti-diagonals of T x T blocks (Part A3, also used by MPI) ----------

// One tile of h rows and w columns, computed by one thread.
// top: row above (in) / bottom row (out). left: column left (in) / right column (out).
static void compute_tile(const Params &p, const char *a, const char *__restrict__ b,
                         int h, int w, int *__restrict__ top, int *__restrict__ left,
                         int corner, int i0, int j0, Best &best, uint32_t &sum) {
    const Params q = p;                 // local copy stays in registers
    Best bt = best;
    int top_score = std::max(bt.score, 1);
    uint32_t s = 0;
    int diag = corner;
    for (int i = 1; i <= h; i++) {
        const char ai = a[i];
        int next_diag = left[i], lf = left[i];
        for (int j = 1; j <= w; j++) {
            int up = top[j];
            int v = cell(diag, up, lf, ai, b[j], q);
            top[j] = v;
            diag = up;
            lf = v;
            s += (uint32_t)v;
            if (v >= top_score) {
                Best c = {v, i0 + i, j0 + j};
                if (better(c, bt) || bt.score == 0) { bt = c; top_score = v; }
            }
        }
        left[i] = lf;
        diag = next_diag;
    }
    best = bt;
    sum += s;
}

// N x W rectangle cut into T x T tiles. left[0] is the corner value; on return
// left[0..N] is what the right neighbour needs (its corner + our last column).
static void tiled_block(const Params &p, const char *a, const char *b, int N, int W,
                        int *top, int *left, int T, int i0, int j0,
                        Best &best, uint32_t &sum, int threads) {
    int rows = (N - 1) / T + 1;
    int cols = W > 0 ? (W - 1) / T + 1 : 1;
    std::vector<int> corner(rows);
    for (int r = 0; r < rows; r++) corner[r] = left[(size_t)r * T];
    int new_corner = W > 0 ? top[W] : left[0];
    uint32_t total = 0;
    Best global = best;

    #pragma omp parallel num_threads(threads)
    {
        Best mine = {0, 0, 0};
        uint32_t mysum = 0;
        for (int d = 0; d <= rows + cols - 2; d++) {   // tiles with r + c = d
            int lo = std::max(0, d - (cols - 1)), hi = std::min(d, rows - 1);
            #pragma omp for schedule(dynamic, 1)
            for (int r = lo; r <= hi; r++) {
                int ti = r * T, tj = (d - r) * T;
                int h = std::min(T, N - ti), w = std::min(T, W - tj);
                int my_corner = corner[r];
                if (w > 0) corner[r] = top[tj + w];    // save before overwrite
                compute_tile(p, a + ti, b + tj, h, w, top + tj, left + ti,
                             my_corner, i0 + ti, j0 + tj, mine, mysum);
            }
        }
        #pragma omp critical
        {
            total += mysum;
            if (mine.score > 0 && (global.score == 0 || better(mine, global))) global = mine;
        }
    }
    left[0] = new_corner;
    best = global;
    sum += total;
}

static void run_omp_tiled(const Params &p, int T) {
    auto A = make_seq(2 * p.seed, 0, p.N);
    auto B = make_seq(2 * p.seed + 1, 0, p.M);
    std::vector<int> top(p.M + 1, 0), left(p.N + 1, 0);
    Best best = {0, 0, 0};
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    tiled_block(p, A.data(), B.data(), p.N, p.M, top.data(), left.data(), T, 0, 0,
                best, sum, omp_get_max_threads());
    print_result(best, sum, omp_get_wtime() - t0);
}

#ifndef __CUDACC__
// ---------- 5. MPI: each process owns some columns (Part B and D2) ----------

// Ping-pong: prints CSV "bytes,seconds" (one-way time, median of 5).
static void run_pingpong() {
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (P != 2) {
        if (rank == 0) fprintf(stderr, "pingpong needs 2 ranks\n");
        return;
    }
    const int max = 16 * 1024 * 1024;
    std::vector<char> buf(max);
    if (rank == 0) printf("bytes,seconds\n");
    for (int n = 1; n <= max; n *= 2) {
        int reps = n <= 4096 ? 2000 : n <= 262144 ? 200 : 20;
        std::vector<double> t;
        for (int s = -1; s < 5; s++) {             // s = -1 is a warm-up
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int r = 0; r < reps; r++) {
                if (rank == 0) {
                    MPI_Send(buf.data(), n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                    MPI_Recv(buf.data(), n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf.data(), n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(buf.data(), n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
                }
            }
            if (s >= 0) t.push_back((MPI_Wtime() - t0) / (2.0 * reps));
        }
        std::sort(t.begin(), t.end());
        if (rank == 0) printf("%d,%.9e\n", n, t[2]);
    }
}

// our own reduction: MPI_MAXLOC cannot do "smallest i, then smallest j"
static void best_op(void *in, void *inout, int *len, MPI_Datatype *) {
    Best *a = (Best *)in, *b = (Best *)inout;
    for (int k = 0; k < *len; k++)
        if (better(a[k], b[k])) b[k] = a[k];
}

// Pipelined wavefront: rank r owns a band of columns, block rows of height Bh.
static void run_mpi(const Params &p, int Bh, int T, int threads) {
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    Bh = std::min(Bh, p.N);

    int first = (int)((long long)p.M * rank / P);
    int W = (int)((long long)p.M * (rank + 1) / P) - first;
    auto A = make_seq(2 * p.seed, 0, p.N);
    auto B = make_seq(2 * p.seed + 1, first, W);   // only my part of B
    std::vector<int> top(W + 1, 0), left(Bh + 1, 0);
    Best best = {0, 0, 0};
    uint32_t sum = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i0 = 0; i0 < p.N; i0 += Bh) {
        int h = std::min(Bh, p.N - i0);
        if (rank > 0)                               // corner + h values
            MPI_Recv(left.data(), h + 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            std::fill(left.begin(), left.end(), 0);

        tiled_block(p, A.data() + i0, B.data(), h, W, top.data(), left.data(), T,
                    i0, first, best, sum, threads);

        if (rank < P - 1)
            MPI_Send(left.data(), h + 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
    }

    MPI_Datatype best_type;
    MPI_Op op;
    MPI_Type_contiguous(3, MPI_INT, &best_type);
    MPI_Type_commit(&best_type);
    MPI_Op_create(best_op, 1, &op);

    Best mine = best, result;
    if (mine.score == 0) mine.i = mine.j = INT_MAX;
    uint32_t total = 0;
    MPI_Reduce(&mine, &result, 1, best_type, op, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sum, &total, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    double sec = MPI_Wtime() - t0, maxsec;
    MPI_Reduce(&sec, &maxsec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        if (result.score == 0) result.i = result.j = 0;
        print_result(result, total, maxsec);
    }
    MPI_Op_free(&op);
    MPI_Type_free(&best_type);
}
#endif

#ifdef __CUDACC__
#include "gpu.h"
#endif

// ---------- 6. main ----------

int main(int argc, char **argv) {
#ifndef __CUDACC__
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#endif
    std::string mode = argc > 1 ? argv[1] : "";
    int N = argc > 2 ? atoi(argv[2]) : 0, M = argc > 3 ? atoi(argv[3]) : 0;
    int id = argc > 4 ? atoi(argv[4]) : 0;
    int opt1 = argc > 5 ? atoi(argv[5]) : 0, opt2 = argc > 6 ? atoi(argv[6]) : 0;
    int status = 0;

    if (mode != "pingpong" && (N < 1 || M < 1 || id < 0 || opt1 < 0 || opt2 < 0)) {
        fprintf(stderr, "usage: %s MODE N M [ID] [option1] [option2]\n", argv[0]);
        status = 1;
    } else {
        Params p = make_params(N, M, id);
        if (mode == "seq") run_seq(p);
        else if (mode == "omp_diag") run_omp_diag(p);
        else if (mode == "omp_tiled") run_omp_tiled(p, opt1 ? opt1 : 256);
#ifndef __CUDACC__
        else if (mode == "pingpong") run_pingpong();
        else if (mode == "mpi") run_mpi(p, opt1 ? opt1 : 256, INT_MAX, 1);
        else if (mode == "hybrid") run_mpi(p, opt1 ? opt1 : 1024, opt2 ? opt2 : 128, omp_get_max_threads());
#else
        else if (mode == "cuda_naive") run_cuda(p, 1, 256);
        else if (mode == "cuda_tiled" && opt1 <= 1024) run_cuda(p, 2, opt1 ? opt1 : 256);
        else if (mode == "cuda_opt" && opt1 % K == 0 && opt1 <= 1024 * K) run_cuda(p, 3, opt1 ? opt1 : 512);
#endif
        else {
            fprintf(stderr, "unknown mode, bad tile size, or mode not in this build: %s\n", mode.c_str());
            status = 1;
        }
    }
#ifndef __CUDACC__
    MPI_Finalize();
#endif
    return status;
}
