// Phase 20E. No Python, ATen, GGUF mapping or pageable expert fallback.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" cudaError_t travai_w4a16_moe_forward(
    const void*, const int32_t*, const float*, const uint8_t*, const void*,
    const uint8_t*, const void*, int64_t, int64_t, int64_t, int64_t,
    int, int, int, void*, void*, cudaStream_t);

namespace {
using Clock = std::chrono::steady_clock;
using BF = __nv_bfloat16;
constexpr int H = 2048, D = 1024, K = 8, E = 64, N = 16 * E, QD = 8, Vocab = 50304;
constexpr size_t Down = H * D, GateScale = Down + H * D / 2;
constexpr size_t DownScale = GateScale + 4 * H * D / 128, Row = DownScale + 2 * H * D / 128;
constexpr double MiB = 1048576.;
static_assert(Row == 3244032 && Row % 4096 == 0 && sizeof(size_t) == 8);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(int(status)));
}
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    operator cudaStream_t() const { return s; }
};
struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    void record(cudaStream_t s) { check(cudaEventRecord(e, s)); }
    void wait(cudaStream_t s) const { check(cudaStreamWaitEvent(s, e, 0)); }
    void sync() const { check(cudaEventSynchronize(e)); }
};
struct Span {
    Event start, stop;
    double elapsed() const {
        float value;
        check(cudaEventElapsedTime(&value, start.e, stop.e));
        return value;
    }
};
struct Memory {
    std::vector<void*> device, host;
    size_t bytes = 0;
    template<class T> T* gpu(size_t n) {
        void* p;
        check(cudaMalloc(&p, n * sizeof(T)));
        device.push_back(p);
        bytes += n * sizeof(T);
        return static_cast<T*>(p);
    }
    template<class T> T* pinned(size_t n) {
        void* base;
        check(cudaMallocHost(&base, n * sizeof(T) + 4095));
        host.push_back(base);
        return reinterpret_cast<T*>((uintptr_t(base) + 4095) & ~uintptr_t(4095));
    }
    ~Memory() {
        cudaDeviceSynchronize();
        for (auto p : device) cudaFree(p);
        for (auto p : host) cudaFreeHost(p);
    }
};

// Each request has a prefill, then 31 single steps or eight B4 groups.
// Rows are token-major, sorted in the same expert order as Tiered3Engine.
struct Call {
    int layer, logical, tokens, prefix, head, delivered;
    size_t offset;
    bool masked;
};
struct Request {
    std::vector<Call> calls;
};
struct Trace {
    std::array<Request, 16> requests;
    std::vector<int32_t> ids;
    std::vector<float> weights;
    int max_tokens = 4;
    explicit Trace(const char* path, int selected) {
        std::ifstream f(path, std::ios::binary);
        require(bool(f), "Cannot open trace");
        auto read = [&](void* dst, size_t bytes) {
            require(bool(f.read(static_cast<char*>(dst), bytes)), "Truncated trace");
        };
        auto number = [&]() { uint32_t v; read(&v, 4); return v; };
        char magic[8];
        read(magic, 8);
        require(std::string(magic, 8) == "TRV20E01", "Unknown trace version");
        for (int rounds : {0, 2, 4}) {
            require(number() == rounds, "Bad trace section");
            for (auto& request : requests) {
                unsigned prompt = number();
                require(prompt > 0 && prompt <= 480, "Bad prefill length");
                // The runner verifies these 32 generated IDs against Phase 20D.
                f.seekg(32 * sizeof(uint32_t), std::ios::cur);
                auto pass = [&](int tokens, int prefix, int head, int delivered) {
                    int logical = 0;
                    for (int layer = 0; layer < 16; ++layer) {
                        int loops = rounds && layer >= 4 && layer <= 11 ? 2 : 1;
                        for (int loop = 0; loop < loops; ++loop, ++logical) {
                            require(number() == layer && number() == tokens, "Trace layer/width mismatch");
                            int n = tokens * K;
                            if (rounds != selected) {
                                f.seekg(n * 5, std::ios::cur);
                                continue;
                            }
                            bool last = layer == 15;
                            size_t off = ids.size();
                            request.calls.push_back({layer, logical, tokens, prefix,
                                last ? head : 0, last ? delivered : 0, off, head == 4});
                            max_tokens = std::max(max_tokens, tokens);
                            uint8_t raw[480 * K];
                            read(raw, n);
                            weights.resize(off + n);
                            read(weights.data() + off, n * sizeof(float));
                            for (int i = 0; i < n; ++i) {
                                require(raw[i] < E && (!(i % K) || raw[i-1] < raw[i]) &&
                                    weights[off+i] >= 0 && weights[off+i] <= 1, "Invalid top-8 route");
                                ids.push_back(raw[i]);
                            }
                        }
                    }
                };
                pass(prompt, 0, 1, rounds ? 0 : 1);
                if (!rounds) {
                    for (int i = 0; i < 31; ++i) pass(1, prompt + i, 1, 1);
                } else {
                    for (int i = 0; i < 32; i += 4) {
                        for (int j = 0; j < rounds; ++j) pass(4, prompt + i, 4, 0);
                        pass(4, prompt + i, 1, 4);
                    }
                }
            }
        }
        auto end = f.tellg();
        require(!ids.empty() && end >= 0 && f.seekg(0, std::ios::end).tellg() == end,
                "Bad trace length");
    }
};

struct Move { int key, gpu, ram; };
struct Plan {
    Move swaps[E], fills[E];
    int ns = 0, nf = 0;
    int slot[E];
};
struct Stats {
    int64_t l1 = 0, l2 = 0, l3 = 0, demotions = 0, calls = 0;
    double disk = 0, upload = 0, moe = 0, attn = 0, head = 0, total = 0, p95 = 0;
};

// Two intrusive LRU lists per tier. Keys are dense global expert numbers.
struct Tier {
    struct Node { int slot = -1, prev = -1, next = -1; bool hot = false; };
    Node nodes[N];
    int first[2] = {-1,-1}, last[2] = {-1,-1};
    int capacity, used = 0;
    explicit Tier(int n) : capacity(n) {}
    int detach(int key) {
        Node& a = nodes[key];
        int s = a.slot;
        if (s < 0) return -1;
        if (a.prev < 0) first[a.hot] = a.next; else nodes[a.prev].next = a.next;
        if (a.next < 0) last[a.hot] = a.prev; else nodes[a.next].prev = a.prev;
        a.slot = -1;
        return s;
    }
    void put(int key, int slot) {
        Node& a = nodes[key];
        a.slot = slot;
        a.prev = last[a.hot];
        a.next = -1;
        if (a.prev < 0) first[a.hot] = key; else nodes[a.prev].next = key;
        last[a.hot] = key;
    }
    int allocate(int& victim) {
        victim = -1;
        if (used < capacity) return used++;
        victim = first[0] >= 0 ? first[0] : first[1];
        require(victim >= 0, "No unreserved cache slot");
        return detach(victim);
    }
    void prioritize(const std::vector<int>& rank, int limit) {
        std::vector<std::pair<int,int>> entries;
        for (int h : {0,1}) while (first[h] >= 0) {
            int key = first[h];
            entries.emplace_back(key, detach(key));
        }
        for (auto& a : nodes) a.hot = false;
        for (int i = 0; i < std::min(limit, int(rank.size())); ++i) nodes[rank[i]].hot = true;
        for (auto [key, slot] : entries) put(key, slot);
    }
};

struct Cache {
    Tier l1, l2;
    int counts[N]{}, total = 0, previous = 0;
    double affinity[4][N]{}; // global, coding, systems, science
    Cache(int a, int b) : l1(a), l2(b) {}
    void begin(int domain) {
        if (!l2.capacity) return;
        if (total) {
            std::vector<int> rank;
            double score[N];
            for (int k = 0; k < N; ++k) {
                for (int d : {0, previous})
                    affinity[d][k] = 0.6 * affinity[d][k] + 0.4 * counts[k] / total;
                score[k] = affinity[0][k] + 3 * affinity[domain][k];
                if (affinity[0][k] > 0) rank.push_back(k);
                counts[k] = 0;
            }
            std::sort(rank.begin(), rank.end(), [&](int a, int b) {
                return score[a] == score[b] ? a < b : score[a] > score[b];
            });
            l1.prioritize(rank, 3 * l1.capacity / 4);
            l2.prioritize(rank, 3 * (l1.capacity + l2.capacity) / 4);
        }
        previous = domain;
        total = 0;
    }
    void resolve(int layer, const int32_t* ids, int n, Plan& p, Stats& stats) {
        bool active[E]{};
        for (int i = 0; i < n; ++i) active[ids[i]] = true;
        for (int e = 0; e < E; ++e) if (active[e]) {
            int k = layer * E + e;
            ++counts[k]; ++total;
            int g = l1.detach(k);
            if (g >= 0) { ++stats.l1; p.slot[e] = g; }
            else {
                int r = l2.detach(k);
                if (r >= 0) p.swaps[p.ns++] = {k,-1,r};
                else p.fills[p.nf++] = {k,-1,-1};
            }
        }
        stats.l2 += p.ns;
        stats.l3 += p.nf;
        // Reserve hits before eviction. Promote all L2 hits before disk fills.
        for (int i = 0; i < p.ns + p.nf; ++i) {
            Move& m = i < p.ns ? p.swaps[i] : p.fills[i - p.ns];
            int victim, ignored;
            p.slot[m.key % E] = m.gpu = l1.allocate(victim);
            if (victim >= 0 && l2.capacity) {
                if (m.ram < 0) m.ram = l2.allocate(ignored);
                l2.put(victim, m.ram);
                ++stats.demotions;
            }
        }
        for (int e = 0; e < E; ++e) if (active[e]) l1.put(layer * E + e, p.slot[e]);
    }
};

// Single producer, one synchronous file cursor per lane. No worker uses CUDA.
class Reader {
    struct Lane {
        HANDLE file = INVALID_HANDLE_VALUE;
        std::thread thread;
        uint8_t* dest{};
        int key{};
        DWORD error{};
        Clock::time_point start, stop;
        ~Lane() { if (file != INVALID_HANDLE_VALUE) CloseHandle(file); }
    } lanes[QD];
    std::mutex mutex;
    std::condition_variable jobs, done;
    int generation = 0, count = 0, pending = 0;
    bool closing = false;

    void worker(int i) {
        Lane& lane = lanes[i];
        std::unique_lock<std::mutex> lock(mutex);
        int seen = 0;
        while (true) {
            jobs.wait(lock, [&] { return closing || seen != generation; });
            if (closing) return;
            seen = generation;
            if (i >= count) continue;
            lock.unlock();
            LARGE_INTEGER pos{};
            pos.QuadPart = int64_t(lane.key) * Row;
            DWORD bytes = 0;
            lane.start = Clock::now();
            bool ok = SetFilePointerEx(lane.file, pos, nullptr, FILE_BEGIN) &&
                      ReadFile(lane.file, lane.dest, DWORD(Row), &bytes, nullptr);
            lane.error = ok ? (bytes == Row ? ERROR_SUCCESS : ERROR_HANDLE_EOF) : GetLastError();
            lane.stop = Clock::now();
            lock.lock();
            if (!--pending) done.notify_one();
        }
    }
    void close() {
        { std::lock_guard<std::mutex> lock(mutex); closing = true; }
        jobs.notify_all();
        for (auto& lane : lanes) if (lane.thread.joinable()) lane.thread.join();
    }
public:
    explicit Reader(const std::wstring& path) {
        for (auto& lane : lanes) {
            lane.file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (lane.file == INVALID_HANDLE_VALUE)
                throw std::runtime_error("CreateFileW error " + std::to_string(GetLastError()));
            LARGE_INTEGER size{};
            require(GetFileSizeEx(lane.file, &size) && size.QuadPart == N * Row, "Bad packed size");
        }
        try {
            for (int i = 0; i < QD; ++i) lanes[i].thread = std::thread(&Reader::worker, this, i);
        } catch (...) { close(); throw; }
    }
    ~Reader() { close(); }
    void submit(const Move* m, int n, uint8_t** rows) {
        std::lock_guard<std::mutex> lock(mutex);
        for (int i = 0; i < n; ++i) {
            lanes[i].key = m[i].key;
            lanes[i].dest = rows[i];
        }
        count = pending = n;
        ++generation;
        jobs.notify_all();
    }
    double finish() {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return !pending; });
        auto first = lanes[0].start, last = lanes[0].stop;
        for (int i = 0; i < count; ++i) {
            if (lanes[i].error)
                throw std::runtime_error("Direct read failed at expert " + std::to_string(lanes[i].key)
                                         + ", Win32 error " + std::to_string(lanes[i].error));
            first = std::min(first, lanes[i].start);
            last = std::max(last, lanes[i].stop);
        }
        return ms(first, last);
    }
};

struct Storage {
    Reader reader;
    Stream copy_stream;
    uint8_t* pool;
    uint8_t* ram[256]{};
    uint8_t* bank[2][QD]{};
    Event uploaded[2];
    int cursor = 0, batches = 0;
    Span timing[E / QD + 1];
    Storage(Memory& mem, const std::wstring& path, int a, int b)
        : reader(path), pool(mem.gpu<uint8_t>(a * Row)) {
        auto rows = mem.pinned<uint8_t>((b + 2 * QD) * Row);
        for (int i = 0; i < b; ++i) ram[i] = rows + i * Row;
        for (int i = 0; i < 2 * QD; ++i) bank[i/QD][i%QD] = rows + (b+i) * Row;
    }
    void transfer(const Move* m, int n, bool disk, Stats& stats) {
        int b = cursor;
        cursor ^= 1;
        auto rows = bank[b];
        if (disk) {
            // GPU stream ordering alone cannot protect a CPU ReadFile destination.
            uploaded[b].sync();
            reader.submit(m, n, rows);
        }
        for (int i = 0; i < n; ++i) if (m[i].ram >= 0) {
            auto& victim = ram[m[i].ram];
            if (!disk) std::swap(victim, rows[i]);
            check(cudaMemcpyAsync(victim, pool + m[i].gpu * Row, Row,
                                  cudaMemcpyDeviceToHost, copy_stream));
        }
        if (disk) stats.disk += reader.finish();
        auto& span = timing[batches++];
        span.start.record(copy_stream);
        for (int i = 0; i < n; ++i)
            check(cudaMemcpyAsync(pool + m[i].gpu * Row, rows[i], Row,
                                  cudaMemcpyHostToDevice, copy_stream));
        span.stop.record(copy_stream);
        uploaded[b].record(copy_stream);
    }
    void stage(const Plan& p, cudaStream_t compute, Stats& stats) {
        for (int i = 0; i < p.ns; i += QD)
            transfer(p.swaps + i, std::min(QD, p.ns-i), false, stats);
        for (int i = 0; i < p.nf; i += QD)
            transfer(p.fills + i, std::min(QD, p.nf-i), true, stats);
        if (batches) uploaded[cursor ^ 1].wait(compute);
    }
    void collect(Stats& stats) {
        for (int i = 0; i < batches; ++i) stats.upload += timing[i].elapsed();
        batches = 0;
    }
    void preload(int slots) {
        Stats ignored;
        for (int k = 0; k < slots; k += QD) {
            Move batch[QD];
            for (int i = 0; i < QD; ++i) batch[i] = {k+i,k+i,-1};
            transfer(batch, QD, true, ignored);
            batches = 0;
        }
        check(cudaStreamSynchronize(copy_stream));
    }
};

// Synthetic dense weights, real BF16 dimensions. Every physical layer has
// separate projections. Repeated logical layers keep independent KV histories.
__global__ void initialize(BF* data, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned x = unsigned(i) * 2654435761u;
        x = (x ^ (x >> 16)) * 2246822519u;
        data[i] = __float2bfloat16((float(x >> 16) / 32768.f - 1.f) * scale);
    }
}

__global__ void residual(BF* x, const BF* delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
}

__global__ void norm_rope(const BF* src, BF* rows, int prefix) {
    __shared__ float sum[256];
    int t = threadIdx.x;
    BF* row = rows + blockIdx.x * H;
    src += blockIdx.x * H;
    float s = 0;
    for (int i = t; i < H; i += 256) {
        float x = __bfloat162float(src[i]);
        s += x*x;
    }
    sum[t] = s;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) sum[t] += sum[t+d];
        __syncthreads();
    }
    float scale = rsqrtf(sum[0] / H + 1e-5f);
    for (int j = t; j < H/2; j += 256) {
        int i = (j / 64) * 128 + j % 64;
        float a = __bfloat162float(src[i]) * scale, b = __bfloat162float(src[i+64]) * scale;
        float c = 1, s0 = 0;
        if (prefix >= 0)
            sincosf((prefix + blockIdx.x) * powf(10000.f, -float(j % 64)/64), &s0, &c);
        row[i] = __float2bfloat16(a*c - b*s0);
        row[i+64] = __float2bfloat16(b*c + a*s0);
    }
}

// One CTA per query/head. Warp reductions for QK and a tiled weighted V sum.
__global__ void attention(const BF* q, const BF* k, const BF* v, BF* dst, int prefix, int width, bool masked) {
    __shared__ float scores[512];
    int t = threadIdx.x, lane = t % 32, row = blockIdx.x / 16, head = (blockIdx.x % 16) * 128;
    int end = prefix + (masked ? width : row + 1);
    q += row * H + head;
    for (int j = t / 32; j < end; j += 4) {
        float s = 0;
        for (int d = lane; d < 128; d += 32)
            s += __bfloat162float(q[d]) * __bfloat162float(k[j*H + head+d]);
        for (int d = 16; d; d >>= 1) s += __shfl_down_sync(0xffffffff, s, d);
        if (!lane) scores[j] = s * 0.08838834765f;
    }
    __syncthreads();
    if (!t) {
        float m = scores[0], sum = 0;
        for (int j = 1; j < end; ++j) m = fmaxf(m, scores[j]);
        for (int j = 0; j < end; ++j) sum += (scores[j] = expf(scores[j] - m));
        for (int j = 0; j < end; ++j) scores[j] /= sum;
    }
    __syncthreads();
    float s = 0;
    for (int j = 0; j < end; ++j) s += scores[j] * __bfloat162float(v[j*H + head+t]);
    dst[row*H + head+t] = __float2bfloat16(s);
}

struct Dense {
    cublasHandle_t handle{};
    cudaStream_t stream;
    int context;
    BF *matrix, *lm, *q, *kv, *mixed, *logits, *gate, *scores;
    Dense(Memory& mem, cudaStream_t s, int width, int layers) : stream(s), context(width + 32) {
        constexpr int elements = 16 * 4 * H * H;
        matrix = mem.gpu<BF>(elements);
        lm = mem.gpu<BF>(Vocab * H);
        gate = mem.gpu<BF>(16 * E * H);
        scores = mem.gpu<BF>(width * E);
        q = mem.gpu<BF>(width * H);
        mixed = mem.gpu<BF>(width * H);
        kv = mem.gpu<BF>(2 * layers * context * H);
        logits = mem.gpu<BF>(4 * Vocab);
        initialize<<<elements/256,256,0,s>>>(matrix, elements, .035f);
        initialize<<<Vocab*H/256,256,0,s>>>(lm, Vocab * H, .035f);
        initialize<<<16*E*H/256,256,0,s>>>(gate, 16 * E * H, .035f);
        check(cudaGetLastError());
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, s));
    }
    ~Dense() { cublasDestroy(handle); }
    void project(const BF* w, const BF* x, BF* y, int n, int out = H) {
        const float a = 1, b = 0;
        check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, n, H, &a,
            w, CUDA_R_16BF, H, x, CUDA_R_16BF, H, &b, y, CUDA_R_16BF, out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void layer(const Call& c, BF* x, BF* result) {
        auto w = matrix + c.layer * 4 * H * H;
        auto k = kv + c.logical * 2 * context * H, v = k + context * H;
        int n = c.tokens, pos = c.prefix * H;
        if (!c.logical) initialize<<<n*H/256,256,0,stream>>>(x, n*H, .5f);
        norm_rope<<<n,256,0,stream>>>(x, result, -1);
        project(w, result, q, n);
        project(w + H*H, result, k + pos, n);
        project(w + 2*H*H, result, v + pos, n);
        norm_rope<<<n,256,0,stream>>>(q, q, c.prefix);
        norm_rope<<<n,256,0,stream>>>(k + pos, k + pos, c.prefix);
        attention<<<16*n,128,0,stream>>>(q, k, v, mixed, c.prefix, n, c.masked);
        project(w + 3*H*H, mixed, result, n);
        residual<<<n*H/256,256,0,stream>>>(x, result);
        norm_rope<<<n,256,0,stream>>>(x, result, -1);
        // Charge the router projection. Recorded IDs and weights control dispatch.
        project(gate + c.layer * E * H, result, scores, n, E);
        check(cudaGetLastError());
    }
};

struct Replay {
    Memory mem;
    Stream compute;
    Storage storage;
    Cache cache;
    std::unique_ptr<Dense> dense;
    const Trace& trace;
    Stats stats;
    BF *x, *input, *out, *scratch;
    float* router;
    int32_t *routes, *cpu, *slots;
    Span moe, attn, lm;
    Event routed, delivered;
    bool pending = false;
    int capacity;

    Replay(const Trace& tr, const std::wstring& path, int a, int b, int rounds, bool full)
        : storage(mem, path, a, b), cache(a,b), trace(tr), capacity(a) {
        int n = trace.max_tokens;
        x = mem.gpu<BF>(n * H);
        input = mem.gpu<BF>(n * H);
        out = mem.gpu<BF>(n * H);
        scratch = mem.gpu<BF>(n * K * D);
        routes = mem.gpu<int32_t>(trace.ids.size());
        router = mem.gpu<float>(trace.weights.size());
        slots = mem.gpu<int32_t>(n * K);
        cpu = mem.pinned<int32_t>(n * K);
        check(cudaMemcpy(routes, trace.ids.data(), trace.ids.size()*4, cudaMemcpyHostToDevice));
        check(cudaMemcpy(router, trace.weights.data(), trace.weights.size()*4, cudaMemcpyHostToDevice));
        initialize<<<n*H/256,256,0,compute.s>>>(x, n*H, .5f);
        if (full) dense = std::make_unique<Dense>(mem, compute, n, rounds ? 24 : 16);

        // Warm code paths on a synthetic zero row, without priming the demand caches.
        check(cudaMemsetAsync(storage.pool, 0, Row, compute));
        check(cudaMemsetAsync(slots, 0, n*K*4, compute));
        for (int width : {1,4,n}) {
            if (dense) dense->layer({0,0,width,0,1,0,0,false}, x, input);
            forward(width, 0);
            if (dense) dense->project(dense->lm, out, dense->logits, std::min(width,4), Vocab);
        }
        check(cudaStreamSynchronize(compute));
        if (a == N) {
            storage.preload(N);
            for (int k = 0; k < N; ++k) cache.l1.put(k,k);
            cache.l1.used = N;
        }
    }
    void forward(int n, size_t offset) {
        const auto p = storage.pool;
        check(travai_w4a16_moe_forward(dense ? input : x, slots, router + offset,
            p, p + GateScale, p + Down, p + DownScale, Row, Row/2, Row, Row/2,
            n, capacity, 1, scratch, out, compute));
    }
    void collect() {
        if (pending) {
            stats.moe += moe.elapsed();
            storage.collect(stats);
            pending = false;
        }
    }
    void layer(const Call& c) {
        if (dense) {
            attn.start.record(compute);
            dense->layer(c, x, input);
            attn.stop.record(compute);
        }
        // Emulate router visibility on the compute stream. No oracle lookahead.
        // This host boundary also retires all previous readers of GPU slots.
        int n = c.tokens * K;
        check(cudaMemcpyAsync(cpu, routes + c.offset, n * 4, cudaMemcpyDeviceToHost, compute));
        routed.record(compute);
        routed.sync();
        collect();
        if (dense) stats.attn += attn.elapsed();
        Plan plan;
        cache.resolve(c.layer, cpu, n, plan, stats);
        for (int i = 0; i < n; ++i) cpu[i] = plan.slot[cpu[i]];
        check(cudaMemcpyAsync(slots, cpu, n * 4, cudaMemcpyHostToDevice, compute));
        storage.stage(plan, compute, stats);
        moe.start.record(compute);
        forward(c.tokens, c.offset);
        moe.stop.record(compute);
        pending = true;
        ++stats.calls;
        if (dense) residual<<<c.tokens*H/256,256,0,compute.s>>>(x, out);
        if (dense && c.head) {
            lm.start.record(compute);
            norm_rope<<<c.head,256,0,compute.s>>>(x + (c.tokens-c.head)*H, input, -1);
            dense->project(dense->lm, input, dense->logits, c.head, Vocab);
            lm.stop.record(compute);
        }
    }
    Stats run() {
        constexpr int domains[] = {1,2,3,1};
        std::vector<double> itl;
        itl.reserve(496);
        int tokens = 0;
        auto start = Clock::now();
        for (int i = 0; i < 16; ++i) {
            if (!(i % 4)) cache.begin(domains[i/4]);
            bool first = true;
            Clock::time_point last;
            for (auto& c : trace.requests[i].calls) {
                layer(c);
                if (!c.head) continue;
                delivered.record(compute);
                delivered.sync();
                auto now = Clock::now();
                if (dense) stats.head += lm.elapsed();
                collect();
                if (!c.delivered) continue;
                if (!first) itl.push_back(ms(last, now));
                first = false;
                last = now;
                tokens += c.delivered;
                for (int j = 1; j < c.delivered; ++j) itl.push_back(0.);
            }
        }
        stats.total = ms(start, Clock::now());
        require(tokens == 512 && itl.size() == 496, "Delivery accounting mismatch");
        std::sort(itl.begin(), itl.end());
        stats.p95 = itl[(95*itl.size()+99)/100 - 1];
        return stats;
    }
};

void print(const Replay& replay, const Stats& r, int rounds) {
    std::cout << std::setprecision(12)
        << "{\"mode\":\"" << (replay.dense ? "projected" : "moe_only") << "\""
        << ",\"rounds\":" << rounds << ",\"tokens\":512,\"layer_calls\":" << r.calls
        << ",\"c_l1\":" << replay.capacity << ",\"c_l2\":" << replay.cache.l2.capacity
        << ",\"l1_hits\":" << r.l1 << ",\"l2_hits\":" << r.l2 << ",\"l3_nvme_reads\":" << r.l3
        << ",\"nvme_mib_per_tok\":" << r.l3 * Row / MiB / 512
        << ",\"h2d_bytes\":" << (r.l2 + r.l3) * Row << ",\"d2h_bytes\":" << r.demotions * Row
        << ",\"nvme_ms\":" << r.disk << ",\"h2d_ms\":" << r.upload
        << ",\"w4a16_ms\":" << r.moe << ",\"attn_cublas_ms\":" << r.attn
        << ",\"lm_head_ms\":" << r.head << ",\"total_ms\":" << r.total
        << ",\"tok_s\":" << 512000. / r.total << ",\"p95_ms\":" << r.p95
        << ",\"vram_mib\":" << replay.mem.bytes / MiB << "}\n";
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 6, "Usage: travai_poc trace.bin rounds l1 l2 moe_only|projected");
    int rounds = std::stoi(argv[2]), a = std::stoi(argv[3]), b = std::stoi(argv[4]);
    bool full = std::string(argv[5]) == "projected";
    require(full || std::string(argv[5]) == "moe_only", "Invalid measurement");
    require((rounds == 0 || rounds == 2 || rounds == 4) &&
            ((a == 320 && (b == 0 || b == 256)) || (a == N && b == 0)), "Invalid arm");
    Trace trace(argv[1], rounds);
    Replay replay(trace, LR"(C:\Users\kunho\TravAI_NVMe\olmoe_int4_packed.bin)", a, b, rounds, full);
    Stats r = replay.run();
    print(replay, r, rounds);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Phase 20E: " << e.what() << '\n';
    return 1;
}
