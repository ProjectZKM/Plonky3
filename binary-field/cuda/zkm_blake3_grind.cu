// CUDA grinding for Plonky3's Blake3 BinaryChallenger over GF(2^128).
// Adapted from ProjectZKM/Plonky3 be1c6f92, binary-field/cuda/zkm_blake3_grind.cu.
// A candidate hashes the pending transcript followed by its LE u64 index and eight zero bytes.
// The last digest byte is the least significant byte of the grinding check.
//
// Build: nvcc -O3 -arch=sm_120 -Xcompiler -fPIC -shared -o libzkmgrind.so zkm_blake3_grind.cu

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define HD __host__ __device__ __forceinline__

static const uint32_t H_IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
__constant__ uint32_t D_IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

enum { CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8 };
enum { BLOCK_LEN = 64, CHUNK_LEN = 1024, MAX_STACK = 54 };

HD uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

HD void g(uint32_t *s, int a, int b, int c, int d, uint32_t x, uint32_t y) {
    s[a] = s[a] + s[b] + x; s[d] = rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];     s[b] = rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + y; s[d] = rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];     s[b] = rotr(s[b] ^ s[c], 7);
}

HD void round_fn(uint32_t *s, const uint32_t *m) {
    g(s, 0, 4, 8, 12, m[0], m[1]);   g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);  g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);  g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15]);
}

HD void permute(uint32_t *m) {
    const int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    uint32_t t[16];
    for (int i = 0; i < 16; i++) t[i] = m[P[i]];
    for (int i = 0; i < 16; i++) m[i] = t[i];
}

// The full 16-word compression output; `out[0..8]` is the chaining value.
HD void compress(const uint32_t *cv, const uint32_t *block, uint64_t counter, uint32_t block_len,
                 uint32_t flags, const uint32_t *iv, uint32_t *out) {
    uint32_t s[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                      iv[0], iv[1], iv[2], iv[3], (uint32_t)counter, (uint32_t)(counter >> 32),
                      block_len, flags};
    uint32_t m[16];
    for (int i = 0; i < 16; i++) m[i] = block[i];
    for (int r = 0; r < 7; r++) {
        round_fn(s, m);
        if (r < 6) permute(m);
    }
    for (int i = 0; i < 8; i++) { out[i] = s[i] ^ s[i + 8]; out[i + 8] = s[i + 8] ^ cv[i]; }
}

HD void bytes_to_words(const uint8_t *b, uint32_t *w) {
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)b[4 * i] | ((uint32_t)b[4 * i + 1] << 8) | ((uint32_t)b[4 * i + 2] << 16) |
               ((uint32_t)b[4 * i + 3] << 24);
}

// The pending transcript's BLAKE3 state; the host leaves room in the buffered block.
struct State {
    uint32_t cv[8];              // the current chunk's chaining value
    uint64_t chunk_counter;
    uint8_t block[BLOCK_LEN];    // buffered bytes of the current block
    uint32_t block_len;          // < 64
    uint32_t blocks_compressed;  // in the current chunk
    uint32_t stack_len;
    uint32_t stack[MAX_STACK][8];
};

// --- host: absorb the pending bytes exactly as the blake3 crate does ---
static void host_parent_cv(const uint32_t *l, const uint32_t *r, uint32_t *cv) {
    uint32_t block[16], out[16];
    for (int i = 0; i < 8; i++) { block[i] = l[i]; block[i + 8] = r[i]; }
    compress(H_IV, block, 0, BLOCK_LEN, PARENT, H_IV, out);
    for (int i = 0; i < 8; i++) cv[i] = out[i];
}

static uint32_t chunk_len(const State &s) { return BLOCK_LEN * s.blocks_compressed + s.block_len; }

static void chunk_compress_block(State &s) {  // compress a full buffered block (not the last)
    uint32_t w[16], out[16];
    bytes_to_words(s.block, w);
    uint32_t flags = s.blocks_compressed == 0 ? CHUNK_START : 0;
    compress(s.cv, w, s.chunk_counter, BLOCK_LEN, flags, H_IV, out);
    for (int i = 0; i < 8; i++) s.cv[i] = out[i];
    s.blocks_compressed++;
    memset(s.block, 0, BLOCK_LEN);
    s.block_len = 0;
}

static void chunk_cv(const State &s, uint32_t *cv) {  // the finished chunk's chaining value
    uint32_t w[16], out[16];
    bytes_to_words(s.block, w);
    uint32_t flags = (s.blocks_compressed == 0 ? CHUNK_START : 0) | CHUNK_END;
    compress(s.cv, w, s.chunk_counter, s.block_len, flags, H_IV, out);
    for (int i = 0; i < 8; i++) cv[i] = out[i];
}

static void push_chunk(State &s) {  // the lazy chunk boundary of blake3's Hasher::update
    uint32_t cv[8];
    chunk_cv(s, cv);
    uint64_t total = s.chunk_counter + 1;
    while ((total & 1) == 0) {
        s.stack_len--;
        host_parent_cv(s.stack[s.stack_len], cv, cv);
        total >>= 1;
    }
    for (int i = 0; i < 8; i++) s.stack[s.stack_len][i] = cv[i];
    s.stack_len++;
    for (int i = 0; i < 8; i++) s.cv[i] = H_IV[i];
    s.chunk_counter++;
    s.blocks_compressed = 0;
    s.block_len = 0;
    memset(s.block, 0, BLOCK_LEN);
}

static void host_update(State &s, const uint8_t *in, size_t len) {
    while (len > 0) {
        if (chunk_len(s) == CHUNK_LEN) push_chunk(s);
        if (s.block_len == BLOCK_LEN) chunk_compress_block(s);
        size_t want = BLOCK_LEN - s.block_len;
        size_t room = CHUNK_LEN - chunk_len(s);
        size_t take = want < len ? want : len;
        if (take > room) take = room;
        memcpy(s.block + s.block_len, in, take);
        s.block_len += (uint32_t)take;
        in += take;
        len -= take;
    }
}

// Compress a parent from two chaining values. The output may alias either value.
HD void parent_output(const uint32_t *left, const uint32_t *right, const uint32_t *iv,
                      bool root, uint32_t *out) {
    uint32_t block[16];
    for (int i = 0; i < 8; i++) {
        block[i] = left[i];
        block[i + 8] = right[i];
    }
    compress(iv, block, 0, BLOCK_LEN, PARENT | (root ? ROOT : 0), iv, out);
}

// Finish a candidate against the prepared state, including a possible chunk crossing.
HD void finish(const State &st, const uint8_t *cand, const uint32_t *iv, uint8_t *digest) {
    uint8_t block[BLOCK_LEN];
    for (int i = 0; i < BLOCK_LEN; i++) block[i] = st.block[i];
    uint32_t cv[8];
    for (int i = 0; i < 8; i++) cv[i] = st.cv[i];
    uint32_t blen = st.block_len, bcomp = st.blocks_compressed;
    uint64_t counter = st.chunk_counter;
    uint32_t words[16], out[16], preceding[8];
    int stack_top = static_cast<int>(st.stack_len) - 1;
    int next = 0;

    const bool crosses_chunk = bcomp == CHUNK_LEN / BLOCK_LEN - 1 && blen + 16 > BLOCK_LEN;
    if (crosses_chunk) {
        while (blen < BLOCK_LEN) block[blen++] = cand[next++];
        bytes_to_words(block, words);
        compress(cv, words, counter, BLOCK_LEN, CHUNK_END, iv, out);
        uint64_t completed = ++counter;
        while ((completed & 1) == 0) {
            parent_output(st.stack[stack_top--], out, iv, false, out);
            completed >>= 1;
        }
        for (int i = 0; i < 8; i++) {
            preceding[i] = out[i];
            cv[i] = iv[i];
        }
        for (int i = 0; i < BLOCK_LEN; i++) block[i] = 0;
        blen = 0;
        bcomp = 0;
    }

    while (next < 16) {
        if (blen == BLOCK_LEN) {
            bytes_to_words(block, words);
            compress(cv, words, counter, BLOCK_LEN, bcomp == 0 ? CHUNK_START : 0, iv, out);
            for (int i = 0; i < 8; i++) cv[i] = out[i];
            bcomp++;
            for (int i = 0; i < BLOCK_LEN; i++) block[i] = 0;
            blen = 0;
        }
        block[blen++] = cand[next++];
    }
    bytes_to_words(block, words);
    uint32_t flags = (bcomp == 0 ? CHUNK_START : 0) | CHUNK_END;
    if (!crosses_chunk && stack_top < 0) flags |= ROOT;
    compress(cv, words, counter, blen, flags, iv, out);
    if (crosses_chunk) parent_output(preceding, out, iv, stack_top < 0, out);
    for (; stack_top >= 0; stack_top--) {
        parent_output(st.stack[stack_top], out, iv, stack_top == 0, out);
    }
    for (int i = 0; i < 8; i++) {
        digest[4 * i] = static_cast<uint8_t>(out[i]);
        digest[4 * i + 1] = static_cast<uint8_t>(out[i] >> 8);
        digest[4 * i + 2] = static_cast<uint8_t>(out[i] >> 16);
        digest[4 * i + 3] = static_cast<uint8_t>(out[i] >> 24);
    }
}

HD bool passes(const uint8_t *digest, uint32_t bits) {
    uint64_t word = 0;
    for (int i = 0; i < 8; i++) word |= static_cast<uint64_t>(digest[31 - i]) << (8 * i);
    return (word & ((1ull << bits) - 1)) == 0;
}

constexpr unsigned THREADS = 256;
constexpr unsigned PER_THREAD = 64;
constexpr auto NO_WITNESS = ~0ull;
__constant__ State D_STATE;

// Each thread scans an ascending slice and contributes only its first witness.
__global__ void grind_kernel(uint64_t start, uint64_t count, uint32_t bits,
                             unsigned long long *found) {
    const uint64_t base = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * PER_THREAD;
    uint8_t candidate[16] = {}, digest[32];
    for (uint64_t offset = base; offset < count && offset < base + PER_THREAD; offset++) {
        const uint64_t index = start + offset;
        for (int i = 0; i < 8; i++) candidate[i] = static_cast<uint8_t>(index >> (8 * i));
        finish(D_STATE, candidate, D_IV, digest);
        if (passes(digest, bits)) {
            atomicMin(found, static_cast<unsigned long long>(index));
            return;
        }
    }
}

// Search [0, candidates) across the given CUDA devices; return zero with its minimum witness.
// Callers serialize searches because each device has a single constant transcript state.
extern "C" int zkm_blake3_grind_min(const uint8_t *pending, size_t pending_len, uint32_t bits,
                                   uint64_t candidates, const int32_t *devices, size_t device_count,
                                   uint64_t *witness) {
    if (device_count == 0 || bits == 0 || bits > 56 || candidates == 0) return -1;
    State state{};
    std::memcpy(state.cv, H_IV, sizeof H_IV);
    host_update(state, pending, pending_len);
    if (chunk_len(state) == CHUNK_LEN) push_chunk(state);
    if (state.block_len == BLOCK_LEN) chunk_compress_block(state);

    const uint64_t window = 1ull << std::min(bits, 30u);
    std::mutex mutex;
    uint64_t next = 0;
    uint64_t best = candidates;
    int error = 0;

    auto worker = [&](int device) {
        unsigned long long *result = nullptr;
        cudaError_t status = cudaSetDevice(device);
        if (status == cudaSuccess) status = cudaMemcpyToSymbol(D_STATE, &state, sizeof state);
        if (status == cudaSuccess) status = cudaMalloc(&result, sizeof *result);
        while (status == cudaSuccess) {
            uint64_t start, count;
            {
                std::lock_guard<std::mutex> guard(mutex);
                if (error != 0 || next >= best) break;
                start = next;
                count = std::min(window, best - start);
                next += count;
            }
            status = cudaMemset(result, 0xff, sizeof *result);
            if (status != cudaSuccess) break;
            const unsigned blocks = (count + THREADS * PER_THREAD - 1) / (THREADS * PER_THREAD);
            grind_kernel<<<blocks, THREADS>>>(start, count, bits, result);
            status = cudaGetLastError();
            if (status != cudaSuccess) break;
            unsigned long long found = NO_WITNESS;
            status = cudaMemcpy(&found, result, sizeof found, cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) break;
            if (found != NO_WITNESS) {
                std::lock_guard<std::mutex> guard(mutex);
                best = std::min(best, static_cast<uint64_t>(found));
            }
        }
        if (result != nullptr) cudaFree(result);
        if (status != cudaSuccess) {
            std::lock_guard<std::mutex> guard(mutex);
            if (error == 0) error = status;
        }
    };

    std::vector<std::thread> workers;
    try {
        workers.reserve(device_count);
        for (size_t i = 0; i < device_count; i++) workers.emplace_back(worker, devices[i]);
    } catch (...) {
        std::lock_guard<std::mutex> guard(mutex);
        error = -3;
    }
    // All assigned windows below best must finish before we return it.
    for (auto &thread : workers) thread.join();
    if (error != 0) return error;
    if (best == candidates) return -2;
    *witness = best;
    return 0;
}
