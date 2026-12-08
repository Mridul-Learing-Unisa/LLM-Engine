#include "model.h"

#include "kernels.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

static void fail(const std::string& msg) {
    std::cerr << "error: " << msg << '\n';
    std::exit(1);
}

Model::Model(const std::string& path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) fail("cannot open " + path);

    struct stat st;
    if (fstat(fd_, &st) != 0) fail("cannot read size of " + path);
    file_size = static_cast<size_t>(st.st_size);
    if (file_size < 28) fail("file too small to be a model");

    data_ = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        fail("mmap failed");
    }

    int32_t header[7];
    std::memcpy(header, data_, sizeof(header));
    config.dim = header[0];
    config.hidden_dim = header[1];
    config.n_layers = header[2];
    config.n_heads = header[3];
    config.n_kv_heads = header[4];
    config.shared_classifier = header[5] > 0;
    config.vocab_size = std::abs(header[5]);
    config.seq_len = header[6];

    const size_t D = config.dim, H = config.hidden_dim, L = config.n_layers,
                 V = config.vocab_size, KV = config.kv_dim(),
                 S = config.seq_len, HS = config.head_size();

    const float* p = reinterpret_cast<const float*>(
        static_cast<const char*>(data_) + sizeof(header));
    auto take = [&p](size_t count) {
        const float* start = p;
        p += count;
        return start;
    };

    weights.token_embedding = take(V * D);
    weights.rms_att_weight = take(L * D);
    weights.wq = take(L * D * D);
    weights.wk = take(L * KV * D);
    weights.wv = take(L * KV * D);
    weights.wo = take(L * D * D);
    weights.rms_ffn_weight = take(L * D);
    weights.w1 = take(L * H * D);
    weights.w2 = take(L * D * H);
    weights.w3 = take(L * H * D);
    weights.rms_final_weight = take(D);
    take(S * HS / 2);
    take(S * HS / 2);
    weights.wcls = config.shared_classifier ? weights.token_embedding : take(V * D);

    const size_t expected = static_cast<size_t>(
        reinterpret_cast<const char*>(p) - static_cast<const char*>(data_));
    if (expected != file_size) {
        fail("size mismatch: layout needs " + std::to_string(expected) +
             " bytes, file has " + std::to_string(file_size));
    }
}

Model::~Model() {
    if (data_) munmap(data_, file_size);
    if (fd_ >= 0) close(fd_);
}

RunState::RunState(const Config& c)
    : x(c.dim), xb(c.dim), xb2(c.dim),
      hb(c.hidden_dim), hb2(c.hidden_dim), q(c.dim),
      att(static_cast<size_t>(c.n_heads) * c.seq_len),
      logits(c.vocab_size),
      key_cache(static_cast<size_t>(c.n_layers) * c.seq_len * c.kv_dim()),
      value_cache(static_cast<size_t>(c.n_layers) * c.seq_len * c.kv_dim()) {}

static void pmatmul(ThreadPool& pool, float* out, const float* x, const float* w, int n, int d) {
    constexpr long kParallelThreshold = 1L << 18;
    if (static_cast<long>(n) * d < kParallelThreshold) {
        matmul_rows(out, x, w, n, 0, d);
        return;
    }
    const int chunk = std::max(16, d / (pool.size() * 4));
    pool.parallel_for(d, [=](int begin, int end) { matmul_rows(out, x, w, n, begin, end); }, chunk);
    
}

float* Model::forward(RunState& s, int token, int pos, ThreadPool& pool) const {
    const Config& c = config;
    const Weights& w = weights;
    const int dim = c.dim;
    const int hidden = c.hidden_dim;
    const int kv_dim = c.kv_dim();
    const int head_size = c.head_size();
    const int kv_mul = c.n_heads / c.n_kv_heads;
    float* x = s.x.data();

    // 1. Look up this token's vector
    std::memcpy(x, w.token_embedding + static_cast<size_t>(token) * dim, dim * sizeof(float));

    for (int l = 0; l < c.n_layers; l++) {
        // 2. Attention
        rmsnorm(s.xb.data(), x, w.rms_att_weight + static_cast<size_t>(l) * dim, dim);

        const size_t layer_off = static_cast<size_t>(l) * c.seq_len * kv_dim;
        float* k = s.key_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;
        float* v = s.value_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;

        pmatmul(pool, s.q.data(), s.xb.data(), w.wq + static_cast<size_t>(l) * dim * dim, dim, dim);
        pmatmul(pool, k, s.xb.data(), w.wk + static_cast<size_t>(l) * kv_dim * dim, dim, kv_dim);
        pmatmul(pool, v, s.xb.data(), w.wv + static_cast<size_t>(l) * kv_dim * dim, dim, kv_dim);

        for (int h = 0; h < c.n_heads; h++) rope(s.q.data() + h * head_size, head_size, pos);
        for (int h = 0; h < c.n_kv_heads; h++) rope(k + h * head_size, head_size, pos);

        for (int h = 0; h < c.n_heads; h++) {
            const float* q = s.q.data() + h * head_size;
            float* att = s.att.data() + static_cast<size_t>(h) * c.seq_len;
            const int kv_h = h / kv_mul;

            for (int t = 0; t <= pos; t++) {
                const float* kt = s.key_cache.data() + layer_off +
                                  static_cast<size_t>(t) * kv_dim + kv_h * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * kt[i];
                att[t] = score / std::sqrt(static_cast<float>(head_size));
            }
            softmax(att, pos + 1);

            float* out = s.xb.data() + h * head_size;
            std::fill(out, out + head_size, 0.0f);
            for (int t = 0; t <= pos; t++) {
                const float* vt = s.value_cache.data() + layer_off +
                                  static_cast<size_t>(t) * kv_dim + kv_h * head_size;
                for (int i = 0; i < head_size; i++) out[i] += att[t] * vt[i];
            }
        }

        pmatmul(pool, s.xb2.data(), s.xb.data(), w.wo + static_cast<size_t>(l) * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s.xb2[i];

        // 3. MLP
        rmsnorm(s.xb.data(), x, w.rms_ffn_weight + static_cast<size_t>(l) * dim, dim);
        pmatmul(pool, s.hb.data(), s.xb.data(), w.w1 + static_cast<size_t>(l) * hidden * dim, dim, hidden);
        pmatmul(pool, s.hb2.data(), s.xb.data(), w.w3 + static_cast<size_t>(l) * hidden * dim, dim, hidden);
        silu(s.hb.data(), hidden);
        for (int i = 0; i < hidden; i++) s.hb[i] *= s.hb2[i];
        pmatmul(pool, s.xb.data(), s.hb.data(), w.w2 + static_cast<size_t>(l) * dim * hidden, hidden, dim);
        for (int i = 0; i < dim; i++) x[i] += s.xb[i];
    }

    // 4. Final norm, then a score for every token in the vocabulary
    rmsnorm(x, x, w.rms_final_weight, dim);
    pmatmul(pool, s.logits.data(), x, w.wcls, dim, c.vocab_size);
    return s.logits.data();
}