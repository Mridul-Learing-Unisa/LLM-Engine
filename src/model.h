#pragma once
#include "thread_pool.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct Config {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
    bool shared_classifier;

    int head_size() const { return dim / n_heads; }
    int kv_dim() const { return dim * n_kv_heads / n_heads; }
};

struct Weights {
    const float* token_embedding;   // [vocab, dim]
    const float* rms_att_weight;    // [n_layers, dim]
    const float* wq;                // [n_layers, dim, dim]
    const float* wk;                // [n_layers, kv_dim, dim]
    const float* wv;                // [n_layers, kv_dim, dim]
    const float* wo;                // [n_layers, dim, dim]
    const float* rms_ffn_weight;    // [n_layers, dim]
    const float* w1;                // [n_layers, hidden_dim, dim]
    const float* w2;                // [n_layers, dim, hidden_dim]
    const float* w3;                // [n_layers, hidden_dim, dim]
    const float* rms_final_weight;  // [dim]
    const float* wcls;              // [vocab, dim]
};

struct RunState {
    std::vector<float> x;            // [dim]        the token's current vector
    std::vector<float> xb;           // [dim]        scratch
    std::vector<float> xb2;          // [dim]        scratch
    std::vector<float> hb;           // [hidden_dim] MLP scratch
    std::vector<float> hb2;          // [hidden_dim] MLP scratch
    std::vector<float> q;            // [dim]        query for this position
    std::vector<float> att;          // [n_heads, seq_len] attention scores
    std::vector<float> logits;       // [vocab]      final scores
    std::vector<float> key_cache;    // [n_layers, seq_len, kv_dim]
    std::vector<float> value_cache;  // [n_layers, seq_len, kv_dim]

    explicit RunState(const Config& c);
};

class Model {
public:
    explicit Model(const std::string& path);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    float* forward(RunState& s, int token, int pos, ThreadPool& pool) const;

    Config config{};
    Weights weights{};
    size_t file_size = 0;

private:
    int fd_ = -1;
    void* data_ = nullptr;
};