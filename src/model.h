#pragma once
#include <cstdint>
#include <string>

struct Config {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
    bool shared_classifier;
};

Config read_config(const std::string& path);