#include "model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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