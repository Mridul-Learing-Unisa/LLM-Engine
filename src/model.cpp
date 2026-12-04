#include "model.h"

#include <cstdlib>
#include <fstream>
#include <iostream>

Config read_config(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "error: cannot open " << path << '\n';
        std::exit(1);
    }

    int32_t header[7];
    file.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!file) {
        std::cerr << "error: file too small to be a model\n";
        std::exit(1);
    }

    Config c;
    c.dim = header[0];
    c.hidden_dim = header[1];
    c.n_layers = header[2];
    c.n_heads = header[3];
    c.n_kv_heads = header[4];
    c.shared_classifier = header[5] > 0;
    c.vocab_size = std::abs(header[5]);
    c.seq_len = header[6];
    return c;
}