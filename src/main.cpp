#include "model.h"

#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: infer <model.bin>\n";
        return 1;
    }

    Config c = read_config(argv[1]);
    std::cout << "dim:        " << c.dim << '\n'
              << "hidden_dim: " << c.hidden_dim << '\n'
              << "n_layers:   " << c.n_layers << '\n'
              << "n_heads:    " << c.n_heads << '\n'
              << "n_kv_heads: " << c.n_kv_heads << '\n'
              << "vocab_size: " << c.vocab_size << '\n'
              << "seq_len:    " << c.seq_len << '\n';
    return 0;
}