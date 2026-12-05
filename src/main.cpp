#include "model.h"

#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: infer <model.bin>\n";
        return 1;
    }

    Model model(argv[1]);
    const Config& c = model.config;
    std::cout << "dim " << c.dim << ", hidden " << c.hidden_dim
              << ", layers " << c.n_layers << ", heads " << c.n_heads
              << ", kv_heads " << c.n_kv_heads << ", vocab " << c.vocab_size
              << ", seq_len " << c.seq_len << '\n';
    std::cout << "file: " << model.file_size << " bytes, layout matches\n";

    std::cout << "first 5 embedding values:";
    for (int i = 0; i < 5; i++) std::cout << ' ' << model.weights.token_embedding[i];
    std::cout << '\n';
    return 0;
}