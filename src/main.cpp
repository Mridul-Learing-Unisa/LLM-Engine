#include "model.h"
#include "tokenizer.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static int argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: infer <model.bin> [prompt] [steps]\n";
        return 1;
    }
    const std::string prompt = argc > 2 ? argv[2] : "Once upon a time";
    int steps = argc > 3 ? std::atoi(argv[3]) : 200;

    Model model(argv[1]);
    const Config& c = model.config;
    if (steps <= 0 || steps > c.seq_len) steps = c.seq_len;

    Tokenizer tokenizer("models/tokenizer.bin", c.vocab_size);
    RunState state(c);

    const std::vector<int> prompt_tokens = tokenizer.encode(prompt, true);
    std::cerr << "prompt tokens:";
    for (int t : prompt_tokens) std::cerr << ' ' << t;
    std::cerr << "\n\n";

    int token = prompt_tokens[0];
    int count = 0;
    const auto start = std::chrono::steady_clock::now();

    for (int pos = 0; pos < steps; pos++) {
        const float* logits = model.forward(state, token, pos);
        int next;
        if (pos + 1 < static_cast<int>(prompt_tokens.size())) {
            next = prompt_tokens[pos + 1];
        } else {
            next = argmax(logits, c.vocab_size);
        }
        if (next == Tokenizer::kBos || next == Tokenizer::kEos) break;

        std::cout << tokenizer.decode(token, next) << std::flush;
        token = next;
        count++;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cerr << "\n\n[" << count / secs << " tokens/sec]\n";
    return 0;
}