#include "model.h"
#include "sampler.h"
#include "thread_pool.h"
#include "tokenizer.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: infer <model.bin> [prompt] [steps] [temperature] [threads]\n";
        return 1;
    }
    const std::string prompt = argc > 2 ? argv[2] : "Once upon a time";
    int steps = argc > 3 ? std::atoi(argv[3]) : 200;
    const float temperature = argc > 4 ? std::strtof(argv[4], nullptr) : 0.0f;
    const int n_threads = argc > 5 ? std::atoi(argv[5])
                                   : static_cast<int>(std::thread::hardware_concurrency());

    Model model(argv[1]);
    const Config& c = model.config;
    if (steps <= 0 || steps > c.seq_len) steps = c.seq_len;

    Tokenizer tokenizer("models/tokenizer.bin", c.vocab_size);
    RunState state(c);
    ThreadPool pool(n_threads);
    Sampler sampler(c.vocab_size, temperature, 0.9f,
                    static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));

    const std::vector<int> prompt_tokens = tokenizer.encode(prompt, true);
    std::cerr << "threads: " << pool.size() << '\n';
    std::cerr << "prompt tokens:";
    for (int t : prompt_tokens) std::cerr << ' ' << t;
    std::cerr << "\n\n";

    int token = prompt_tokens[0];
    int ran = 0;
    auto start_time = std::chrono::steady_clock::now();

    for (int pos = 0; pos < steps; pos++) {
        if (pos == 1) start_time = std::chrono::steady_clock::now();

        float* logits = model.forward(state, token, pos, pool);
        ran++;

        int next;
        if (pos + 1 < static_cast<int>(prompt_tokens.size())) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sampler.sample(logits);
        }
        if (next == Tokenizer::kBos || next == Tokenizer::kEos) break;

        std::cout << tokenizer.decode(token, next) << std::flush;
        token = next;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    if (ran > 1) std::cerr << "\n\n[" << (ran - 1) / secs << " tokens/sec]\n";
    return 0;
}