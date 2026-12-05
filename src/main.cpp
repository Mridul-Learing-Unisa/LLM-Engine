#include "model.h"

#include <iostream>

static int argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: infer <model.bin>\n";
        return 1;
    }

    Model model(argv[1]);
    RunState state(model.config);

    int token = 1;
    std::cout << "token ids:";
    for (int pos = 0; pos < 20; pos++) {
        const float* logits = model.forward(state, token, pos);
        token = argmax(logits, model.config.vocab_size);
        std::cout << ' ' << token;
    }
    std::cout << '\n';
    return 0;
}