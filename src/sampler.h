#pragma once
#include <cstdint>
#include <utility>
#include <vector>

class Sampler {
public:
    Sampler(int vocab_size, float temperature, float top_p, uint64_t seed);
    int sample(float* logits);

private:
    static int argmax(const float* v, int n);
    float random_float();

    int vocab_size_;
    float temperature_;
    float top_p_;
    uint64_t state_;
    std::vector<std::pair<float, int>> candidates_;
};