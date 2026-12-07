#include "sampler.h"

#include "kernels.h"

#include <algorithm>

Sampler::Sampler(int vocab_size, float temperature, float top_p, uint64_t seed)
    : vocab_size_(vocab_size), temperature_(temperature), top_p_(top_p),
      state_(seed == 0 ? 1 : seed) {
    candidates_.reserve(vocab_size);
}

int Sampler::argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

float Sampler::random_float() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return static_cast<float>((state_ * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

int Sampler::sample(float* logits) {
    if (temperature_ == 0.0f) return argmax(logits, vocab_size_);

    for (int i = 0; i < vocab_size_; i++) logits[i] /= temperature_;
    softmax(logits, vocab_size_);
    const float r = random_float();

    if (top_p_ <= 0.0f || top_p_ >= 1.0f) {
        float cdf = 0.0f;
        for (int i = 0; i < vocab_size_; i++) {
            cdf += logits[i];
            if (r < cdf) return i;
        }
        return vocab_size_ - 1;
    }

    candidates_.clear();
    const float cutoff = (1.0f - top_p_) / static_cast<float>(vocab_size_ - 1);
    for (int i = 0; i < vocab_size_; i++) {
        if (logits[i] >= cutoff) candidates_.push_back({logits[i], i});
    }
    if (candidates_.empty()) return argmax(logits, vocab_size_);
    std::sort(candidates_.begin(), candidates_.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float cumulative = 0.0f;
    size_t last = candidates_.size() - 1;
    for (size_t k = 0; k < candidates_.size(); k++) {
        cumulative += candidates_[k].first;
        if (cumulative > top_p_) {
            last = k;
            break;
        }
    }

    const float target = r * cumulative;
    float cdf = 0.0f;
    for (size_t k = 0; k <= last; k++) {
        cdf += candidates_[k].first;
        if (target < cdf) return candidates_[k].second;
    }
    return candidates_[last].second;
}