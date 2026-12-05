#include "kernels.h"

#include <cmath>

void matmul(float* out, const float* x, const float* w, int n, int d) {
    for (int i = 0; i < d; i++) {
        const float* row = w + static_cast<long>(i) * n;
        float sum = 0.0f;
        for (int j = 0; j < n; j++) {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
}

void rmsnorm(float* out, const float* x, const float* weight, int size) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) {
        sum_sq += x[i] * x[i];
    }
    const float scale = 1.0f / std::sqrt(sum_sq / size + 1e-5f);
    for (int i = 0; i < size; i++) {
        out[i] = weight[i] * (x[i] * scale);
    }
}

void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void rope(float* x, int head_size, int pos) {
    for (int i = 0; i < head_size / 2; i++) {
        const float freq = std::pow(10000.0f, -2.0f * i / head_size);
        const float angle = pos * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float a = x[2 * i];
        const float b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

void silu(float* x, int size) {
    for (int i = 0; i < size; i++) {
        x[i] = x[i] / (1.0f + std::exp(-x[i]));
    }
}