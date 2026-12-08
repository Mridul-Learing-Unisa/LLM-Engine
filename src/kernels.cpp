#include "kernels.h"

#include <cmath>

void matmul_rows(float* out, const float* x, const float* w, int n, int row_begin, int row_end) {
    for (int i = row_begin; i < row_end; i++) {
        const float* row = w + static_cast<long>(i) * n;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            s0 += row[j + 0] * x[j + 0];
            s1 += row[j + 1] * x[j + 1];
            s2 += row[j + 2] * x[j + 2];
            s3 += row[j + 3] * x[j + 3];
            s4 += row[j + 4] * x[j + 4];
            s5 += row[j + 5] * x[j + 5];
            s6 += row[j + 6] * x[j + 6];
            s7 += row[j + 7] * x[j + 7];
        }
        float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        for (; j < n; j++) sum += row[j] * x[j];
        out[i] = sum;
    }
}

void matmul(float* out, const float* x, const float* w, int n, int d) {
    matmul_rows(out, x, w, n, 0, d);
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