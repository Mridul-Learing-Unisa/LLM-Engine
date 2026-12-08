#include "kernels.h"
#include "thread_pool.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_pass = 0, g_fail = 0;

static void check(const char* name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name);
    (ok ? g_pass : g_fail)++;
}

static bool close(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

static bool matmul_ok(int n, int d, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w(static_cast<size_t>(n) * d), x(n), got(d);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng);
    matmul(got.data(), x.data(), w.data(), n, d);
    for (int i = 0; i < d; i++) {
        double want = 0;
        for (int j = 0; j < n; j++) want += static_cast<double>(w[static_cast<size_t>(i) * n + j]) * x[j];
        if (std::fabs(got[i] - want) > 1e-3) return false;
    }
    return true;
}

int main() {
    std::mt19937 rng(1234);
    check("matmul 1x1", matmul_ok(1, 1, rng));
    check("matmul 17x33", matmul_ok(17, 33, rng));
    check("matmul 288x768", matmul_ok(288, 768, rng));

    {
        float x[4] = {1, 2, 3, 4}, w[4] = {1, 1, 1, 2}, out[4];
        rmsnorm(out, x, w, 4);
        const float inv = 1.0f / std::sqrt(7.5f + 1e-5f);
        check("rmsnorm", close(out[0], inv) && close(out[1], 2 * inv) &&
                         close(out[2], 3 * inv) && close(out[3], 8 * inv));
    }
    {
        float x[3] = {1, 2, 3};
        softmax(x, 3);
        const float s = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
        check("softmax values", close(x[0], std::exp(1.0f) / s) && close(x[2], std::exp(3.0f) / s));
    }
    {
        float x[2] = {1000.0f, 1001.0f};
        softmax(x, 2);
        check("softmax large inputs", std::isfinite(x[0]) && close(x[0] + x[1], 1.0f));
    }
    {
        float x[4] = {0.1f, -0.2f, 0.3f, 0.4f};
        rope(x, 4, 0);
        check("rope pos 0 unchanged", close(x[0], 0.1f) && close(x[1], -0.2f) && close(x[3], 0.4f));
    }
    {
        float x[2] = {1.0f, 0.5f};
        rope(x, 2, 1);
        const float c = std::cos(1.0f), s = std::sin(1.0f);
        check("rope rotation", close(x[0], c - 0.5f * s) && close(x[1], s + 0.5f * c));
    }
    {
        float x[3] = {0.0f, 1.0f, -1.0f};
        silu(x, 3);
        check("silu", close(x[0], 0.0f) && close(x[1], 0.7310586f) && close(x[2], -0.2689414f));
    }
    {
        ThreadPool pool(4);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const int n = 2048, d = 1000;
        std::vector<float> w(static_cast<size_t>(n) * d), x(n), a(d), b(d);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x) v = dist(rng);
        matmul(a.data(), x.data(), w.data(), n, d);
        pool.parallel_for(d, [&](int begin, int end) {
            matmul_rows(b.data(), x.data(), w.data(), n, begin, end);
        });
        check("threaded matmul matches exactly", a == b);
    }

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}