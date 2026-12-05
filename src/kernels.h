#pragma once

void matmul(float* out, const float* x, const float* w, int n, int d);
void rmsnorm(float* out, const float* x, const float* weight, int size);
void softmax(float* x, int size);
void rope(float* x, int head_size, int pos);
void silu(float* x, int size);