#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

run() {
    local label=$1 model=$2 prompt=$3 steps=$4 threads=$5
    echo "== $label"
    for i in 1 2 3; do
        ./build/infer "$model" "$prompt" "$steps" 0 "$threads" 2>&1 >/dev/null | grep "tokens/sec"
    done
}

run "TinyLlama 1.1B, 1 thread"   models/tinyllama.bin "The capital of France is" 128 1
run "TinyLlama 1.1B, 8 threads"  models/tinyllama.bin "The capital of France is" 128 8
run "TinyLlama 1.1B, 12 threads" models/tinyllama.bin "The capital of France is" 128 12
run "stories15M, 1 thread"       models/stories15M.bin "Once upon a time" 200 1
run "stories15M, 12 threads"     models/stories15M.bin "Once upon a time" 200 12