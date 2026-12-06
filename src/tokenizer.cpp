#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

Tokenizer::Tokenizer(const std::string& path, int vocab_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "error: cannot open " << path << '\n';
        std::exit(1);
    }

    int32_t max_len = 0;
    file.read(reinterpret_cast<char*>(&max_len), sizeof(max_len));

    vocab_.resize(vocab_size);
    scores_.resize(vocab_size);
    for (int i = 0; i < vocab_size; i++) {
        int32_t len = 0;
        file.read(reinterpret_cast<char*>(&scores_[i]), sizeof(float));
        file.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (!file || len < 0 || len > 1024) {
            std::cerr << "error: tokenizer file is malformed\n";
            std::exit(1);
        }
        vocab_[i].resize(len);
        file.read(vocab_[i].data(), len);
        lookup_.emplace(vocab_[i], i);
    }
    if (!file) {
        std::cerr << "error: tokenizer file ended early\n";
        std::exit(1);
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> tokens;
    if (add_bos) tokens.push_back(kBos);
    if (text.empty()) return tokens;

    const std::string input = " " + text;
    size_t i = 0;
    while (i < input.size()) {
        size_t len = 1;
        while (i + len < input.size() && len < 4 &&
               (static_cast<unsigned char>(input[i + len]) & 0xC0) == 0x80) {
            len++;
        }
        const std::string ch = input.substr(i, len);
        auto it = lookup_.find(ch);
        if (it != lookup_.end()) {
            tokens.push_back(it->second);
        } else {
            for (unsigned char b : ch) tokens.push_back(static_cast<int>(b) + 3);
        }
        i += len;
    }

    const size_t start = add_bos ? 1 : 0;
    while (true) {
        float best_score = -1e10f;
        int best_id = -1;
        size_t best_idx = 0;
        for (size_t j = start; j + 1 < tokens.size(); j++) {
            auto it = lookup_.find(vocab_[tokens[j]] + vocab_[tokens[j + 1]]);
            if (it != lookup_.end() && scores_[it->second] > best_score) {
                best_score = scores_[it->second];
                best_id = it->second;
                best_idx = j;
            }
        }
        if (best_id == -1) break;
        tokens[best_idx] = best_id;
        tokens.erase(tokens.begin() + static_cast<long>(best_idx) + 1);
    }
    return tokens;
}

std::string Tokenizer::decode(int prev, int token) const {
    std::string piece = vocab_[token];
    if (prev == kBos && !piece.empty() && piece[0] == ' ') piece.erase(0, 1);

    unsigned int byte = 0;
    if (piece.size() == 6 && std::sscanf(piece.c_str(), "<0x%02X>", &byte) == 1) {
        return std::string(1, static_cast<char>(byte));
    }
    return piece;
}