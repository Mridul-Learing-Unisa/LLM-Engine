#pragma once
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    static constexpr int kBos = 1;
    static constexpr int kEos = 2;

    Tokenizer(const std::string& path, int vocab_size);
    std::vector<int> encode(const std::string& text, bool add_bos) const;
    std::string decode(int prev, int token) const;

private:
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int> lookup_;
};