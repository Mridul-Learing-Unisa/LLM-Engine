#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Split [0, n) into chunks of `chunk` items. Every thread (the caller included)
    // repeatedly grabs the next chunk and runs fn(begin, end) on it, until none are left.
    void parallel_for(int n, const std::function<void(int, int)>& fn, int chunk = 16);
    int size() const { return n_threads_; }

private:
    void worker_loop();
    void run_chunks();

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    const std::function<void(int, int)>* job_ = nullptr;
    int job_n_ = 0;
    int job_chunk_ = 1;
    std::atomic<int> next_{0};
    long generation_ = 0;
    int pending_ = 0;
    bool stop_ = false;
};