#include "thread_pool.h"

#include <algorithm>

ThreadPool::ThreadPool(int n_threads) : n_threads_(n_threads < 1 ? 1 : n_threads) {
    for (int i = 1; i < n_threads_; i++) {
        workers_.emplace_back(&ThreadPool::worker_loop, this);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run_chunks() {
    while (true) {
        const int begin = next_.fetch_add(job_chunk_, std::memory_order_relaxed);
        if (begin >= job_n_) break;
        (*job_)(begin, std::min(begin + job_chunk_, job_n_));
    }
}

void ThreadPool::parallel_for(int n, const std::function<void(int, int)>& fn, int chunk) {
    if (n_threads_ == 1 || n <= chunk) {
        fn(0, n);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = &fn;
        job_n_ = n;
        job_chunk_ = chunk < 1 ? 1 : chunk;
        next_.store(0, std::memory_order_relaxed);
        pending_ = n_threads_ - 1;
        generation_++;
    }
    start_cv_.notify_all();

    run_chunks();

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    job_ = nullptr;
}

void ThreadPool::worker_loop() {
    long seen = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
        }

        run_chunks();

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--pending_ == 0) done_cv_.notify_one();
        }
    }
}