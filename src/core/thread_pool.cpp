#include "aether/core/thread_pool.hpp"

#include <algorithm>

namespace aether {

ThreadPool::ThreadPool(size_t num_threads)
    : ThreadPool(num_threads, [](std::function<void()> run) {
        return std::thread(std::move(run));
      }) {}

ThreadPool::ThreadPool(size_t num_threads, const Spawn& spawn) {
  if (num_threads == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    num_threads_ = hw > 0 ? static_cast<size_t>(hw) : 1;
  } else {
    num_threads_ = num_threads;
  }

  if (num_threads_ > 1) {
    // Spawn (num_threads_ - 1) workers; the caller participates as well.
    workers_.reserve(num_threads_ - 1);
    try {
      for (size_t i = 0; i < num_threads_ - 1; ++i)
        workers_.push_back(spawn([this] { worker_loop(); }));
    } catch (...) {
      shutdown();
      throw;
    }
  }
}

ThreadPool::~ThreadPool() { shutdown(); }

void ThreadPool::shutdown() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    ++epoch_;
  }
  cv_work_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

void ThreadPool::worker_loop() {
  uint64_t seen_epoch = 0;
  for (;;) {
    TaskState* task = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_work_.wait(lock, [&] { return stop_ || epoch_ != seen_epoch; });
      if (stop_) return;
      seen_epoch = epoch_;
      task = current_task_;
    }

    if (task != nullptr) {
      for (;;) {
        const size_t start = task->next_idx.fetch_add(task->chunk_size, std::memory_order_relaxed);
        if (start >= task->total) break;
        const size_t end = std::min(start + task->chunk_size, task->total);
        (*task->fn)(start, end);
      }
      if (task->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mutex_);
        cv_done_.notify_one();
      }
    }
  }
}

void ThreadPool::parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn,
                              size_t min_chunk) {
  if (total == 0) return;
  if (num_threads_ <= 1 || total <= min_chunk) {
    fn(0, total);
    return;
  }

  const size_t desired_chunks = num_threads_ * 4;
  const size_t chunk = std::max(min_chunk, (total + desired_chunks - 1) / desired_chunks);
  if (chunk >= total) {
    fn(0, total);
    return;
  }

  TaskState task;
  task.fn = &fn;
  task.total = total;
  task.chunk_size = chunk;
  task.next_idx.store(0, std::memory_order_relaxed);
  task.active_workers.store(workers_.size(), std::memory_order_relaxed);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    current_task_ = &task;
    ++epoch_;
  }
  cv_work_.notify_all();

  // Caller also executes chunks.
  for (;;) {
    const size_t start = task.next_idx.fetch_add(task.chunk_size, std::memory_order_relaxed);
    if (start >= task.total) break;
    const size_t end = std::min(start + task.chunk_size, task.total);
    fn(start, end);
  }

  {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&] { return task.active_workers.load(std::memory_order_acquire) == 0; });
    current_task_ = nullptr;
  }
}

}  // namespace aether
