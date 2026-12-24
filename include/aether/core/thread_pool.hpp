#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace aether {

class ThreadPool {
 public:
  explicit ThreadPool(size_t num_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  size_t num_threads() const { return num_threads_; }

  // Executes fn(begin, end) over [0, total) partitioned across worker threads.
  // Runs inline on the calling thread when num_threads_ <= 1 or total <= min_chunk.
  void parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn,
                    size_t min_chunk = 1);

 private:
  friend struct ThreadPoolTestAccess;
  using Spawn = std::function<std::thread(std::function<void()>)>;
  ThreadPool(size_t num_threads, const Spawn& spawn);
  void shutdown();
  struct TaskState {
    const std::function<void(size_t, size_t)>* fn = nullptr;
    size_t total = 0;
    size_t chunk_size = 1;
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> active_workers{0};
  };

  void worker_loop();

  size_t num_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  TaskState* current_task_ = nullptr;
  uint64_t epoch_ = 0;
  bool stop_ = false;
};

}  // namespace aether
