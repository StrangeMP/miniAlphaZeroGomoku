#include "dispatcher.hpp"
#include "config.hpp"
#include "mcts_profiler.hpp"
#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

InferenceDispatcher &InferenceDispatcher::getInstance() {
  static InferenceDispatcher instance;
  return instance;
}

InferenceDispatcher::~InferenceDispatcher() { stop(); }

void InferenceDispatcher::start() {
  std::lock_guard lock(mutex_);
  if (running_) {
    return;
  }
  if (failure_) {
    std::rethrow_exception(failure_);
  }

  runner_ = std::make_unique<TensorRTRunner>();
  shutting_down_ = false;
  running_ = true;
  worker_thread_ = std::thread(&InferenceDispatcher::workerLoop, this);
}

void InferenceDispatcher::stop() {
  std::thread thread_to_join;
  {
    std::lock_guard lock(mutex_);
    if (!running_) {
      return;
    }
    shutting_down_ = true;
    thread_to_join = std::move(worker_thread_);
  }
  cv_.notify_all();

  if (thread_to_join.joinable()) {
    thread_to_join.join();
  }

  std::deque<PendingRequest> leftover;
  std::exception_ptr err;
  {
    std::lock_guard lock(mutex_);
    running_ = false;
    shutting_down_ = false;
    leftover.swap(pending_);
    err = failure_ ? failure_ : std::make_exception_ptr(std::runtime_error("Inference dispatcher stopped"));
    runner_.reset();
  }
  fail_requests(leftover, err);
}

std::future<Network::ResultPtr> InferenceDispatcher::collect(const Network::BinaryInputUnit_T &binary_input,
                                                             const Network::GlobalInputUnit_T &global_input) {
  std::future<Network::ResultPtr> future;
  bool should_notify = false;
  {
    std::lock_guard lock(mutex_);
    if (failure_) {
      std::rethrow_exception(failure_);
    }
    if (!running_ || shutting_down_) {
      throw std::runtime_error("Inference dispatcher is not accepting requests");
    }

    PendingRequest req{binary_input, global_input, std::promise<Network::ResultPtr>()};
    future = req.promise.get_future();
    pending_.push_back(std::move(req));

    // Wake worker on the first item (starts timeout window) or when a full batch is ready.
    should_notify = (pending_.size() == 1 || pending_.size() >= static_cast<size_t>(Config::MAX_BATCH_SIZE));
  }

  if (should_notify) {
    cv_.notify_one();
  }
  return future;
}

void InferenceDispatcher::fail_requests(std::deque<PendingRequest> &requests,
                                        const std::exception_ptr &error) noexcept {
  for (auto &req : requests) {
    try {
      req.promise.set_exception(error);
    } catch (const std::future_error &) {
    }
  }
  requests.clear();
}

void InferenceDispatcher::workerLoop() {
  MCTS_PROFILE_BATCH_WORKER_SCOPE();
  const auto timeout = std::chrono::milliseconds(Config::BATCH_TIMEOUT_MS);
  std::vector<PendingRequest> batch;
  batch.reserve(Config::MAX_BATCH_SIZE);

  while (true) {
    batch.clear();
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this] { return !pending_.empty() || shutting_down_ || failure_ != nullptr; });

      if (failure_) {
        std::deque<PendingRequest> leftover;
        leftover.swap(pending_);
        const auto err = failure_;
        lock.unlock();
        fail_requests(leftover, err);
        return;
      }

      if (pending_.empty() && shutting_down_) {
        return;
      }

      if (!shutting_down_ && pending_.size() < static_cast<size_t>(Config::MAX_BATCH_SIZE)) {
        cv_.wait_for(lock, timeout, [this] {
          return pending_.size() >= static_cast<size_t>(Config::MAX_BATCH_SIZE) || shutting_down_ ||
                 failure_ != nullptr;
        });

        if (failure_) {
          std::deque<PendingRequest> leftover;
          leftover.swap(pending_);
          const auto err = failure_;
          lock.unlock();
          fail_requests(leftover, err);
          return;
        }
      }

      const size_t count = std::min(pending_.size(), static_cast<size_t>(Config::MAX_BATCH_SIZE));
      for (size_t i = 0; i < count; ++i) {
        batch.push_back(std::move(pending_.front()));
        pending_.pop_front();
      }
    }

    if (batch.empty()) {
      continue;
    }

    try {
      const int batch_size = static_cast<int>(batch.size());
      MCTS_PROFILE_BATCH_RECORD(batch_size);
      auto *h_bin = runner_->binary_input_buffer();
      auto *h_glob = runner_->global_input_buffer();
      for (int i = 0; i < batch_size; ++i) {
        h_bin[i] = batch[i].binary_input;
        h_glob[i] = batch[i].global_input;
      }

      runner_->execute(batch_size);

      const auto *h_pol = runner_->policy_output_buffer();
      const auto *h_val = runner_->value_output_buffer();
      for (int i = 0; i < batch_size; ++i) {
        batch[i].promise.set_value(std::make_unique<Network::ResultType>(h_pol[i], h_val[i]));
      }
    } catch (...) {
      const auto err = std::current_exception();
      std::deque<PendingRequest> leftover;
      {
        std::lock_guard lock(mutex_);
        if (!failure_) {
          failure_ = err;
        }
        leftover.swap(pending_);
      }
      cv_.notify_all();

      for (auto &req : batch) {
        try {
          req.promise.set_exception(err);
        } catch (const std::future_error &) {
        }
      }
      fail_requests(leftover, err);
      return;
    }
  }
}
