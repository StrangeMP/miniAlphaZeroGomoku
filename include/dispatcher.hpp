#pragma once
#include "network.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

class InferenceDispatcher {
public:
  using InputRequest = Network::InputUnit_T;
  using OutputResult = Network::ResultType;

  static InferenceDispatcher &getInstance();

  void start();
  void stop();

  std::future<Network::ResultPtr> collect(const Network::BinaryInputUnit_T &binary_input,
                                          const Network::GlobalInputUnit_T &global_input);

private:
  struct PendingRequest {
    Network::BinaryInputUnit_T binary_input;
    Network::GlobalInputUnit_T global_input;
    std::promise<Network::ResultPtr> promise;
  };

  InferenceDispatcher() = default;
  ~InferenceDispatcher();

  InferenceDispatcher(const InferenceDispatcher &) = delete;
  InferenceDispatcher &operator=(const InferenceDispatcher &) = delete;
  InferenceDispatcher(InferenceDispatcher &&) = delete;
  InferenceDispatcher &operator=(InferenceDispatcher &&) = delete;

  void workerLoop();
  static void fail_requests(std::deque<PendingRequest> &requests, const std::exception_ptr &error) noexcept;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<PendingRequest> pending_;

  bool running_ = false;
  bool shutting_down_ = false;
  std::exception_ptr failure_;

  std::unique_ptr<TensorRTRunner> runner_;
  std::thread worker_thread_;
};
