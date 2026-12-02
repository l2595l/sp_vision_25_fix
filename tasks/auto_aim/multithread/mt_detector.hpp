#ifndef AUTO_AIM__MT_DETECTOR_HPP
#define AUTO_AIM__MT_DETECTOR_HPP

#include <chrono>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <tuple>

#include "tasks/auto_aim/yolos/yolov5.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace auto_aim
{
namespace multithread
{

class MultiThreadDetector
{
public:
  MultiThreadDetector(const std::string & config_path, bool debug = false);

  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> pop();  //暂时不支持yolov8

  std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point> debug_pop();

private:
  ov::Core core_;
  ov::CompiledModel compiled_model_;
  std::string device_;
  YOLO yolo_;

  // 队列元素：<原图, 时间戳, 推理请求, 预处理后的输入图>
  // 【为什么要带上输入图】ov::Tensor 包装外部内存时不接管所有权。原来 input
  // 是 push() 的局部变量，start_async() 一返回它就被析构，而推理线程可能还在
  // 读那块内存 → use-after-free（症状：偶发检测框错位/漏检，极难复现）。
  // 把 input 一起放进队列，它的生命周期就覆盖了整个异步推理过程。
  using Frame =
    std::tuple<cv::Mat, std::chrono::steady_clock::time_point, ov::InferRequest, cv::Mat>;
  // 模板第二个参数 true = 队列满时丢弃最旧的帧（原来的行为是丢新帧，
  // 会导致延迟一路堆到 16 帧）；深度同时从 16 降到 3。
  tools::ThreadSafeQueue<Frame, true> queue_{
    3, [] { tools::logger()->debug("[MultiThreadDetector] queue is full, drop oldest!"); }};
};

}  // namespace multithread

}  // namespace auto_aim

#endif  // AUTO_AIM__MT_DETECTOR_HPP