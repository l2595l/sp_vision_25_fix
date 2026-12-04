// ============================================================================
// mt_detector.hpp —— 多线程检测器（mt_standard 实际使用的检测入口）
//
// 和单线程的 YOLOV5::detect() 的区别只在**线程边界画在哪里**：
//
//   YOLOV5::detect()         预处理 → 推理 → 解码 → NMS    全在一个函数里，同步
//   MultiThreadDetector      push(): 预处理 + start_async
//                            pop() : wait + 解码 + NMS
//
// 也就是说「推理」被拆成了两半，中间隔着一个队列。
// 生产者（采集线程）只管把图缩放到 640×640 并提交异步推理；
// 消费者（跟踪线程）等推理完，再解码。
//
// 这样做的收益：CPU 在等 GPU/加速器推理的时候，可以去处理上一个队列元素的后处理，
// 两段流水重叠。理论上单帧延迟不变，但吞吐能提升 30~50%。
// ============================================================================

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

  // 由采集线程调用：缩放 + 提交异步推理 + 入队
  void push(cv::Mat img, std::chrono::steady_clock::time_point t);

  // 由跟踪线程调用：出队 + 等待推理 + 解码 + NMS
  // 返回 <装甲板列表, 时间戳>。时间戳原样透传，是图像曝光/出队的时刻。
  std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> pop();  //暂时不支持yolov8

  // 同 pop()，但额外把原图也返回，用于调试显示。
  std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point> debug_pop();

private:
  ov::Core core_;
  // ★ 注意这里有一份独立编译的模型，和 yolo_ 内部的那份是**两个对象**。
  // yolo_ 里的 compiled_model_ 只用于同步 detect()，本类根本不会调它，
  // 但构造函数还是老老实实编译了一遍 → 启动时多花几百毫秒、多占几百 MB。
  //
  // 正确做法：让 YOLOV5 暴露一个 compiled_model() getter，本类复用那一份；
  // 或者反过来，把模型所有权收到本类，YOLOV5 退化成纯后处理器。
  ov::CompiledModel compiled_model_;
  std::string device_;
  // yolo_ 在这里的角色**只是后处理器**（调 postprocess），不参与推理。
  // 但仍然完整构造了一遍（读配置、建预处理管线、编译模型），纯属浪费。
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
  //
  // 为什么深度是 3：流水线只需要「1 个在算 + 1 个在等 + 1 个缓冲」。
  // 再深就只会增加延迟（相机 130fps，3 帧 = 23ms，已经能吸收大部分抖动）。
  tools::ThreadSafeQueue<Frame, true> queue_{
    3, [] { tools::logger()->debug("[MultiThreadDetector] queue is full, drop oldest!"); }};
};

}  // namespace multithread

}  // namespace auto_aim

#endif  // AUTO_AIM__MT_DETECTOR_HPP
