// ============================================================================
// recorder.hpp —— 录制器（图像 + 姿态 + 时间戳）
//
// ★ 这是「无硬件回归测试」的关键组件，但**目前主程序里调用点都被注释掉了**
//   （standard.cpp / mt_standard.cpp 里那行 `// recorder.record(img, q, t);`）。
//
// 它录三样东西，正好是离线复现一帧所需的全部输入：
//   视频（MJPG 编码的 .avi）  —— 图像
//   文本文件                 —— 每帧一行：时间戳 + 四元数
//
// 有了这两个文件，就能在没有相机、没有下位机的情况下把
// Solver → Tracker → Aimer 整条链路重新跑一遍，并和当时的输出比对。
// 对拍「改了 yaw 搜索算法之后精度有没有下降」这类问题，这是唯一靠谱的办法。
//
// 设计上有一处容易忽略：**写盘在独立线程**（saving_thread_），
// 主线程只往队列里 push，所以不会因为磁盘慢而拖累 130fps 的主循环。
// ============================================================================

#ifndef TOOLS__RECORDER_HPP
#define TOOLS__RECORDER_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <thread>

#include "tools/thread_safe_queue.hpp"
namespace tools
{
class Recorder
{
public:
  // fps 默认 30：注意它既决定「多久录一帧」（限频），也决定输出视频的帧率。
  // 相机是 130fps，所以实际是每 4~5 帧录一帧——只用于回放观察，不是全量记录。
  // 想全量录，得把 fps 调到 130，那时磁盘压力会大很多（1080p MJPG 约 2~3 MB/帧）。
  Recorder(double fps = 30);
  ~Recorder();

  // 主线程调用。三个参数就是「离线复现所需的最小信息集」。
  // ⚠️ 注意 img 是按 const 引用传入，入队时**只做浅拷贝**（cv::Mat 的拷贝
  //    只是引用计数 +1）。如果调用方复用同一块 Mat 缓冲，录下来的会是
  //    后一帧覆盖过的内容。当前安全，因为相机驱动每次都产生新 Mat
  //    （hikrobot 里那次 cvtColor 的结果），但这是隐式依赖。
  void record(
    const cv::Mat & img, const Eigen::Quaterniond & q,
    const std::chrono::steady_clock::time_point & timestamp);

private:
  struct FrameData
  {
    cv::Mat img;
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };
  // init_ 是「VideoWriter 是否已建好」的标志。第一帧调用时才知道图像尺寸，
  // 所以 init() 只能在 record() 里延迟执行。
  bool init_;
  std::atomic<bool> stop_thread_;
  double fps_;
  std::string text_path_;
  std::string video_path_;
  std::ofstream text_writer_;
  cv::VideoWriter video_writer_;
  // start_time_ 用来把 steady_clock 的绝对时刻转成「从录制开始起算的秒数」，
  // 写进文本文件。last_time_ 用于 fps 限频。
  std::chrono::steady_clock::time_point start_time_;
  std::chrono::steady_clock::time_point last_time_;
  // 队列深度 1（见 .cpp 的构造）：编码跟不上就丢帧，保证不堆积。
  // 这个选择是对的——录制是辅助功能，绝不能因为它拖慢主链路。
  tools::ThreadSafeQueue<FrameData> queue_;
  std::thread saving_thread_;  // 负责保存帧数据的线程
  void init(const cv::Mat & img);
  void save_to_file();
};

}  // namespace tools

#endif  // TOOLS__RECORDER_HPP
