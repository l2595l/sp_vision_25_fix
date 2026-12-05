// =============================================================================
// hikrobot.hpp —— 海康 MVS 工业相机驱动（比赛主力相机）
//
// 【两个线程】
//   capture_thread_ : 死循环 MV_CC_GetImageBuffer → 转 BGR → 打时间戳 → 入队
//   daemon_thread_  : 每 100ms 检查一次"帧是否还在流动"，卡住就 reset_usb + 重连
//
// 【read() 的实现方式】
//   从 queue_（深度 1）里 pop 最新帧。深度 1 意味着**永远拿最新帧**，
//   不排队、不积压——采集快于消费时直接覆盖旧帧，这正是自瞄想要的"低延迟优先"。
//
// ⚠️ 时间戳取的是"主机从 SDK 缓冲区取出该帧的时刻"，不是曝光时刻。
//    这带来十几到几十毫秒的随机偏差，是整条时间轴最大的系统性误差来源。
//    准确做法是用 MV_FRAME_OUT.stFrameInfo.nDevTimeStampHigh/Low（设备时钟）
//    配合一次标定换算到主机时钟。详见 hikrobot.cpp 里 capture 循环的注释。
//
// 【handle_ 是 void*】
//   为了不在头文件里暴露 MvCameraControl.h 的类型，代价是每处都要强转。
//   好处是上层 io/camera.hpp 完全不依赖海康 SDK。
// =============================================================================

#ifndef IO__HIKROBOT_HPP
#define IO__HIKROBOT_HPP

#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "MvCameraControl.h"
#include "io/camera.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
class HikRobot : public CameraBase
{
public:
  // exposure_ms : 曝光时间（毫秒），越大越亮但运动模糊越重
  // gain        : 模拟增益，噪点随增益上升
  // vid_pid     : "2bdf:0001" 形式的 USB 设备标识，多相机时用于区分
  HikRobot(double exposure_ms, double gain, const std::string & vid_pid);
  ~HikRobot() override;

  // 取一帧（阻塞直到有新帧）+ 该帧的时间戳
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override;

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_us_;   // 注意：构造参数是 ms，这里存的是 us（×1000）
  double gain_;

  std::thread daemon_thread_;        // 看门狗：检测掉线并重连
  std::atomic<bool> daemon_quit_;

  void * handle_;                    // MV_CC_DEVICE_INFO handle（void* 避免暴露 SDK 类型）
  std::thread capture_thread_;       // 采集线程
  std::atomic<bool> capturing_;      // 当前是否处于采集状态（守护线程读它决定是否重连）
  std::atomic<bool> capture_quit_;   // 采集线程退出标志
  tools::ThreadSafeQueue<CameraData> queue_;   // 深度 1：只保留最新帧

  int vid_, pid_;                    // 从 vid_pid 字符串解析出来的数值

  void capture_start();              // 打开流 + 启动采集线程
  void capture_stop();               // 停流 + 关线程（注意：三处 early return 会漏 StopGrabbing）
  void set_float_value(const std::string & name, double value);        // 通用属性设置
  void set_enum_value(const std::string & name, unsigned int value);
  void set_vid_pid(const std::string & vid_pid);                       // 解析 "2bdf:0001"
  void reset_usb() const;            // 用 libusb 做软复位（VID/PID 解析有 bug，见 .cpp）
};

}  // namespace io

#endif  // IO__HIKROBOT_HPP