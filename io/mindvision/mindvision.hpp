// ============================================================================
// mindvision.hpp —— 迈德威视相机驱动声明
//
// 继承自 CameraBase（见 camera.hpp），和 HikRobot 是同一层、可互换的两个实现。
// 上层（standard.cpp 等）完全不知道底下是哪家相机——切换只改 yaml 的 camera_name。
//
// 成员结构对照 hikrobot.hpp 看会更清楚：两者一一对应，只是 SDK 句柄类型不同
// （这里是 CameraHandle，海康是 void* handle_）。
// ============================================================================

#ifndef IO__MINDVISION_HPP
#define IO__MINDVISION_HPP

#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "CameraApi.h"
#include "io/camera.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
class MindVision : public CameraBase
{
public:
  // 参数和 HikRobot 不同：第二个是 gamma（对比度），海康那边是 gain（亮度）。
  // 所以两个相机的 yaml 配置不能直接互换——换成迈德威视必须补 gamma 键，
  // 换成海康必须补 gain 键，否则 tools::read 会抛 YAML::BadConversion。
  MindVision(double exposure_ms, double gamma, const std::string & vid_pid);
  ~MindVision() override;
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override;

private:
  struct CameraData
  {
    cv::Mat img;
    // 注意这里存的是「主机拿到 buffer 的时刻」，不是曝光时刻。
    // 这个偏差会一路传到 Solver，是整条时间轴的第一步误差。
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_ms_, gamma_;
  CameraHandle handle_;
  // height_/width_ 从相机能力集的**最大值**取，所以不可配置（永远是满分辨率）。
  // 注意声明顺序是 height 在前、width 在后，而 cv::Mat 的构造函数是 (rows, cols)，
  // 所以 open() 里写 cv::Mat(height_, width_, ...) 是对的，别按「宽高」的直觉改。
  int height_, width_;
  // quit_/ok_ 都是普通 bool，被多个线程读写。严格说是数据竞争，
  // 但单字节读写不会撕裂，实际安全。（改成 std::atomic<bool> 更规范）
  bool quit_, ok_;
  std::thread capture_thread_;
  std::thread daemon_thread_;
  // 深度 1：只保留最新帧，旧帧由 push 时的「队列满丢新帧」策略丢弃。
  // 对实时视觉这是正确的取舍——宁可丢帧也不要延迟。
  tools::ThreadSafeQueue<CameraData> queue_;
  // vid/pid 只给 reset_usb() 用（libusb 软复位）。解析成 -1 表示无效，此时静默跳过复位。
  int vid_, pid_;

  void open();
  void try_open();
  void close();
  void set_vid_pid(const std::string & vid_pid);
  // const 方法：不修改对象状态，只借用 vid_/pid_ 去操作 USB 设备
  void reset_usb() const;
};

}  // namespace io

#endif  // IO__MINDVISION_HPP
