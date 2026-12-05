// =============================================================================
// usbcamera.hpp —— 普通 UVC 摄像头驱动（哨兵的后视/侧视相机、调试用）
//
// 【和 hikrobot/mindvision 的关系】
//   那两个是工业相机（厂商 SDK、硬件触发、精确曝光）。这个是普通 USB 摄像头，
//   走 Linux 的 V4L2（/dev/videoN），OpenCV 的 cv::VideoCapture 就能开。
//   所以它**不是 CameraBase 的子类**——因为它多了一个按名字区分左右相机的需求，
//   接口对不上（见下）。
//
// 【为什么有 device_name = "left" / "right"】
//   两个一模一样的 USB 摄像头插在同一台机器上，V4L2 无法区分谁是左谁是右
//   （拔插顺序变了 /dev/video0 和 video2 就可能互换）。
//   作者的解决办法很土但有效：读 CAP_PROP_SHARPNESS 的返回值，
//   值为 2 → left，值为 3 → right。这依赖两个摄像头出厂固件里锐度默认值不同。
//   ⚠️ 换一批同型号摄像头就可能失效，届时左右画面会互换（哨兵会"看到反方向的目标"）。
//
// 【队列深度 1】
//   queue_(1) + ThreadSafeQueue 默认"满时丢新帧"——注意这里和 mt_detector 的处理
//   相反。因为 USB 相机帧率固定（60~120fps），丢哪一帧差别不大，而阻塞采集线程
//   会让 V4L2 缓冲区溢出、延迟暴涨，所以宁可丢。
// =============================================================================

#ifndef IO__USBCamera_HPP
#define IO__USBCamera_HPP

#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>

#include "tools/thread_safe_queue.hpp"

namespace io
{
class USBCamera
{
public:
  // open_name : "video0"（不带 /dev/ 前缀，内部会拼）
  // config_path : 需要 image_width/height、usb_exposure/frame_rate/gamma/gain
  USBCamera(const std::string & open_name, const std::string & config_path);
  ~USBCamera();

  // ⚠️ 这个重载**当前没有任何调用点**（历史遗留）。
  //    它直接锁 cap_mutex_ 并从 cap_ 读图，会和采集线程抢同一个 VideoCapture，
  //    而且返回的是成员 img_ 的浅拷贝（下一次 read 会覆盖同一块内存）。
  //    如果要恢复使用，请改成从 queue_ 取帧，不要直接读 cap_。
  cv::Mat read();

  // 推荐使用的版本：从队列取"最新一帧 + 时间戳"（阻塞直到有帧）
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);

  std::string device_name;   // "left" / "right"，由 open() 根据锐度判定

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  std::mutex cap_mutex_;                 // 保护 cap_（采集线程与 read()/close() 共用）
  cv::VideoCapture cap_;
  cv::Mat img_;                          // 仅旧版 read() 使用
  std::string open_name_;                // "video0"
  int usb_exposure_, usb_frame_rate_, sharpness_;
  int open_count_;                       // 尝试打开的次数（>20 就放弃）
  double image_width_, image_height_;
  int usb_gamma_, usb_gain_;
  bool quit_, ok_;                       // ok_ = 采集线程正在正常出图
  std::thread capture_thread_;
  std::thread daemon_thread_;            // 看门狗：ok_ 变 false 就重开
  tools::ThreadSafeQueue<CameraData> queue_;   // 深度 1

  void try_open();   // open() 的异常包装 + 计数
  void open();       // 真正打开：设置分辨率/曝光/gamma/gain，然后起采集线程
  void close();      // release()
};

}  // namespace io

#endif
