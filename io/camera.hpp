// =============================================================================
// camera.hpp —— 相机抽象接口（工厂 + 虚函数，业务层不关心用的是哪家相机）
//
// 【为什么要有这一层】
//   上层（standard.cpp / mt_standard.cpp）只写 `camera.read(img, t)`。
//   具体是海康、迈德威视、还是 USB 摄像头，由 yaml 的 camera_name 决定。
//   换相机只需要改配置，不动业务代码——这是这份代码分层做得最好的地方之一。
//
// 【read 的契约（重要）】
//   - img       : 输出 BGR 图（驱动内部完成 Bayer/RAW → BGR 的转换）
//   - timestamp : 输出**稳定时钟**的时间点。见 io/hikrobot/hikrobot.cpp 的说明：
//                 目前取的是"主机从 SDK 缓冲区取出该帧"的时刻，而非曝光时刻，
//                 这是整条时间轴上最大的系统性偏差来源。
//
// 【实现类清单】
//   io/hikrobot/hikrobot.cpp      —— 海康 MVS SDK（比赛主力）
//   io/mindvision/mindvision.cpp  —— 迈德威视 MVSDK
//   io/usbcamera/usbcamera.cpp    —— 普通 UVC 摄像头（哨兵的后视相机 / 调试）
// =============================================================================

#ifndef IO__CAMERA_HPP
#define IO__CAMERA_HPP

#include <chrono>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

namespace io
{
// 接口类：只有 read 一个纯虚函数
class CameraBase
{
public:
  virtual ~CameraBase() = default;
  virtual void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) = 0;
};

// 持有者：构造时按配置创建具体驱动，read 直接转发
class Camera
{
public:
  Camera(const std::string & config_path);
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);

private:
  std::unique_ptr<CameraBase> camera_;   // pImpl：头文件不暴露任何厂商 SDK
};

}  // namespace io

#endif  // IO__CAMERA_HPP
