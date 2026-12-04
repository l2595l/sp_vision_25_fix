// ============================================================================
// camera.cpp —— 相机工厂
//
// 上层（standard.cpp / mt_standard.cpp）只认 io::Camera，不关心底下是海康还是
// 迈德威视。切换相机只需要改 yaml 里的 camera_name，一行代码都不用动。
//
// 这是整个项目里分层做得最干净的一处：io 对上层只暴露
//   read(img, t)      —— 取一帧
//   imu_at(t)         —— 取姿态
// 业务层完全不知道硬件差异。
// ============================================================================

#include "camera.hpp"

#include <stdexcept>

#include "hikrobot/hikrobot.hpp"
#include "mindvision/mindvision.hpp"
#include "tools/yaml.hpp"

namespace io
{
// ---------------------------------------------------------------------------
// 构造：按 camera_name 创建对应的驱动
//
// 注意两个驱动的参数**不一样**：
//   迈德威视：exposure_ms + gamma + vid_pid
//   海康    ：exposure_ms + gain  + vid_pid
//
// 这是因为两家 SDK 的调参模型不同：迈德威视用 gamma 调对比度，
// 海康用增益（Gain）调亮度。所以相机的 yaml 不能通用互换——
// 换成海康后必须补一个 gain 键，否则这里读 yaml["gain"] 会抛
// YAML::BadConversion（报错信息很难懂，只说类型转换失败）。
// ---------------------------------------------------------------------------
Camera::Camera(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  // tools::read 是模板函数，内部做 as<T>() 并带「键不存在时报友好错误」。
  auto camera_name = tools::read<std::string>(yaml, "camera_name");
  // 曝光时间，毫秒。两个驱动共用，但注意它对帧率的影响：
  //   曝光 3ms  → 理论上限 333fps
  //   曝光 10ms → 理论上限 100fps
  // 而海康驱动里是写死 MV_CC_SetFrameRate(handle_, 150)，
  // 如果曝光时间大于 6.7ms，实际帧率会达不到 150，但代码不会报警。
  auto exposure_ms = tools::read<double>(yaml, "exposure_ms");

  if (camera_name == "mindvision") {
    auto gamma = tools::read<double>(yaml, "gamma");
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");
    camera_ = std::make_unique<MindVision>(exposure_ms, gamma, vid_pid);
  }

  else if (camera_name == "hikrobot") {
    auto gain = tools::read<double>(yaml, "gain");
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");
    camera_ = std::make_unique<HikRobot>(exposure_ms, gain, vid_pid);
  }

  else {
    // 拼错相机名（"hik" / "HikRobot" / "hikvision"）都会走到这里。
    // 抛异常而不是给默认值，是对的——静默用错相机比直接崩掉更难查。
    throw std::runtime_error("Unknow camera_name: " + camera_name + "!");
  }
}

// ---------------------------------------------------------------------------
// read：纯转发，没有任何逻辑
//
// 注意这里**没有空指针检查**。看起来是个隐患，但实际上不可能触发：
// 构造函数要么成功创建 camera_，要么抛异常让对象根本没被构造出来。
// 所以能走到这行，camera_ 一定非空。
// ---------------------------------------------------------------------------
void Camera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  camera_->read(img, timestamp);
}

}  // namespace io
