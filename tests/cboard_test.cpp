// =============================================================================
// cboard_test.cpp —— 只验证 CAN 通信（收 IMU 四元数 + 弹速）
//
// 【用途】上车前必做：确认
//   ① can0 起来了（ip link set can0 up type can bitrate 1000000）
//   ② 下位机在发（candump can0 能看到帧）
//   ③ 视觉端解析正确（打印出来的 yaw/pitch/roll 与实际转动一致）
// 不涉及相机、不涉及模型，所以它是排查"云台不跟"时最快的一步。
//
// 【用法】./build/cboard_test configs/standard3.yaml
// =============================================================================

#include "io/cboard.hpp"

#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                       | 输出命令行参数说明}"
  "{@config-path   | configs/standard.yaml | yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto config_path = cli.get<std::string>(0);

  tools::Exiter exiter;

  io::CBoard cboard(config_path);

  while (!exiter.exit()) {
    auto timestamp = std::chrono::steady_clock::now();

    std::this_thread::sleep_for(1ms);

    Eigen::Quaterniond q = cboard.imu_at(timestamp);

    Eigen::Vector3d eulers = tools::eulers(q, 2, 1, 0) * 57.3;
    tools::logger()->info("z{:.2f} y{:.2f} x{:.2f} degree", eulers[0], eulers[1], eulers[2]);
    tools::logger()->info("bullet speed {:.2f} m/s", cboard.bullet_speed);
  }

  return 0;
}