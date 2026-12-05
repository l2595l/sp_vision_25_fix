// =============================================================================
// dm_test.cpp —— 达妙 IMU 串口读数测试（对应 io/dm_imu，全项目唯一使用者）
//
// 【用途】把 DM_IMU 读到的姿态转成欧拉角打印出来，验证：
//   ① /dev/ttyACM0 能不能打开（打不开会 exit(0)，注意退出码是"成功"）
//   ② 协议解析对不对（转动模块时三个角应该连续变化）
//   ③ 零漂有多大（静止放着看数值是否缓慢增长）
//
// ⚠️ 这个驱动在正式链路里没有被使用（比赛用的 IMU 数据来自下位机 CAN）。
// =============================================================================

#include <chrono>
#include <thread>

#include "io/dm_imu/dm_imu.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

int main()
{
  tools::Exiter exiter;
  io::DM_IMU imu;

  while (!exiter.exit()) {
    auto timestamp = std::chrono::steady_clock::now();

    std::this_thread::sleep_for(1ms);

    Eigen::Quaterniond q = imu.imu_at(timestamp);

    Eigen::Vector3d eulers = tools::eulers(q, 2, 1, 0) * 57.3;
    tools::logger()->info("z{:.2f} y{:.2f} x{:.2f} degree", eulers[0], eulers[1], eulers[2]);
  }

  return 0;
}