// =============================================================================
// shooter.cpp —— 开火判断：目标稳了、云台到位了、瞄准点有效，才允许开火
// =============================================================================
// 【调用者】只有 multithread/commandgener.cpp 会调它。
//   standard（单线程）不调 Shooter，aimer 返回的 shoot 恒为 false，
//   所以想验证开火逻辑必须跑 mt_standard。
// =============================================================================

#include "shooter.hpp"

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
// 构造：读四个参数。last_command_ 初始化为"全 0、不控制"，避免第一帧拿去比较时是垃圾值
Shooter::Shooter(const std::string & config_path) : last_command_{false, false, 0, 0}
{
  auto yaml = YAML::LoadFile(config_path);
  // 配置里写的是角度，这里统一转成弧度（57.3 = 180/π 的近似）
  first_tolerance_ = yaml["first_tolerance"].as<double>() / 57.3;    // degree to rad
  second_tolerance_ = yaml["second_tolerance"].as<double>() / 57.3;  // degree to rad
  judge_distance_ = yaml["judge_distance"].as<double>();             // 远近分界，单位米
  auto_fire_ = yaml["auto_fire"].as<bool>();                         // false = 只瞄不打
}

// 返回 true 表示这一帧允许开火
bool Shooter::shoot(
  const io::Command & command, const auto_aim::Aimer & aimer,
  const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos)
{
  // 前置条件：得在控制模式、得有目标、得允许自动开火
  if (!command.control || targets.empty() || !auto_fire_) return false;

  // 用目标的平面坐标反算水平距离，决定用近距离还是远距离容差
  // 远距离弹道更长、误差放大更厉害，所以容差给得更严（second 通常比 first 小）
  auto target_x = targets.front().ekf_x()[0];
  auto target_y = targets.front().ekf_x()[2];
  auto tolerance = std::sqrt(tools::square(target_x) + tools::square(target_y)) > judge_distance_
                     ? second_tolerance_
                     : first_tolerance_;
  // tools::logger()->debug("d(command.yaw) is {:.4f}", std::abs(last_command_.yaw - command.yaw));

  // ---- 三个条件同时满足才开火 ----
  // ① 与上一帧指令相比，yaw 的变化小于 2 倍容差
  //    含义：目标角度是稳定的，不是刚发生装甲板跳变的那一瞬间。
  //    用 2 倍容差是放宽的写法——只要不是"剧烈跳变"就算稳。
  // ② 云台当前 yaw 与上一帧指令相差小于 1 倍容差
  //    含义：云台已经基本转到位了。指令发出去到机构真正到达之间有延迟，
  //    这个条件就是在等这个延迟。
  //    【可讨论处】这里比的是 gimbal_pos 与 **上一帧** 的 command，
  //    注释里原作者的批注也是"应该减去上一次 command 的 yaw 值"。
  //    语义上有点绕：等于是用"云台是否追上了上一帧的目标"来近似"是否追上本帧"，
  //    在两个目标切换的瞬间可能会误判。
  // ③ Aimer 认为瞄准点有效（Aimer 解不出弹道时会把它置 false）
  if (
    std::abs(last_command_.yaw - command.yaw) < tolerance * 2 &&  //此时认为command突变不应该射击
    std::abs(gimbal_pos[0] - last_command_.yaw) < tolerance &&    //应该减去上一次command的yaw值
    aimer.debug_aim_point.valid) {
    last_command_ = command;  // 更新"上一帧指令"
    return true;
  }

  // 不满足条件也要更新，保证下一帧比较的基准是"最近一次指令"而不是"最近一次开火"
  last_command_ = command;
  return false;
}

}  // namespace auto_aim
