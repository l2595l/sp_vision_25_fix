// =============================================================================
// shooter.hpp —— 开火决策器
// =============================================================================
// 【它在链路里的位置】
//   只被 mt_standard 用到（通过 CommandGener 线程调用）。
//   standard（单线程版）里 Shooter 对象虽然构造了，但**从来没有调用 shoot()**，
//   而 Aimer 返回的 command.shoot 恒为 false —— 也就是说单线程版只跟不开火。
//   这是读两个 main 时最容易忽略的差别。
//
// 【它解决的问题】
//   云台"对准了"不等于"现在可以打"。三个障碍：
//     ① 目标刚跳变（装甲板切换），这一帧的角度还没稳定
//     ② 云台还在转，指令已发出但机构还没到位，此时开火必然偏
//     ③ 瞄准点本身无效（Aimer 那一步就没解出来）
//   只有三条都排除了才允许开火。
// =============================================================================

#ifndef AUTO_AIM__SHOOTER_HPP
#define AUTO_AIM__SHOOTER_HPP

#include <string>

#include "io/command.hpp"
#include "tasks/auto_aim/aimer.hpp"

namespace auto_aim
{
class Shooter
{
public:
  Shooter(const std::string & config_path);

  // 返回 true 表示"这一帧可以开火"
  //   command    ：Aimer 刚算出来的目标角度
  //   aimer      ：为了读 debug_aim_point.valid（瞄准点是否有效）
  //   targets    ：为了读出目标距离，决定用哪一档容差
  //   gimbal_pos ：云台当前姿态（ypr 欧拉角），[0] 是 yaw
  bool shoot(
    const io::Command & command, const auto_aim::Aimer & aimer,
    const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos);

private:
  // 【注意】名字叫 last_command_，但它每帧都会被更新（不管开没开火），
  // 所以它的真实含义是"上一帧的指令"，不是"上一次开火时的指令"。
  io::Command last_command_;
  double judge_distance_;     // 远近分界（米）
  double first_tolerance_;    // 近距离容差（弧度，配置里写的是度）
  double second_tolerance_;   // 远距离容差（弧度）
  bool auto_fire_;            // 总开关；false 时只瞄不打
};
}  // namespace auto_aim

#endif  // AUTO_AIM__SHOOTER_HPP
