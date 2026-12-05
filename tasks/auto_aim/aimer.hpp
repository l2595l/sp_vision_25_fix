#ifndef AUTO_AIM__AIMER_HPP
#define AUTO_AIM__AIMER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <list>

#include "io/cboard.hpp"
#include "io/command.hpp"
#include "target.hpp"

// =============================================================================
// aimer.hpp —— 从"目标状态"到"云台指令"的最后一步
//
// 【职责】三件事，按顺序：
//   1. 选板：一个目标有 3~4 块装甲板，打哪一块？（choose_aim_point）
//   2. 预测：把状态外推到"子弹飞到目标所需时间之后"（飞行时间迭代）
//   3. 解算：由世界坐标 + 云台姿态反解出 yaw/pitch（含弹道下坠补偿）
//
// 【为什么需要"飞行时间迭代"】
//   要算命中点，需要知道子弹飞多久；而飞行时间取决于距离；距离又取决于打哪块板；
//   打哪块板又取决于预测到哪个时刻。互为前提，只能迭代（3~4 次即收敛）。
//
// 【两种 aim 重载】
//   不带 ShootMode：目标预测到"现在"。给单线程 standard 用（它不开火）。
//   带 ShootMode ：按 yaml 的 high/low_speed_delay_time 额外补偿延迟。
//                  给 mt_standard（真正的比赛程序）用。
// =============================================================================

namespace auto_aim
{

// Aimer 对外暴露的"最终瞄准点"，用于可视化调试（画一个十字在瞄的位置上）
struct AimPoint
{
  bool valid;             // 本次是否成功选出瞄准点
  Eigen::Vector4d xyza;   // (x, y, z, yaw) —— 世界系坐标 + 该装甲板朝向
};

class Aimer
{
public:
  AimPoint debug_aim_point;   // 调试用：最近一次的瞄准点（draw 时读）
  explicit Aimer(const std::string & config_path);

  // 输入一串目标（通常只有一个），输出一条云台指令。
  //   to_now = true 时才做"预测到当前时刻"的外推；调试时传 false 可看原始状态
  io::Command aim(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    bool to_now = true);

  io::Command aim(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    io::ShootMode shoot_mode, bool to_now = true);

private:
  double yaw_offset_;                         // 机械安装误差补偿（手调常数）
  std::optional<double> left_yaw_offset_, right_yaw_offset_;  // 左右偏转的非对称补偿（可选）
  double pitch_offset_;                       // pitch 方向的安装误差
  double comming_angle_;                      // 小陀螺"迎面转来"时提前量（度）
  double leaving_angle_;                      // 小陀螺"背向转去"时提前量
  double lock_id_ = -1;                       // 锁定的装甲板编号（-1 = 未锁定）
  double high_speed_delay_time_;              // 高速旋转时的额外延迟补偿（秒）
  double low_speed_delay_time_;               // 低速时的额外延迟补偿（秒）
  double decision_speed_;                     // 高低速分界（rad/s）

  // 选板策略：综合"朝向、距离、是否在转、优先级"决定打哪一块
  AimPoint choose_aim_point(const Target & target);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__AIMER_HPP