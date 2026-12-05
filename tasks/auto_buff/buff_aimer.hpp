// ============================================================================
// buff_aimer.hpp —— 打符瞄准
//
// 和 auto_aim::Aimer 的职责相同（目标 → 云台指令），但打符有两件特殊的事：
//
// 1) **要预测更远的未来**。符是匀速圆周运动，子弹飞过去要几十毫秒，
//    所以要在「子弹到达时刻」的位置打，而不是当前位置。
//    predict_time_ 就是这个补偿量，再加上实际检测延迟。
//
// 2) **要处理「换扇叶」**。打符不是打一个固定目标：前 3 秒打当前亮的扇叶，
//    之后它熄灭、下一片亮起，云台要转过去。转动过程中开火会打空，
//    所以这里有一整套 switch_fanblade_ 逻辑——见 .cpp 的说明。
//
// 两个入口：
//   aim()      输出 io::Command（两个角度，走 CAN）
//   mpc_aim()  输出 auto_aim::Plan（带速度和加速度前馈，走串口 + MPC）
// 也就是说打符同时支持 CAN 和串口两条通路，比自瞄那边只有 Aimer 更完整。
// ============================================================================

#ifndef AUTO_BUFF__AIMER_HPP
#define AUTO_BUFF__AIMER_HPP

#include <yaml-cpp/yaml.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <vector>

#include "../auto_aim/planner/planner.hpp"
#include "buff_target.hpp"
#include "buff_type.hpp"
#include "io/command.hpp"
#include "io/gimbal/gimbal.hpp"

namespace auto_buff
{
class Aimer
{
public:
  Aimer(const std::string & config_path);

  // to_now = true：用「实际检测延迟 + 预测时间」补偿（更准，依赖时间戳可信）
  // to_now = false：固定按 0.1s 延迟补偿（假设链路固定 100ms，兜底用）
  io::Command aim(
    Target & target, std::chrono::steady_clock::time_point & timestamp, double bullet_speed,
    bool to_now = true);

  // MPC 版：除了角度还算速度和加速度。
  // 需要传入 io::GimbalState（云台实测状态）——这是和 aim() 最大的区别，
  // 因为算加速度必须知道当前实际角速度。
  auto_aim::Plan mpc_aim(
    Target & target, std::chrono::steady_clock::time_point & timestamp, io::GimbalState gs,
    bool to_now = true);

  // ⚠️ 两个 public 临时字段：
  //   angle —— 在 get_send_angle 里被赋值为 target.ekf_x()[5]（旋转相位），
  //            但**从未被外部使用**，且未初始化
  //   t_gap —— 声明时给了 0，但从未被赋值或使用
  // 应该是调试时临时开放成 public 的，规范做法是放回 private。
  double angle;      ///
  double t_gap = 0;  ///

private:
  // ★ 这个成员**从不被使用**——所有方法都操作传入的 target 参数。
  //   类里白白多了一个 SmallTarget 对象（含 EKF 状态、5 个扇叶槽位）。
  //   属于「设计改了但成员没删」的残留。
  SmallTarget target_;
  double yaw_offset_;
  double pitch_offset_;

  // 两次开火之间的最小间隔（秒）。打符不是连发——弹丸要等摩擦轮恢复转速，
  // 而且有效窗口只有几秒，间隔太短会把弹打空。
  double fire_gap_time_;
  // 「提前多少秒瞄准」。它和子弹飞行时间、检测延迟一起构成总预测时长。
  // 注意它和 yaml 里的 high/low_speed_delay_time 是**两套不同的补偿参数**，
  // 自瞄用后者、打符用这个。
  double predict_time_;

  // 「连续几次角度突变」的计数。超过 4 次就强制接管（见 .cpp）。
  int mistake_count_ = 0;
  // ⚠️ 没有初始化！默认构造时是栈上的随机值。
  //    好在第一次执行到判断分支时就会被赋值，实际不会读到垃圾。
  bool switch_fanblade_;

  // 上一次输出的角度，用来判断「这次是不是换扇叶了」。
  // 初始化为 0 意味着第一帧一定会被判为「变化了」（除非目标恰好在 0°）。
  double last_yaw_ = 0;
  double last_pitch_ = 0;

  // for mpc
  // 标记「刚进 MPC 模式」，第一帧要把速度和加速度清零，避免突跳。
  bool first_in_aimer_ = true;

  // 上一次开火的时刻，用于 fire_gap_time_ 的间隔控制。
  // 构造函数里初始化为 now()，所以启动后第一次开火也要等一个完整间隔。
  std::chrono::steady_clock::time_point last_fire_t_;

  // 核心：目标 → (yaw, pitch)。返回 false 表示弹道无解或迭代不收敛。
  bool get_send_angle(
    auto_buff::Target & target, const double predict_time, const double bullet_speed,
    const bool to_now, double & yaw, double & pitch);
};
}  // namespace auto_buff
#endif  // AUTO_AIM__AIMER_HPP
