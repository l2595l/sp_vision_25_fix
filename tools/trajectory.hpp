// =============================================================================
// trajectory.hpp —— 弹道解算（无空气阻力模型）
//
// 【输入】v0 初速、d 水平距离、h 高度差
// 【输出】pitch 仰角、fly_time 飞行时间、unsolvable 是否无解
//
// 【为什么可能无解】
//   给定初速，弹丸能打到的最远距离是有限的（45° 时最远）。目标太远或太高时
//   判别式 < 0，物理上打不到，只能返回失败让上层放弃。
//
// 【两个解怎么选】
//   同样的距离通常有两个仰角（高抛 / 平射）。这份代码取**飞行时间短**的那个
//   （平射），因为飞行时间短 → 预测误差小 → 对角度误差更不敏感。
//
// 完整推导见 tools/trajectory.cpp 的文件头注释。
// =============================================================================

#ifndef TOOLS__TRAJECTORY_HPP
#define TOOLS__TRAJECTORY_HPP

namespace tools
{
struct Trajectory
{
  bool unsolvable;    // 判别式 < 0（打不到）
  double fly_time;    // 飞行时间，秒
  double pitch;       // 抬头为正，弧度

  // 不考虑空气阻力
  // v0 子弹初速度大小，单位：m/s
  // d 目标水平距离，单位：m
  // h 目标竖直高度，单位：m
  Trajectory(const double v0, const double d, const double h);
};

}  // namespace tools

#endif  // TOOLS__TRAJECTORY_HPP
