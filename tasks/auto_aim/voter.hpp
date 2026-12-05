// =============================================================================
// voter.hpp —— 打符模块专用的"转向投票器"
//
// 【为什么需要它】
//   能量机关的圆盘转速会周期性变化（大符是正弦变化），而单帧检测无法判断
//   "圆盘此刻是顺时针还是逆时针"。把连续多帧的相位差累积起来投票，比单帧
//   差分稳定得多。buff_target.cpp 的 predict 依赖 voter.clockwise() 决定
//   A_ 矩阵里 roll 行的符号。
//
// 【实现】一个扁平的计数数组，下标 = color × (NAME × TYPE) + name × TYPE + type。
//   维度来自 armor.hpp 的 COLORS / ARMOR_NAMES / ARMOR_TYPES 三个 constexpr 数组。
//   注意：**只增不减，没有衰减窗口**——所以它统计的是"历史累计"而不是"最近趋势"，
//   长时间运行后新数据的影响力会被稀释。见 buff_target.cpp 的用法说明。
// =============================================================================

#ifndef AUTO_AIM__VOTER_HPP
#define AUTO_AIM__VOTER_HPP

#include <vector>

#include "armor.hpp"

namespace auto_aim
{

class Voter
{
public:
  Voter();

  // 给某个 (颜色, 兵种, 大小) 组合投一票
  void vote(const Color color, const ArmorName name, const ArmorType type);

  // 查询某个组合的累计票数
  std::size_t count(const Color color, const ArmorName name, const ArmorType type);

private:
  std::vector<std::size_t> count_;   // 扁平计数表，大小为 2×9×2=36

  // 把三元组映射成扁平下标（行优先展开）
  std::size_t index(const Color color, const ArmorName name, const ArmorType type) const;
};
}  // namespace auto_aim

#endif
