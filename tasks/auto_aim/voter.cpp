// =============================================================================
// voter.cpp —— 投票器的实现，全部是数组下标运算，没有算法
//
// 【注意一个隐患】index() 里把枚举值直接当整数用（`color * ... + name * ...`），
//   这依赖三个枚举都从 0 开始连续编号。armor.hpp 里目前确实如此，
//   但如果以后有人往 Color / ArmorName 中间插入一个枚举值，这张表就会错位
//   （不会崩，只会统计错，属于难查的静默错误）。
//   更稳的写法是 std::map<std::tuple<...>, size_t>，代价是每次 vote 一次哈希。
// =============================================================================

#include "voter.hpp"

namespace auto_aim
{

// count_ 的尺寸 = 颜色数 × 兵种数 × 大小数 = 2 × 9 × 2 = 36
Voter::Voter() : count_(COLORS.size() * ARMOR_NAMES.size() * ARMOR_TYPES.size(), 0) {}

void Voter::vote(const Color color, const ArmorName name, const ArmorType type)
{
  count_[index(color, name, type)] += 1;
}

std::size_t Voter::count(const Color color, const ArmorName name, const ArmorType type)
{
  return count_[index(color, name, type)];
}

// 行优先展开：等价于三维数组 count_[color][name][type]
std::size_t Voter::index(const Color color, const ArmorName name, const ArmorType type) const
{
  return color * (ARMOR_NAMES.size() * ARMOR_TYPES.size()) + name * ARMOR_TYPES.size() + type;
}
}  // namespace auto_aim
