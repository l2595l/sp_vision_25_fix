// ============================================================================
// buff_type.hpp —— 能量机关的数据结构
//
// 打符（能量机关）和打装甲板的思维模型完全不同：
//   装甲板是「一堆独立目标」，逐个检测、逐个跟踪
//   能量机关是「一个整体」，5 个扇叶按 72° 均匀分布在一个旋转圆盘上，
//   只有目标扇叶亮着，其余要么灭着要么不亮
//
// 所以这里的核心不是「找到目标」，而是「把这一帧看到的若干扇叶，
// 组织成一个结构完整、旋转有序的圆盘」——见 PowerRune 的构造函数。
//
// 两个类：
//   FanBlade  单个扇叶（6 个关键点 + 相对角度 + 亮灭状态）
//   PowerRune 整个能量机关（旋转中心 + 5 个扇叶槽位，缺失的用 _unlight 占位）
// ============================================================================

#ifndef BUFF__TYPE_HPP
#define BUFF__TYPE_HPP

#include <algorithm>
#include <deque>
#include <eigen3/Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <vector>

#include "tools/math_tools.hpp"
namespace auto_buff
{
// 「无穷大」的整型哨兵值，用来做「找最小」的初值。
// 注意它是 int，参与 double 比较时会被提升，但在 get_r_center 里
// `double ratio_1 = INF` 是没问题的。
const int INF = 1000000;
// 小符 / 大符。大符转速更快、需要预测的圈数更多。
enum PowerRune_type { SMALL, BIG };
// 扇叶状态：
//   _target  当前要打的那一片（亮着，且是唯一有效的目标）
//   _light   亮着但不是目标（小符阶段会有多个同时亮）
//   _unlight 槽位存在但没有扇叶（用于把 5 个位置补齐）
enum FanBlade_type { _target, _unlight, _light };
// 检测状态机（见 buff_detector 的 handle_lose）
enum Track_status { TRACK, TEM_LOSE, LOSE };

// ---------------------------------------------------------------------------
// FanBlade：单个扇叶
//
// ★ points 是 **6 个点**，不是 4 个。这是理解和装甲板差异最大的地方：
//   index 0~3  扇叶矩形的四个角（从左上角开始逆时针）
//   index 4    扇叶「内侧」参考点（靠近旋转中心的那个点）
//   index 5    扇叶「外侧」参考点
//   (4 → 5) 这个向量指向圆心外侧，get_r_center 用它外推旋转中心。
//
// 也就是说索引 4、5 不是几何角点，而是**方向标记**。
// 看代码时如果默认「points 都是角点」，会在 get_r_center 那段卡住。
// ---------------------------------------------------------------------------
class FanBlade
{
public:
  cv::Point2f center;               // 扇页中心
  std::vector<cv::Point2f> points;  // 四个点从左上角开始逆时针
  // angle 是「相对 target 扇叶的角度」，范围 [0, 2π)。
  // 由 PowerRune 构造函数统一填充，单独构造的 FanBlade 里它是未初始化的。
  double angle, width, height;
  FanBlade_type type;  // 类型

  explicit FanBlade() = default;

  // explicit FanBlade(const std::vector<cv::Point2f> & kpt, cv::Point2f keypoints_center, FanBlade_type t);

  // 从 YOLO 的关键点构造。注意只拷贝 points 和 center，**不计算 angle/width/height**
  // （那些由 PowerRune 后续填）。
  explicit FanBlade(
    const std::vector<cv::Point2f> & kpt, cv::Point2f keypoints_center, FanBlade_type t);

  // 只用于造「空槽位」的构造。见 .cpp 里那个 exit(-1) 的断言。
  explicit FanBlade(FanBlade_type t);
};

// ---------------------------------------------------------------------------
// PowerRune：整个能量机关
//
// 最重要的设计：fanblades **永远有 5 个元素**，按「从 target 开始顺时针」排列。
// 这一帧只看到 2 个扇叶，另外 3 个槽位就用 FanBlade(_unlight) 占位。
//
// 为什么要补齐：下游的预测器需要「已知 5 个位置里哪些亮、哪些不亮」，
// 才能算出旋转相位和下一片什么时候转过来。少一个位置就没法算。
//
// xyz / ypr / ypd 三个字段是解算结果（Solver 填），blade_* 是当前目标扇叶的。
// 注意它们默认未初始化（Eigen 不填零），只有 solve() 之后才有效。
// ---------------------------------------------------------------------------
class PowerRune
{
public:
  cv::Point2f r_center;
  std::vector<FanBlade> fanblades;  // 按target开始顺时针

  // 这一帧检测到的扇叶数量（不含 _unlight 占位）
  int light_num;

  Eigen::Vector3d xyz_in_world;  // 单位：m
  Eigen::Vector3d ypr_in_world;  // 单位：rad
  Eigen::Vector3d ypd_in_world;  // 球坐标系

  Eigen::Vector3d blade_xyz_in_world;  // 单位：m
  Eigen::Vector3d blade_ypd_in_world;  // 球坐标系, 单位: m

  // ★ 注意参数 ts 是**非 const 引用**，构造函数会就地修改它：
  //   给元素赋 type、做 iter_swap、最后整体 sort。
  //   所以调用方传进来的 vector 构造完就变了顺序——这是个隐藏副作用，
  //   如果调用方之后还想用原始顺序，必须先拷贝一份。
  explicit PowerRune(
    std::vector<FanBlade> & ts, const cv::Point2f r_center,
    std::optional<PowerRune> last_powerrune);
  explicit PowerRune() = default;

  // target 永远是 fanblades[0]（构造函数里已经把它 swap 到首位）
  FanBlade & target() { return fanblades[0]; };

  // 构造过程中如果发现「扇叶数量和上一帧对不上」，会置 true。
  // 调用方必须检查，否则会拿到一个空 fanblades 的对象。
  bool is_unsolve() const { return unsolvable_; }

private:
  double target_angle_;
  bool unsolvable_ = false;

  // 返回点相对旋转中心的角度，归一化到 [0, 2π)
  double atan_angle(cv::Point2f v) const;  // [0, 2CV_PI]
};
}  // namespace auto_buff
#endif  // BUFF_TYPE_HPP
