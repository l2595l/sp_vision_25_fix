#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "tools/extended_kalman_filter.hpp"

// =============================================================================
// target.hpp —— 单个目标的 EKF 状态（自瞄的核心数据结构）
//
// 【它在链路中的位置】
//   Armor（一块装甲板的 2D 信息）
//     → Target（整车旋转中心 + 转速 + 半径，11 维状态）
//       → Aimer（预测未来位置 + 弹道解算）
//
// 【为什么不能直接跟踪装甲板】
//   装甲板会转、会被遮挡、会换板（打小陀螺时四块板轮流出现）。直接对装甲板做
//   跟踪必然在换板时跳变。同济的做法是跟踪**整车旋转中心**：车是刚体，中心不动；
//   四块装甲板只是绕中心旋转的四个点。于是遮挡、换板都变成"同一个状态的不同观测"。
//
// 【11 维状态的含义】（见 target.cpp 的构造与 f/h 函数）
//   x[0] cx         旋转中心世界系 x
//   x[1] vx         中心 x 方向速度
//   x[2] cy         中心 y
//   x[3] vy
//   x[4] cz         中心 z（即枪口高度方向）
//   x[5] vz
//   x[6] a          当前被观测那块装甲板的 yaw 角（不是车的朝向！）
//   x[7] w          角速度（小陀螺时可达 10 rad/s 以上）
//   x[8] r          旋转半径（车中心到装甲板）
//   x[9] l          半径修正量（不同兵种四块板不对称，如平衡步兵前后板更外）
//   x[10] h         高度修正量（同上，用于描述错位安装）
//
// 【阅读顺序建议】
//   1. 先看 target.cpp 里 Target(armor, t, radius, armor_num, P0_dig) 如何用第一块
//      装甲板初始化 x（关键：x[6]=该板的 yaw，x[8]=radius）
//   2. 再看 f(x)（状态转移）：只有 cx/cy/cz/a 会随 dt 推进，r/l/h/w 视为常量
//   3. 最后看 h(x)（观测方程）：由中心 + 半径 + 角度反推第 id 块板的世界坐标
// =============================================================================

namespace auto_aim
{

class Target
{
public:
  ArmorName name;         // 兵种（one/two/three/four/five/sentry/outpost/base）
  ArmorType armor_type;   // 大小装甲板（big/small），影响物理尺寸常数
  ArmorPriority priority; // 优先级（由 Tracker 按兵种/距离赋值，Aimer 用它选板）
  bool jumped;            // 本帧是否发生了"换板"（装甲板 id 跳变）
  int last_id;            // debug only：上一帧匹配到的装甲板编号 0~3

  Target() = default;

  // 主构造：用第一块观测到的装甲板初始化整个状态。
  //   armor      : 触发初始化的那块板（已由 Solver 解出世界坐标）
  //   t          : 该帧时间戳（作为 EKF 的时间基准）
  //   radius     : 该兵种的旋转半径先验（从 yaml 的 radius 读，按 name 区分）
  //   armor_num  : 该兵种有几块装甲板（3 或 4，前哨站是 3）
  //   P0_dig     : 初始协方差对角元（yaml 里那一长串 p0_* 参数）
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);

  // 备用构造：直接给定状态（x 位置、角速度、半径、高度），用于离线测试/仿真。
  // 注意它不初始化协方差，后续 update 前必须先 predict 一次。
  Target(double x, double vyaw, double radius, double h);

  // 把状态推进到时刻 t。内部 dt = t - t_，并同步更新 t_。
  // 这是"预测"，不消耗观测；Aimer 在瞄准时也会调用它把状态外推到开火时刻。
  void predict(std::chrono::steady_clock::time_point t);

  // 同上，但直接给 dt（秒）。给 planner/离线回放用。
  void predict(double dt);

  // 用一块观测到的装甲板修正状态。
  // 内部会：①匹配该板属于 4 块中的哪一块（按 yaw 最近）②若发生换板则记录 jumped
  //        ③调 update_ypda 做 EKF 更新
  void update(const Armor & armor);

  Eigen::VectorXd ekf_x() const;                     // 取当前状态向量（拷贝）
  const tools::ExtendedKalmanFilter & ekf() const;   // 取 EKF 本体（读协方差等）
  // 反推 4 块装甲板的位置，每块是 (x, y, z, yaw)。
  // Aimer 用它决定打哪块；Tracker 用它的第一个元素做可视化。
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  // 状态是否已经发散（协方差迹过大 / 数值异常）。Tracker 用它决定是否重置。
  bool diverged() const;

  // 是否已经收敛（连续若干帧更新且状态稳定）。用于判断"可以开火了"。
  bool convergened();

  bool isinit = false;   // 是否已完成初始化
  bool checkinit();      // 检查初始化条件（连续 N 帧观测到同一块板）

private:
  int armor_num_;        // 该兵种装甲板数量（3 或 4）
  int switch_count_;     // 连续换板计数（用于判断"是不是在打小陀螺"）
  int update_count_;     // 累计更新次数（用于收敛判断）

  bool is_switch_, is_converged_;

  tools::ExtendedKalmanFilter ekf_;
  std::chrono::steady_clock::time_point t_;   // 上一次 predict 的时刻

  // 把一块装甲板的 (yaw, pitch, distance, angle) 转成对状态向量的观测并更新。
  // id 是这块板在 4 块中的编号（0~3）。
  void update_ypda(const Armor & armor, int id);  // yaw pitch distance angle

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP