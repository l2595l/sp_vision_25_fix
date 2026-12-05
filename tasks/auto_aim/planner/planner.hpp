// ============================================================================
// planner.hpp —— MPC 规划器声明
//
// 三个常量决定了一切：
//   DT           = 0.01 s   离散步长（10ms，对应 100Hz 的规划频率）
//   HALF_HORIZON = 50       半窗口，用来定位「当前时刻」在轨迹中的位置
//   HORIZON      = 100      总步数 = 1 秒预测窗口
//
// 「当前时刻」是索引 50 而不是 0，因为参考轨迹是从 -50 步开始生成的
// （这样可以算过去的速度、也能看到未来的目标运动）。输出取第 50 列。
//
// 数据类型 Plan 是「出口结构」，它比 io::Command 多了速度和加速度——
// 这正是它能走串口而不能走 CAN 的原因。
// ============================================================================

#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <optional>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

// 参考轨迹矩阵：4 行 × 100 列。
//   第 0 行 yaw    —— **相对 yaw0 的偏差**（不是绝对值，避免 ±π 跳变）
//   第 1 行 yaw_vel
//   第 2 行 pitch  —— **绝对值**（和第 0 行语义不同，容易看错）
//   第 3 行 pitch_vel
// 用固定尺寸的 Eigen 矩阵（编译期确定 4×100），没有堆分配。
using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

// ---------------------------------------------------------------------------
// Plan：规划输出
//
// 注意四个角度的含义完全不同，别混：
//   target_yaw/target_pitch  理想瞄准点（参考轨迹在第 50 步的值）
//   yaw/pitch                MPC 解出来的、平滑且加速度受限的实际指令
//   *_vel / *_acc            前馈项，只有 io::Gimbal 的串口协议能发出去
//
// 结构体**没有默认初始化**：`Plan plan;` 之后所有字段都是未定义值。
// plan() 里显式给每个字段赋值了，但 `return {false}` 这种聚合初始化
// 会把其余字段值初始化为 0——两种路径混用时要小心。
// ---------------------------------------------------------------------------
struct Plan
{
  bool control;
  bool fire;
  float target_yaw;
  float target_pitch;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
};

class Planner
{
public:
  // ⚠️ 这个调试字段是 **public 且未初始化**（Eigen::Vector4d 默认不填零）。
  // 在第一次调用 aim() 之前读它，拿到的是栈上的随机值。
  // 命名也没跟项目的 xxx_ 约定，看起来像局部变量。
  Eigen::Vector4d debug_xyza;
  Planner(const std::string & config_path);

  // 两个重载：
  //   带 Target 的版本     —— 直接规划，不含延迟补偿（内部用）
  //   带 optional 的版本   —— 先按目标角速度做延迟补偿，再调上面那个（外部用）
  // 注意第一个是**按值传参**，因为 get_trajectory 会把 target 的状态向前推 1 秒，
  // 传值才能保证调用方的 Target 不被污染。
  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);

private:
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;

  // ★ 两个裸指针，而且**没有析构函数**去释放它们。
  // tiny_setup() 内部会 new TinySolver 和一堆矩阵（2×100、1×99 等），
  // 所以每次构造 Planner 就泄漏两块。只构造一次的比赛程序不会出事，
  // 但「反复 new Planner」的测试代码会稳定涨内存。
  // 规范写法：改成 std::unique_ptr<TinySolver, decltype(&tiny_cleanup)>，
  // 或者至少写个析构函数调 tiny_cleanup。
  TinySolver * yaw_solver_;
  TinySolver * pitch_solver_;

  // 两个几乎逐字重复的初始化函数，只有配置项名不同。
  // 抽成 setup_solver(solver, "yaw"/"pitch") 能少一半代码。
  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);

  // 一次理想瞄准（不含 MPC）：返回 {yaw, pitch}。
  // pitch 带负号，因为云台的 pitch 轴方向和世界坐标相反。
  Eigen::Matrix<double, 2, 1> aim(const Target & target, double bullet_speed);
  // 生成 4×100 的参考轨迹。★ 参数是**非 const 引用**，会修改 target 的状态。
  Trajectory get_trajectory(Target & target, double yaw0, double bullet_speed);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP
