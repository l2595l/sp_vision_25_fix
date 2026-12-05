// ============================================================================
// buff_target.hpp —— 能量机关的跟踪与预测（打符的灵魂）
//
// 自瞄那边用 11 维 EKF 估计「整车旋转中心」，打符这边用 7/10 维 EKF 估计
// 「圆盘的位置 + 方位 + 相位 + 角速度」——两者思路同源，但状态量完全不同。
//
// 为什么打符更需要预测：符是匀速（或正弦变速）圆周运动，从看到目标到
// 子弹到达有几十到上百毫秒，这段时间符已经转过去了。不预测就必定打空。
//
// ★ 状态量的含义（从 buff_target.cpp 的 A_ 矩阵注释推出来的）：
//
//   SmallTarget 7 维：
//     x[0] R_yaw      圆盘方位角（圆心相对云台的水平方向）
//     x[1] v_R_yaw    R_yaw 的变化率
//     x[2] R_pitch    圆盘的俯仰角（圆心高度方向）
//     x[3] R_dis      到圆心的距离
//     x[4] yaw        目标扇叶相对圆盘的**相位角**（0~2π，就是「转到哪了」）
//     x[5] roll       圆盘的滚转角（用于构建 buff→world 的旋转）
//     x[6] ω          旋转角速度
//
//   BigTarget 10 维：在上面基础上多 3 维，用来建模「角速度本身在变」
//   （大符的转速按正弦规律波动，只用常数 ω 拟合不了）。
//
// 注意 x[4] 被复用在两个地方：point_buff2world 里当 yaw 用（构建旋转），
// buff_aimer 里当「旋转相位」读。其实它是同一个量，只是看的角度不同。
// ============================================================================

#ifndef AUTO_BUFF__TARGET_HPP
#define AUTO_BUFF__TARGET_HPP

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <vector>

#include "buff_detector.hpp"
#include "buff_type.hpp"
#include "tools/extended_kalman_filter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/ransac_sine_fitter.hpp"

namespace auto_buff
{
// ---------------------------------------------------------------------------
// Voter：投票判断旋转方向
//
// 原理很朴素：每帧比较「上一帧的角度」和「这一帧的角度」，
// 变大就 +1，变小就 -1。累计到 ±50 就停止累加。
// 最后 clockwise() 看符号：正数 → 顺时针(+1)，否则逆时针(-1)。
//
// 为什么需要它：单帧的角度变化可能被噪声干扰（检测偏差、扇叶切换），
// 但连续几十帧的累积方向是可靠的。这是个「多数表决」的滤波。
//
// ⚠️ 两个隐患：
//   1) 角度从 2π 跳回 0 时，会被判成「变小」，投一个反方向的票。
//      50 次的容差能吸收几次这种跳变，但如果跳变频繁就会投错。
//   2) 累计到 ±50 后就不再更新（`if (std::abs(clockwise_) > 50) return;`），
//      也就是说方向**一旦定下就锁死**。如果一开始判反了，后面永远反。
// ---------------------------------------------------------------------------
class Voter
{
public:
  Voter();
  void vote(const double angle_last, const double angle_now);
  int clockwise();

private:
  int clockwise_;
};

/// Target 基类

// ---------------------------------------------------------------------------
// Target：两个子类的公共骨架
//
// 四个纯虚函数构成一条固定流程（由子类 get_target 串起来）：
//   init()    第一次拿到目标时，构造状态和协方差
//   update()  后续每帧，做 EKF 更新
//   predict() 外推到任意时刻
//   （get_target 本身也是纯虚，它负责判断该 init 还是 update）
//
// 这种「模板方法」写法让 SmallTarget / BigTarget 各自定义状态维度，
// 而共用一套 EKF 和坐标变换。
// ---------------------------------------------------------------------------
class Target
{
public:
  Target();
  virtual void get_target(
    const std::optional<PowerRune> & p,
    std::chrono::steady_clock::time_point & timestamp) = 0;  // 纯虚函数

  virtual void predict(double dt) = 0;  // 纯虚函数

  // 把 buff 坐标系里的点变换到世界坐标系。
  // 内部用 EKF 的估计值 x[4]（相位）和 x[5]（roll）构建旋转，再乘上
  // 「圆盘→世界」的方位旋转。所以这个函数**依赖 EKF 已收敛**——
  // 状态还没初始化时会返回 (0,0,0)。
  Eigen::Vector3d point_buff2world(const Eigen::Vector3d & point_in_buff) const;

  // 状态是否不可用（还没初始化，或者跟踪丢了）
  bool is_unsolve() const;

  // 暴露 EKF 状态给上层（buff_aimer 用它读 x[5] 作为旋转相位）。
  // 注意返回的是**拷贝**（VectorXd），不是引用——所以可以安全地在外面持有。
  Eigen::VectorXd ekf_x() const;

  double spd = 0;  //调试用
  // ⚠️ 这个字段是 public 的，且在 buff_target.cpp 里被赋值（拟合出的速度），
  //    但没有其他地方读它。调试时用 Plotter 观察还行，正式链路里是死数据。

protected:
  virtual void init(double nowtime, const PowerRune & p) = 0;  // 纯虚函数

  virtual void update(double nowtime, const PowerRune & p) = 0;  // 纯虚函数

  // ---- EKF 的六个矩阵，子类在 init() 里各自填充 ----
  // 全部用动态尺寸（VectorXd/MatrixXd）而不是固定尺寸，
  // 因为 SmallTarget 是 7 维、BigTarget 是 10 维。代价是堆分配，
  // 每帧 predict/update 都要分配几次——打符只跑几秒，可以接受
  // （对比自瞄那边 11 维状态用动态矩阵，是在 130fps 下持续付代价）。
  Eigen::VectorXd x0_;
  Eigen::MatrixXd P0_;
  Eigen::MatrixXd A_;
  Eigen::MatrixXd Q_;
  Eigen::MatrixXd H_;
  Eigen::MatrixXd R_;
  tools::ExtendedKalmanFilter ekf_;
  // 上一次更新的时刻（秒）。用 double 而不是 time_point，
  // 是为了直接和 EKF 的 dt 做算术。
  double lasttime_ = 0;
  Voter voter;  // 逆时针-1 顺时针1
  // first_in_：还没初始化过，下一次 get_target 要走 init 而不是 update。
  bool first_in_;
  // unsolvable_：当前状态不可信（初始化失败、或跟踪丢失）。
  // 注意它和 first_in_ 是两个独立标志：可能初始化过但后来失效了。
  bool unsolvable_;
};

/// SmallTarget子类

// ---------------------------------------------------------------------------
// SmallTarget：小能量机关
//
// 特点：**匀速旋转**，角速度约 60°/s。
// 所以状态里 ω 是常数（没有对应的过程噪声），并且在 update 时会被
// 强制约束在 SMALL_W ± 10° 的范围内（见 buff_target.cpp 第 84 行）：
//
//   if (std::abs(ekf_.x[6]) > SMALL_W + CV_PI/18 || ... < SMALL_W - CV_PI/18)
//
// 这是个「把已知的物理约束塞进滤波器」的做法——小符的转速是规则规定的，
// 与其让 EKF 自由估计，不如直接钳住。好处是收敛快、不会跑偏；
// 坏处是如果实测转速和规则不符（装置状态不同），会一直钳在错误值上。
// ---------------------------------------------------------------------------
class SmallTarget : public Target
{
public:
  SmallTarget();

  void get_target(
    const std::optional<PowerRune> & p, std::chrono::steady_clock::time_point & timestamp) override;

  void predict(double dt) override;

private:
  void init(double nowtime, const PowerRune & p) override;

  void update(double nowtime, const PowerRune & p) override;

  // 观测方程的雅可比。
  // ★ 这个名字背后是**链式分解**：H = H3(3×3) · H2(3×5) · H1(5×5) · H0(5×7)，
  //   把「7 维状态 → 3 维观测」这个大矩阵拆成四个小矩阵相乘。
  //   直接手推 3×7 的解析式很容易出错，拆开之后每一步都有明确的物理含义
  //   （先取球坐标 → 再算旋转 → 再投影），可维护性好得多。
  //   这是本文件最值得学的工程技巧。
  Eigen::MatrixXd h_jacobian() const;

  // 小符的名义角速度：π/3 = 60°/s。
  // 注意下一行被注释掉的 `= 0` 说明作者试过「不预设速度，让 EKF 自己估」，
  // 后来又改回固定值——大概是自由估计时抖动太大。
  const double SMALL_W = CV_PI / 3;
  // const double SMALL_W = 0;
};

/// BigTarget子类

// ---------------------------------------------------------------------------
// BigTarget：大能量机关
//
// 和 SmallTarget 的本质区别：**转速不是常数**。大符会按正弦规律
// 加速/减速（这是规则设计的，增加难度），所以：
//   - 状态多 3 维（用来描述速度的变化）
//   - 用 RansacSineFitter 对「历次测到的速度」做正弦拟合
//
// 为什么用 RANSAC：检测会有离群点（误检、扇叶切换瞬间），
// 普通最小二乘会被拖偏；RANSAC 每次随机取子集拟合，按内点数量投票，
// 对离群点鲁棒。拟合对象是一条正弦曲线（`y = A·sin(ωt+φ) + C`），
// 因为规则的转速曲线就是正弦。
//
// 这也是打符比自瞄难的地方：自瞄的目标运动可以用「匀速 + 匀加速」近似，
// 打符的目标运动是**已知规律的正弦**，但参数要从数据里拟合出来。
// ---------------------------------------------------------------------------
class BigTarget : public Target
{
public:
  BigTarget();

  void get_target(
    const std::optional<PowerRune> & p, std::chrono::steady_clock::time_point & timestamp) override;

  void predict(double dt) override;

private:
  void init(double nowtime, const PowerRune & p) override;

  void update(double nowtime, const PowerRune & p) override;

  Eigen::MatrixXd h_jacobian() const;

  tools::RansacSineFitter spd_fitter_;

  // 最近一次拟合出的速度。注意它是 double 而不是 vector，
  // 所以只保留当前时刻的值，历史数据在 spd_fitter_ 内部。
  double fit_spd_;
};

}  // namespace auto_buff
#endif
