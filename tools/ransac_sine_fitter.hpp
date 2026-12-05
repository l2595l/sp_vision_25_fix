// ============================================================================
// ransac_sine_fitter.hpp —— 正弦曲线拟合（打符大符的转速预测）
//
// 要解决的问题：大符的转速按正弦规律变化
//   ω(t) = A·sin(ω₀·t + φ) + C
// 已知一堆 (t, ω) 采样点（来自 EKF 的瞬时速度估计，噪声很大），要拟合出
// A、ω₀、φ、C 四个参数，然后才能外推到「子弹到达时刻」的转速。
//
// ★ 核心技巧：**把非线性问题降维成线性**
//
//   A·sin(ω₀t + φ) + C
//     = A·[sin(ω₀t)cos(φ) + cos(ω₀t)sin(φ)] + C
//     = A₁·sin(ω₀t) + A₂·cos(ω₀t) + C        （A₁ = A·cosφ, A₂ = A·sinφ）
//
//   这样一来，**给定 ω₀**，剩下三个参数就是线性回归（最小二乘），可以直接解。
//   只有 ω₀ 是非线性的，用 RANSAC 的随机采样去搜。
//
//   解出 A₁、A₂ 之后反推：A = √(A₁²+A₂²)，φ = atan2(A₂, A₁)。
//
// 为什么用 RANSAC 而不是普通最小二乘：瞬时速度的估计有大量离群点
// （扇叶切换瞬间、检测跳变），最小二乘会被它们拖偏。RANSAC 随机取 3 个点
// 拟合，然后数「有多少点落在阈值内」，保留内点最多的模型——对离群点鲁棒。
// ============================================================================

#pragma once

#include <Eigen/Dense>
#include <deque>
#include <iostream>
#include <random>
#include <vector>

namespace tools
{

class RansacSineFitter
{
public:
  struct Result
  {
    // 拟合出的四个参数 + 内点数量（用来判断这个模型有多可信）
    double A = 0.0;
    double omega = 0.0;
    double phi = 0.0;
    double C = 0.0;
    int inliers = 0;
  };
  // ⚠️ 这个是 public 成员，外部（buff_target）直接读它的字段。
  //    也意味着外部可以改它——不过实际都只读。
  Result best_result_;

  // max_iterations：RANSAC 随机采样次数（打符里传 100）
  // threshold     ：判定内点的误差阈值（传 0.5）
  // min/max_omega ：ω₀ 的搜索范围（传 1.884~2.000，对应 108~114.6°/s）
  //                 范围锁这么窄，是因为「转速是规则给定的」，不需要广搜。
  RansacSineFitter(int max_iterations, double threshold, double min_omega, double max_omega);

  // 喂一个采样点 (时间, 速度)。
  // ⚠️ 注意 add_data 里有个「断开就清空」的逻辑，见 .cpp。
  void add_data(double t, double v);

  // 执行拟合。注意它**每帧都会被调用**（buff_target::update 里无条件调），
  // 而 RANSAC 的计算量不小——这是打符链路的性能热点之一，见 .cpp 的说明。
  void fit();

  // 用给定参数算 t 时刻的转速。写成 inline 是为了给外部当「求值器」用，
  // 不参与拟合本身。
  double sine_function(double t, double A, double omega, double phi, double C)
  {
    return A * std::sin(omega * t + phi) + C;
  }

private:
  int max_iterations_;
  double threshold_;
  double min_omega_;
  double max_omega_;
  // Mersenne Twister 随机数引擎。注意它是**成员**（有状态），
  // 而不是每次临时构造——这样多次调用之间的随机序列是延续的，不会重复采同样的点。
  std::mt19937 gen_;
  // 采样点队列。用 deque 而不是 vector，因为要频繁 pop_front（超过 150 点丢最旧）。
  std::deque<std::pair<double, double>> fit_data_;

  // 给定 ω₀，用 3 个点解线性最小二乘，得到 (A₁, A₂, C)
  bool fit_partial_model(
    const std::vector<std::pair<double, double>> & sample, double omega, Eigen::Vector3d & params);

  // 数「有多少点落在 threshold_ 内」
  int evaluate_inliers(double A, double omega, double phi, double C);
};

}  // namespace tools
