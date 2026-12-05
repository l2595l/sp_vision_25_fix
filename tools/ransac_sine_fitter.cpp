// ============================================================================
// ransac_sine_fitter.cpp —— 正弦 RANSAC 拟合实现
//
// 算法骨架（fit 里 100 轮循环）：
//   1) 随机洗牌，取 3 个点
//   2) 随机取一个 ω₀（在 [min,max] 里均匀）
//   3) 用它把 3 个点转成线性方程组，解出 (A₁, A₂, C)
//   4) 反推 (A, φ)，然后数全体点里有多少落进阈值
//   5) 内点最多的模型胜出
//
// 3 个点解 3 个未知数，刚好够。为什么要随机取 3 个而不是全部：
// 全部点会被离群点污染，解出来的模型是「平均的错误」；随机 3 个点有概率
// 抽到 3 个干净的点，解出一个「局部正确」的模型，再用内点数验证它。
// ============================================================================

#include "ransac_sine_fitter.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>

namespace tools
{

RansacSineFitter::RansacSineFitter(
  int max_iterations, double threshold, double min_omega, double max_omega)
: max_iterations_(max_iterations),
  threshold_(threshold),
  min_omega_(min_omega),
  max_omega_(max_omega),
  // random_device 每次构造取一个真随机种子。
  // ⚠️ 注意每个实例独立播种，所以两个实例会得到不同的随机序列——
  //    这对 RANSAC 是好事（避免同样的采样偏差）。但也意味着**结果不可复现**：
  //    同样的输入跑两遍，可能得到略有不同的拟合结果。
  //    调试拟合问题时，最好改成固定种子（比如 gen_(42)）以便复现。
  gen_(std::random_device{}())
{
}

// ---------------------------------------------------------------------------
// add_data：喂一个点
//
// ★ 这里有个「时间断裂就清空」的逻辑：
//     if (fit_data_.size() > 0 && (t - fit_data_.back().first > 5)) fit_data_.clear();
//
//   含义：如果新采样点和上一个点的时间差超过 5 秒，说明中间断过
//   （云台转过、目标丢失、模式切换），旧数据属于「上一段运动」，不能再用来
//   拟合当前的正弦曲线，所以全部丢弃。
//
//   这个判据合理，但阈值 5 秒很宽松——大符转一圈只要 3 秒左右，
//   5 秒足够积累 2 圈旧数据。实际效果是「只有真正长时间中断才清空」。
//
//   注意：清空的是 fit_data_，但 **best_result_ 不受影响**。
//   这就引出一个隐患（见 fit 里的说明）。
// ---------------------------------------------------------------------------
void RansacSineFitter::add_data(double t, double v)
{
  if (fit_data_.size() > 0 && (t - fit_data_.back().first > 5)) fit_data_.clear();
  fit_data_.emplace_back(std::make_pair(t, v));
}

// ---------------------------------------------------------------------------
// fit：RANSAC 主循环
//
// ⚠️⚠️ 两个问题，一个性能一个正确性：
//
// 【性能】每帧 100 轮，每轮还要 evaluate_inliers 遍历最多 150 个点
//         → 100 × 150 = 15000 次 sin() 计算，每帧。
//         130fps 下就是 **约 200 万次 sin/秒**。sin 在 x86 上约 10~20ns，
//         所以这一项单独就吃掉 20~30ms/秒 ≈ 3% 的 CPU；
//         在 Jetson 的 ARM 核上更贵（可能 5~10%）。
//
//         buff_target::update 里是**无条件**调用 fit() 的，所以打符期间
//         每帧都在付这个代价。
//         可以优化的地方很多：
//           - 降到 20 轮（RANSAC 收到 20 次通常就够）
//           - 把点降到 50 个（3 秒数据足够拟合一条正弦）
//           - 内点判定用采样而非全量
//           - 缓存 sin/cos（ω 随机变化，不好缓存）
//
// 【正确性】best_result_.inliers **从不清零**。
//         后果：fit_data_ 被清空（add_data 里那 5 秒判断）之后，
//         best_result_ 仍然是旧模型、内点数可能很高（比如 140）。
//         新数据重新积累起来时，一开始只有 3~5 个点，内点数最多 5，
//         **永远超不过 140** → 会一直返回那个旧模型。
//
//         也就是说：一次长中断之后，拟合器可能卡在旧模型上很久，
//         直到新数据的内点数能超过旧值（要等积累到 140+ 个点，
//         约 140 帧 ≈ 1 秒）。
//
//         修法：add_data 清空数据时也把 best_result_.inliers 置 0，
//         或者在 fit 开头判断「if (best_result_.inliers > fit_data_.size())
//         best_result_.inliers = 0;」。
//
// 另外注意第 65 行：拟合完才裁剪队列（>150 丢最旧）。
// 也就是说队列最多 151 个点，evaluate 会对 151 个点全扫。
// ---------------------------------------------------------------------------
void RansacSineFitter::fit()
{
  // 少于 3 个点无法解 3 个参数，直接返回（此时 best_result_ 保持上一次的值）
  if (fit_data_.size() < 3) return;

  // ω₀ 在配置的范围里均匀采样
  std::uniform_real_distribution<double> omega_dist(min_omega_, max_omega_);
  // 索引数组，用于洗牌后随机取 3 个。复用同一个数组，避免每轮分配。
  std::vector<size_t> indices(fit_data_.size());
  std::iota(indices.begin(), indices.end(), 0);

  for (int iter = 0; iter < max_iterations_; ++iter) {
    // 洗牌 + 取前 3 个 = 无放回随机抽 3 个
    std::shuffle(indices.begin(), indices.end(), gen_);

    std::vector<std::pair<double, double>> sample;
    for (int i = 0; i < 3; ++i) {
      sample.push_back(fit_data_[indices[i]]);
    }

    double omega = omega_dist(gen_);
    Eigen::Vector3d params;
    // 解不出来（数值奇异）就跳过这一轮，继续下一轮
    if (!fit_partial_model(sample, omega, params)) continue;

    double A1 = params(0);
    double A2 = params(1);
    double C = params(2);

    // ★ 线性参数反推回振幅和相位：
    //   A₁ = A·cos(φ)，A₂ = A·sin(φ)  →  A = √(A₁²+A₂²)，φ = atan2(A₂, A₁)
    //   这是「把正弦分解成 sin/cos 两个分量」的标准技巧，
    //   好处是相位从「非线性参数」变成了「可以线性求解的两个系数」。
    double A = std::sqrt(A1 * A1 + A2 * A2);
    double phi = std::atan2(A2, A1);

    int inlier_count = evaluate_inliers(A, omega, phi, C);

    // 只有严格更优才更新（所以内点数相同时保留先找到的）
    // ⚠️ 见上面的说明：这里没有「如果数据被清空过就重置」的判断
    if (inlier_count > best_result_.inliers) {
      best_result_.A = A;
      best_result_.omega = omega;
      best_result_.phi = phi;
      best_result_.C = C;
      best_result_.inliers = inlier_count;
    }
  }

  // 队列裁剪。注意这行在循环**之后**，所以本次拟合用的是裁剪前的数据，
  // 下次开始才变短。要限制在内 150 个点以内。
  // 注意条件是 >150 才弹一个，所以队列长度会在 150~151 之间。
  if (fit_data_.size() > 150) fit_data_.pop_front();
}

// ---------------------------------------------------------------------------
// fit_partial_model：给定 ω，用 3 个点解线性最小二乘
//
// 构造 X·[A₁, A₂, C]ᵀ = Y，其中
//   X 的每行是 [sin(ωt), cos(ωt), 1]
//   Y 是观测的速度值
//
// 3 个点、3 个未知数 → X 是 3×3，理论上可以直接求逆。
// 但这里用了 **bdcSvd**（分治法 SVD）——对一个 3×3 的矩阵来说非常重。
// 为什么用 SVD：作者大概想「防奇异」（3 个点的 t 太接近时，sin/cos 列几乎线性相关，
// 普通求逆会数值爆炸）。SVD 确实能给出最小二乘意义下的稳定解。
//
// 但代价很大：SVD 是 O(n³) 且常数远大于 LU，而这是在 100 轮循环里每次都调。
// 更合适的做法：
//   - 用 completeOrthogonalDecomposition（对秩亏更稳，比 SVD 快）
//   - 或者先判条件数，正常情况用 partialPivLu
// 对 3×3 来说，哪怕用 LU 也不会出问题（除非三点重合）。
//
// 另外：`try { ... } catch (...)` 在这里**基本无效**。
// Eigen 默认不抛异常（除非编译时定义 EIGEN_EXCEPTIONS），
// 奇异时它返回的是「垃圾解」而不是抛异常。所以这个 try 只是安慰剂。
// ---------------------------------------------------------------------------
bool RansacSineFitter::fit_partial_model(
  const std::vector<std::pair<double, double>> & sample, double omega, Eigen::Vector3d & params)
{
  Eigen::MatrixXd X(sample.size(), 3);
  Eigen::VectorXd Y(sample.size());

  for (size_t i = 0; i < sample.size(); ++i) {
    double t = sample[i].first;
    double y = sample[i].second;
    // 线性化的核心：sin(ωt + φ) 拆成 sin(ωt)·cosφ + cos(ωt)·sinφ，
    // 于是 cosφ 和 sinφ 变成了待求的线性系数 A₁、A₂。
    X(i, 0) = std::sin(omega * t);
    X(i, 1) = std::cos(omega * t);
    X(i, 2) = 1.0;
    Y(i) = y;
  }

  try {
    params = X.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(Y);
    return true;
  } catch (...) {
    return false;
  }
}

// ---------------------------------------------------------------------------
// evaluate_inliers：数内点
//
// 对**全部**拟合点算一遍残差，落在 threshold_ 内的算内点。
//
// 性能提示：这是 RANSAC 里最贵的一步（每次 fit 要调 100 次，
// 每次遍历 150 个点、每个点一次 sin）。见 fit() 顶部的说明。
//
// 阈值 0.5（从构造函数传入）的单位是 rad/s，约 28.6°/s。
// 对「大符速度在 0.97~2.87 rad/s 之间波动」这个范围来说，0.5 相当宽松，
// 能容忍不少噪声——但也意味着内点数区分度不高（好模型和差模型的内点数可能接近）。
// ---------------------------------------------------------------------------
int RansacSineFitter::evaluate_inliers(double A, double omega, double phi, double C)
{
  int count = 0;
  for (const auto & p : fit_data_) {
    double t = p.first;
    double y = p.second;
    double pred = A * std::sin(omega * t + phi) + C;
    if (std::abs(y - pred) < threshold_) {
      ++count;
    }
  }
  return count;
}

}  // namespace tools
