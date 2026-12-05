// =============================================================================
// extended_kalman_filter.hpp —— 通用 EKF（自瞄的 11 维车体模型、打符的 7/10 维模型都用它）
//
// 【为什么不做成模板】
//   状态维度和观测维度都是运行时才知道的（自瞄 11 维、打符 7 维或 10 维、
//   观测 3 维或 4 维），所以全部用 Eigen 的**动态**矩阵 VectorXd/MatrixXd。
//   代价：11×11 的矩阵乘法走堆分配，比定长 Matrix<double,11,11> 慢 5~10 倍。
//   这是一处明确的性能取舍，详见 extended_kalman_filter.cpp 的注释。
//
// 【非线性怎么处理】
//   通过 std::function 注入：
//     - f   : 状态转移（predict 用），线性情形不传，直接 x = F·x
//     - h   : 观测方程（update 用），线性情形不传，直接 z_pred = H·x
//     - x_add / z_subtract : 自定义"加法/减法"
//       这两个是为了处理**角度环绕**——yaw 从 +179° 到 -179° 实际只差 2°，
//       直接相减会得到 -358°。自瞄传入了带 limit_rad 的版本。
//
// 【data / recent_nis_failures / last_nis】
//   卡方检验（NIS）的统计量。Tracker 用它判断"最近是不是长期跟不准"→ 触发重置。
//   ⚠️ 这里的 NIS 用的是**后验残差**，不是教科书的新息，阈值也不能按 χ² 表理解。
//      详见 extended_kalman_filter.cpp 里 update() 的注释。
// =============================================================================

#ifndef TOOLS__EXTENDED_KALMAN_FILTER_HPP
#define TOOLS__EXTENDED_KALMAN_FILTER_HPP

#include <Eigen/Dense>
#include <deque>
#include <functional>
#include <map>

namespace tools
{
class ExtendedKalmanFilter
{
public:
  Eigen::VectorXd x;   // 状态向量（公开：调用方大量直接读 x[i]）
  Eigen::MatrixXd P;   // 协方差矩阵

  ExtendedKalmanFilter() = default;

  ExtendedKalmanFilter(
    const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a + b; });

  // 线性预测：x = F·x,  P = F·P·Fᵀ + Q
  Eigen::VectorXd predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q);

  // 非线性预测：x = f(x), P = F·P·Fᵀ + Q（F 仍需外部提供一阶近似）
  Eigen::VectorXd predict(
    const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f);

  // 线性更新（观测方程 z = H·x）
  Eigen::VectorXd update(
    const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a - b; });

  // 非线性更新（观测方程 z = h(x)，H 由调用方给雅可比）
  Eigen::VectorXd update(
    const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
    std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract =
      [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) { return a - b; });

  std::map<std::string, double> data;  //卡方检验数据（键：nis / nees / ...，供 Plotter 使用）
  std::deque<int> recent_nis_failures{0};   // 最近若干帧的失败标志（滑动窗口）
  size_t window_size = 100;                 // 上述窗口长度
  double last_nis;                          // 最近一次的 NIS 值（初值未定义！）

private:
  Eigen::MatrixXd I;      // 单位阵缓存（避免每次更新重新构造）
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add;

  int nees_count_ = 0;    // NEES 连续超阈计数（NEES 需要真值，只在仿真里用）
  int nis_count_ = 0;     // NIS  连续超阈计数
  int total_count_ = 0;   // 总更新次数（用于计算比例）
};

}  // namespace tools

#endif  // TOOLS__EXTENDED_KALMAN_FILTER_HPP
