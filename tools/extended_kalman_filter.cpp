// =============================================================================
// extended_kalman_filter.cpp —— 通用 EKF 实现（tracker 的数学引擎）
// =============================================================================
// 【它有多通用】
//   状态维度和观测维度都是运行时决定的（Eigen::VectorXd / MatrixXd），
//   非线性部分通过传入 lambda 解决。所以同一份代码既服务于
//   target.cpp 的 11 维整车模型，也能服务别的模型。
//
// 【它额外做的事】
//   除了标准 EKF 预测/更新，它还算两个统计量做"滤波器健康度监控"：
//     NIS （Normalized Innovation Squared）：观测与预测的偏差是否合理
//     NEES（Normalized Estimation Error Squared）：状态修正量是否合理
//   Tracker 会读 recent_nis_failures，失败率超过 40% 就判定目标跟丢。
//
// 【一个必须注意的地方】
//   这里的 NIS 用的残差是**更新之后**的（h(x_posterior)），不是教科书里
//   的"新息"（h(x_prior)）。加上阈值 0.711 恰好是 χ²(4) 的 5% 分位点
//   （95% 分位点是 9.49），所以这套判据是经验调出来的，不能按教科书的
//   卡方检验去理解。它作为"相对趋势指标"是有效的，作为绝对判据不严谨。
// =============================================================================

#include "extended_kalman_filter.hpp"

#include <numeric>

namespace tools
{
// ---- 构造：只存初值和回调 ------------------------------------------------
//   x0     ：初始状态
//   P0     ：初始协方差（对角线越大表示越不确定）
//   x_add  ：自定义的"状态加法"。因为 yaw 是周期量，直接相加会在 ±π 处跳变，
//            所以 target.cpp 传进来的 x_add 会做一次 limit_rad
ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  // data 这个 map 只给 Plotter 画曲线用，不影响滤波本身
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  data["nis"] = 0.0;
  data["nees"] = 0.0;
  data["nis_fail"] = 0.0;
  data["nees_fail"] = 0.0;
  data["recent_nis_failures"] = 0.0;
}

// ---- 预测（线性版）：没给非线性函数时，默认按 f(x) = F·x 处理 ----------------
Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

// ---- 预测（通用版）：状态转移 + 协方差传播 -----------------------------------
//   P = F·P·Fᵀ + Q   ← 不确定性随预测增长（Q 越大增长越快）
//   x = f(x)         ← 用传入的非线性函数推进状态
// 注意顺序：先算 P 再算 x。因为 P 的传播只依赖 F 和旧的 P，与 x 无关。
Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
  x = f(x);
  return x;
}

// ---- 更新（线性版）：h(x) = H·x 的简写 ---------------------------------------
Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  return update(z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract);
}

// ---- 更新（通用版）：卡尔曼增益 → 修正状态 → 修正协方差 → 健康度统计 ----------
//   z           ：观测
//   H           ：观测雅可比（h 对 x 的偏导）
//   R           ：观测噪声协方差
//   h           ：观测方程（状态 → 观测空间）
//   z_subtract  ：自定义的"观测减法"，同样是为了处理角度周期量
Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  Eigen::VectorXd x_prior = x;  // 保存先验，最后算 NEES 用

  // 卡尔曼增益 K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹
  // 含义：观测越准（R 小）→ K 越大 → 更相信观测；预测越准（P 小）→ K 越小 → 更相信模型
  Eigen::MatrixXd K = P * H.transpose() * (H * P * H.transpose() + R).inverse();

  // 协方差的 Joseph 形式更新（比 (I-KH)P 更稳定，能保证对称正定）
  // Stable Compution of the Posterior Covariance
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  P = (I - K * H) * P * (I - K * H).transpose() + K * R * K.transpose();

  // 状态修正：x = x + K·(z - h(x))
  // 注意 x_add 是自定义的加法，会处理角度回绕
  x = x_add(x, K * z_subtract(z, h(x)));

  /// 卡方检验
  // 【注意】这里的残差是用**更新后**的 x 算的（下面 h(x) 用的是新的 x），
  // 所以它比教科书里的"新息"小，阈值 0.711 也是按这个口径经验调出来的
  Eigen::VectorXd residual = z_subtract(z, h(x));
  // 新增检验
  Eigen::MatrixXd S = H * P * H.transpose() + R;  // 这里 P 也已经是后验协方差
  double nis = residual.transpose() * S.inverse() * residual;   // 观测层面的偏差
  double nees = (x - x_prior).transpose() * P.inverse() * (x - x_prior);  // 状态层面的修正量

  // 卡方检验阈值（自由度=4，取置信水平95%）
  // 【实际上】0.711 是 χ²(4) 的 5% 分位点，95% 分位点是 9.49。
  // 配合上面的"后验残差"口径才勉强自洽，不要按字面理解成 95% 置信水平
  constexpr double nis_threshold = 0.711;
  constexpr double nees_threshold = 0.711;

  if (nis > nis_threshold) nis_count_++, data["nis_fail"] = 1;
  if (nees > nees_threshold) nees_count_++, data["nees_fail"] = 1;
  total_count_++;
  last_nis = nis;

  // 滑动窗口记录最近 window_size 次是否失败，Tracker 用它判断"是否长期跟不准"
  recent_nis_failures.push_back(nis > nis_threshold ? 1 : 0);

  if (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }

  // 算最近失败率（只用于写进 data 供绘图，Tracker 自己会再算一次）
  int recent_failures = std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  double recent_rate = static_cast<double>(recent_failures) / recent_nis_failures.size();

  data["residual_yaw"] = residual[0];
  data["residual_pitch"] = residual[1];
  data["residual_distance"] = residual[2];
  data["residual_angle"] = residual[3];
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;

  return x;
}

}  // namespace tools
