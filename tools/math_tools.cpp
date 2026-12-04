// ============================================================================
// math_tools.cpp —— 数学工具的实现
//
// 这个文件被全项目引用：solver 用它转欧拉角，aimer 用它算球坐标，
// cboard 用它算时间差，target 用它做 EKF 的观测雅可比。
// 出错的话影响面极广，而且都是「静默算错」型——不会崩，只是打不准。
// ============================================================================

#include "math_tools.hpp"

#include <cmath>
#include <opencv2/core.hpp>  // CV_PI

namespace tools
{
// ---------------------------------------------------------------------------
// limit_rad：把角度折回 (-π, π]
//
// 为什么用 while 而不是 fmod：输入可能超出好几圈（比如累加了很多次 2π），
// while 更直观。代价是如果输入是 1e9 这种极端值会循环很多次——
// 实际调用点都是「差一个 2π 以内」，所以无所谓。
//
// 注意边界是**左开右闭**：-π 会被折成 +π。这个约定和 Solver 里的 yaw 表示一致。
// ---------------------------------------------------------------------------
double limit_rad(double angle)
{
  while (angle > CV_PI) angle -= 2 * CV_PI;
  while (angle <= -CV_PI) angle += 2 * CV_PI;
  return angle;
}

// ---------------------------------------------------------------------------
// eulers：四元数 → 欧拉角（通用实现，支持任意旋转轴顺序）
//
// 这不是手推的公式，是从 evbernardes/quaternion_to_euler 移植的通用算法
// （hpp 里标了出处）。它把「绕哪三个轴、按什么顺序」参数化了，
// 所以同一个函数能处理 ZYX / XYZ / ZXZ 等全部 12 种组合。
//
// 参数语义（这是最容易搞错的地方）：
//   axis0/axis1/axis2 —— 轴的编号，x=0, y=1, z=2
//   extrinsic = false（默认，本项目用的就是这个）
//      表示**内旋（intrinsic）**：每次绕「旋转后的新轴」转。
//      例如 axis0=2, axis1=1, axis2=0 的意思是：先绕 z 转，再绕新的 y 转，最后绕新的 x 转。
//      这就是航空里常说的 yaw-pitch-roll（ZYX）。
//   extrinsic = true
//      表示**外旋（extrinsic）**：绕固定的世界轴转。
//
// 两者可以互换：intrinsic 的 ZYX 等价于 extrinsic 的 XYZ，只是顺序反过来。
// 所以函数第一行在 extrinsic 时把 axis0/axis2 对调，把两种情形统一成一套公式。
//
// 两个数学概念：
//   proper Euler angles（is_proper = true）：首尾轴相同，如 ZXZ
//   Tait-Bryan angles（is_proper = false）：三个轴都不同，如 ZYX
// 本项目用的是后者（axis 2,1,0 → 三个轴互不相同）。
// 两者公式不同，所以代码里分了两支。
// ---------------------------------------------------------------------------
Eigen::Vector3d eulers(Eigen::Quaterniond q, int axis0, int axis1, int axis2, bool extrinsic)
{
  // 外旋 → 转成等价的内旋，省掉一套公式
  if (!extrinsic) std::swap(axis0, axis2);

  auto i = axis0, j = axis1, k = axis2;
  // 首尾轴相同 → proper Euler（如 ZXZ）；否则 → Tait-Bryan（如 ZYX）
  auto is_proper = (i == k);
  // proper 情形下把 k 换成「第三轴」，于是 i/j/k 变成三个互不相同的轴
  if (is_proper) k = 3 - i - j;
  // sign 是 ±1，用来处理轴顺序的手性（比如 XYZ 和 XZY 差一个符号）
  auto sign = (i - j) * (j - k) * (k - i) / 2;

  double a, b, c, d;
  // Eigen 的 coeffs() 顺序是 (x, y, z, w)，和构造函数 (w, x, y, z) 相反。
  // 这里用 [3] 取 w，[i] 取第 i 个虚部，正是利用了这一点。
  Eigen::Vector4d xyzw = q.coeffs();
  if (is_proper) {
    a = xyzw[3];
    b = xyzw[i];
    c = xyzw[j];
    d = xyzw[k] * sign;
  } else {
    // Tait-Bryan 的公式：把四元数分量两两组合，构造出辅助量
    a = xyzw[3] - xyzw[j];
    b = xyzw[i] + xyzw[k] * sign;
    c = xyzw[j] + xyzw[3];
    d = xyzw[k] * sign - xyzw[i];
  }

  Eigen::Vector3d eulers;
  // 中间那个角（pitch）的余弦关系：cos(θ) = 2(a²+b²)/n² - 1
  // 用 acos 求出来，所以 θ 落在 [0, π]，这也决定了后面要分「正常」和「万向锁」两种情况。
  auto n2 = a * a + b * b + c * c + d * d;
  eulers[1] = std::acos(2 * (a * a + b * b) / n2 - 1);

  // 首尾两个角由「半角和」与「半角差」给出——
  // 这是欧拉角公式的共同结构：两个角分别对应和与差。
  auto half_sum = std::atan2(b, a);
  auto half_diff = std::atan2(-d, c);

  // ---- 万向锁（gimbal lock）处理 ----
  // 当中间角 θ 接近 0 或 π 时，首尾两个轴会重合，两个角无法唯一确定
  // （只能确定它们的和或差）。此时把其中一个角固定为 0，另一个取 2 倍半角和/差。
  // 这就是为什么欧拉角不能用于表示连续旋转——本项目的姿态传递全用四元数，
  // 只有当需要「给人类看」或者「算 yaw/pitch 偏差」时才转成欧拉角。
  auto eps = 1e-7;
  auto safe1 = std::abs(eulers[1]) >= eps;
  auto safe2 = std::abs(eulers[1] - CV_PI) >= eps;
  auto safe = safe1 && safe2;
  if (safe) {
    eulers[0] = half_sum + half_diff;
    eulers[2] = half_sum - half_diff;
  } else {
    if (!extrinsic) {
      eulers[0] = 0;
      if (!safe1) eulers[2] = 2 * half_sum;
      if (!safe2) eulers[2] = -2 * half_diff;
    } else {
      eulers[2] = 0;
      if (!safe1) eulers[0] = 2 * half_sum;
      if (!safe2) eulers[0] = 2 * half_diff;
    }
  }

  for (int i = 0; i < 3; i++) eulers[i] = limit_rad(eulers[i]);

  // proper Euler 的「收尾修正」：
  //   proper 情形的第二角范围是 [0, π]，而 Tait-Bryan 是 [-π/2, π/2]，
  //   所以这里减去 π/2 把值域平移过去；
  //   第三角同时要乘上手性符号。
  if (!is_proper) {
    eulers[2] *= sign;
    eulers[1] -= CV_PI / 2;
  }

  // 把外旋时对调过的顺序换回来，保证输出顺序和调用者给的 axis 顺序一致
  if (!extrinsic) std::swap(eulers[0], eulers[2]);

  return eulers;
}

// 旋转矩阵版本：先转成四元数再走上面那套。多一次转换，但省下一整套公式。
Eigen::Vector3d eulers(Eigen::Matrix3d R, int axis0, int axis1, int axis2, bool extrinsic)
{
  Eigen::Quaterniond q(R);
  return eulers(q, axis0, axis1, axis2, extrinsic);
}

// ---------------------------------------------------------------------------
// rotation_matrix：欧拉角 → 旋转矩阵，固定 ZYX 顺序
//
// 输入 ypr 是 [yaw, pitch, roll]，对应 R = Rz(yaw) · Ry(pitch) · Rx(roll)。
//
// 展开后的矩阵就是这个样子（第三行只有三项非零，是 ZYX 的特征）：
//     [ cy·cp,  cy·sp·sr - sy·cr,  cy·sp·cr + sy·sr ]
//     [ sy·cp,  sy·sp·sr + cy·cr,  sy·sp·cr - cy·sr ]
//     [ -sp,    cp·sr,             cp·cr            ]
//
// 注意 ypr[2] 是 roll、ypr[1] 是 pitch、ypr[0] 是 yaw——**倒序存放**。
// 这个约定贯穿全项目（Solver、Aimer 都这么用），改的时候要全线一起改。
// ---------------------------------------------------------------------------
Eigen::Matrix3d rotation_matrix(const Eigen::Vector3d & ypr)
{
  double roll = ypr[2];
  double pitch = ypr[1];
  double yaw = ypr[0];
  double cos_yaw = cos(yaw);
  double sin_yaw = sin(yaw);
  double cos_pitch = cos(pitch);
  double sin_pitch = sin(pitch);
  double cos_roll = cos(roll);
  double sin_roll = sin(roll);
  // clang-format off
    Eigen::Matrix3d R{
      {cos_yaw * cos_pitch, cos_yaw * sin_pitch * sin_roll - sin_yaw * cos_roll, cos_yaw * sin_pitch * cos_roll + sin_yaw * sin_roll},
      {sin_yaw * cos_pitch, sin_yaw * sin_pitch * sin_roll + cos_yaw * cos_roll, sin_yaw * sin_pitch * cos_roll - cos_yaw * sin_roll},
      {         -sin_pitch,                                cos_pitch * sin_roll,                                cos_pitch * cos_roll}
    };
  // clang-format on
  return R;
}

// ---------------------------------------------------------------------------
// xyz2ypd：直角坐标 → 球坐标（yaw, pitch, distance）
//
// 这是「世界坐标 → 云台该转多少度」这一步的核心转换，Aimer 每帧都调。
//
//   yaw      = atan2(y, x)              水平面内的方位角
//   pitch    = atan2(z, √(x²+y²))       俯仰角（不是 atan2(z, r) 里的 r 用斜边，是水平投影）
//   distance = √(x²+y²+z²)              斜距（不是水平距！）
//
// 注意 distance 是**斜距**。弹道解算需要的是这个，因为子弹飞的是斜线距离。
// 但如果要在 CAN 帧里发「水平距离」给电控，得自己再算 √(x²+y²)（见 commandgener.cpp）。
// ---------------------------------------------------------------------------
Eigen::Vector3d xyz2ypd(const Eigen::Vector3d & xyz)
{
  auto x = xyz[0], y = xyz[1], z = xyz[2];
  auto yaw = std::atan2(y, x);
  auto pitch = std::atan2(z, std::sqrt(x * x + y * y));
  auto distance = std::sqrt(x * x + y * y + z * z);
  return {yaw, pitch, distance};
}

// ---------------------------------------------------------------------------
// xyz2ypd_jacobian：xyz2ypd 的雅可比矩阵（3×3）
//
// 用途：EKF 里如果要拿「直角坐标的状态」去匹配「球坐标的观测」，
// 需要这个矩阵做线性化（H 矩阵）。
//
// 本项目的 Target 状态是**直角坐标**（cx/cy/cz），去中心化后，
// 装甲板位置也是直角坐标，所以主链路上并没有用到这个函数。
// 它是给 planner / 其他实验性代码预留的。
//
// 各偏导的含义（yaw 那行最好记）：
//   ∂yaw/∂x = -y/(x²+y²)      ∂yaw/∂y = x/(x²+y²)      ∂yaw/∂z = 0
// 即 yaw 只和水平位置有关，与高度无关——符合直觉。
// pitch 和 distance 的公式较繁，但都是标准推导，不必手推。
// ---------------------------------------------------------------------------
Eigen::MatrixXd xyz2ypd_jacobian(const Eigen::Vector3d & xyz)
{
  auto x = xyz[0], y = xyz[1], z = xyz[2];

  auto dyaw_dx = -y / (x * x + y * y);
  auto dyaw_dy = x / (x * x + y * y);
  auto dyaw_dz = 0.0;

  // 注意这里把 (z²/(x²+y²) + 1) 反复算了很多遍。
  // 设 r² = x²+y²，这一项就是 (z²+r²)/r² = d²/r²。
  // 提出来能省不少除法，但这是冷路径（不在每帧的实时链路上），所以作者没优化。
  auto dpitch_dx = -(x * z) / ((z * z / (x * x + y * y) + 1) * std::pow((x * x + y * y), 1.5));
  auto dpitch_dy = -(y * z) / ((z * z / (x * x + y * y) + 1) * std::pow((x * x + y * y), 1.5));
  auto dpitch_dz = 1 / ((z * z / (x * x + y * y) + 1) * std::pow((x * x + y * y), 0.5));

  // distance = √(x²+y²+z²)，所以 ∂d/∂x = x/d，即单位向量分量
  auto ddistance_dx = x / std::pow((x * x + y * y + z * z), 0.5);
  auto ddistance_dy = y / std::pow((x * x + y * y + z * z), 0.5);
  auto ddistance_dz = z / std::pow((x * x + y * y + z * z), 0.5);

  // clang-format off
  Eigen::MatrixXd J{
    {dyaw_dx, dyaw_dy, dyaw_dz},
    {dpitch_dx, dpitch_dy, dpitch_dz},
    {ddistance_dx, ddistance_dy, ddistance_dz}
  };
  // clang-format on

  return J;
}

// ---------------------------------------------------------------------------
// ypd2xyz：球坐标 → 直角坐标（xyz2ypd 的逆运算）
//
// 标准球坐标展开。注意这里的 pitch 是从水平面算起的仰角（不是从 z 轴算的天顶角），
// 所以用的是 cos(pitch)·cos(yaw) 而不是 sin(theta)·cos(phi)。
// ---------------------------------------------------------------------------
Eigen::Vector3d ypd2xyz(const Eigen::Vector3d & ypd)
{
  auto yaw = ypd[0], pitch = ypd[1], distance = ypd[2];
  auto x = distance * std::cos(pitch) * std::cos(yaw);
  auto y = distance * std::cos(pitch) * std::sin(yaw);
  auto z = distance * std::sin(pitch);
  return {x, y, z};
}

// ---------------------------------------------------------------------------
// ypd2xyz_jacobian：ypd2xyz 的雅可比（3×3）
//
// 这个是**有实际用途**的：Aimer 在球坐标里算完弹道（yaw/pitch/距离），
// 需要把「角度的微小变化」换算成「世界坐标的微小变化」时用得到；
// 另外 Aimer 里选择打击点、做弹道迭代也会用到这层关系。
//
// 结构很好记：每一列是「对某个球坐标变量求偏导」，
//   第 1 列（对 yaw）   = distance·cos(pitch)·(-sin(yaw), cos(yaw), 0)
//   第 2 列（对 pitch） = distance·(-sin(pitch)cos(yaw), -sin(pitch)sin(yaw), cos(pitch))
//   第 3 列（对 d）     = 单位方向向量 (cos(p)cos(y), cos(p)sin(y), sin(p))
// 第三列就是方向余弦，这是显然的：距离变化一单位，位置沿视线方向移动一单位。
// ---------------------------------------------------------------------------
Eigen::MatrixXd ypd2xyz_jacobian(const Eigen::Vector3d & ypd)
{
  auto yaw = ypd[0], pitch = ypd[1], distance = ypd[2];
  double cos_yaw = std::cos(yaw);
  double sin_yaw = std::sin(yaw);
  double cos_pitch = std::cos(pitch);
  double sin_pitch = std::sin(pitch);

  auto dx_dyaw = distance * cos_pitch * -sin_yaw;
  auto dy_dyaw = distance * cos_pitch * cos_yaw;
  auto dz_dyaw = 0.0;

  auto dx_dpitch = distance * -sin_pitch * cos_yaw;
  auto dy_dpitch = distance * -sin_pitch * sin_yaw;
  auto dz_dpitch = distance * cos_pitch;

  auto dx_ddistance = cos_pitch * cos_yaw;
  auto dy_ddistance = cos_pitch * sin_yaw;
  auto dz_ddistance = sin_pitch;

  // clang-format off
  Eigen::MatrixXd J{
    {dx_dyaw, dx_dpitch, dx_ddistance},
    {dy_dyaw, dy_dpitch, dy_ddistance},
    {dz_dyaw, dz_dpitch, dz_ddistance}
  };
  // clang-format on

  return J;
}

// ---------------------------------------------------------------------------
// delta_time：两个时刻之差，单位秒
//
// 参数顺序是 a - b，所以「a 在 b 之后」时结果为正。
// 注意它用的是 steady_clock（单调时钟），不受系统时间调整影响——
// 这是对的，不能用 system_clock。
// ---------------------------------------------------------------------------
double delta_time(
  const std::chrono::steady_clock::time_point & a, const std::chrono::steady_clock::time_point & b)
{
  std::chrono::duration<double> c = a - b;
  return c.count();
}

// ---------------------------------------------------------------------------
// get_abs_angle：两个二维向量的夹角，范围 [0, π]
//
// 用 acos(dot / (|a||b|)) 而不是 atan2(叉积, 点积)，原因是这里只关心「夹角大小」，
// 不关心方向（顺时针还是逆时针）。atan2 版本能给出带符号的角，但那是另一个函数该干的事。
//
// 零向量保护：norm() == 0 时除法会得到 nan，所以直接返回 0。
// 注意这是**浮点相等比较**，理论上应该用 < eps，但向量分量为 0 是常见情形
// （比如目标正好在正前方，y 分量为 0），所以实际影响不大。
// ---------------------------------------------------------------------------
double get_abs_angle(const Eigen::Vector2d & vec1, const Eigen::Vector2d & vec2)
{
  if (vec1.norm() == 0. || vec2.norm() == 0.) {
    return 0.;
  }
  return std::acos(vec1.dot(vec2) / (vec1.norm() * vec2.norm()));
}

// ---------------------------------------------------------------------------
// limit_min_max：把值夹在 [min, max] 之间
//
// 和 std::clamp 功能相同（C++17 才有，可能作者当时用的是 C++14）。
// 注意如果 min > max，这个实现会返回 min（因为先判 max 再判 min），
// 而 std::clamp 是未定义行为。实际调用点都保证 min < max。
// ---------------------------------------------------------------------------
double limit_min_max(double input, double min, double max)
{
  if (input > max)
    return max;
  else if (input < min)
    return min;
  return input;
}
}  // namespace tools
