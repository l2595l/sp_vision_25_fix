// ============================================================================
// buff_target.cpp —— 打符的 EKF 实现（打符模块的算法核心）
//
// 这个文件解决一个问题：**从「每帧看到一片扇叶」推断出「圆盘在想什么」**。
//
// 思路分两层：
//
//   第一层（几何）：圆盘的位置（圆心）和朝向（方位角 + 相位角）
//            这些每帧都能直接观测到，用线性 EKF 更新。
//   第二层（运动）：圆盘转得多快、速度怎么变
//            这一层不能直接观测，只能从「相位角的变化率」间接推。
//            小符用常数（规则规定 60°/s），大符用正弦函数拟合。
//
// 两个子类的差别就在第二层：
//   SmallTarget 7 维，ω 是常数（钳在 π/3 附近）
//   BigTarget  10 维，ω = a·sin(wt+φ) + 2.09 − a（规则规定的变速曲线）
//
// ★ 全文最值得注意的三个设计：
//   1) 一次 update 里**做两次 EKF 更新**（先圆心、再扇叶），见 update()。
//   2) 「扇叶跳变」的处理：目标切换时相位会突然跳 72°，需要用 2π/5 的
//      整数倍去对齐，否则 EKF 会以为圆盘瞬间倒转了一下，见 update() 开头。
//   3) Voter 投票定方向，并且**强制把 ω 的符号改成与投票一致**。
// ============================================================================

#include "buff_target.hpp"

namespace auto_buff
{
///voter

Voter::Voter() : clockwise_(0) {}

// 每帧投一票：角度变大 +1，变小 -1。
//
// ⚠️ 两个设计上的问题：
//   1) 累计到 |50| 就停止累加，方向**永久锁死**。开局如果投反了，后面没法纠正。
//   2) 角度从 2π 跳回 0 会被判成「变小」，投一票反方向。
//      50 次的容差能吸收几次这种跳变，但如果扇叶切换频繁就会投错。
//
// 为什么还用这种土办法：角度序列的噪声大（检测偏差、切换跳变），
// 单帧的方向不可信，累积 50 帧的多数表决反而可靠。
void Voter::vote(const double angle_last, const double angle_now)
{
  if (std::abs(clockwise_) > 50) return;
  if (angle_last > angle_now)
    clockwise_--;
  else
    clockwise_++;
}

// 注意返回值只有 ±1，没有「未定」这个状态。
// 所以第一次投票之前（clockwise_ = 0）就已经返回 -1（逆时针）了——
// 这意味着**初始化时默认假设逆时针**，见 SmallTarget::init 里那个
// `SMALL_W * voter.clockwise()`。
int Voter::clockwise() { return clockwise_ > 0 ? 1 : -1; }

/// Target

// first_in_ = true 表示「还没初始化」；unsolvable_ = true 表示「状态不可用」。
// 两者初始都为 true，也就是「刚创建时完全不可用」。
Target::Target() : first_in_(true), unsolvable_(true) {};

// ---------------------------------------------------------------------------
// point_buff2world：把 buff 坐标系的点变换到世界坐标系
//
// 变换分两部分：
//   1) 旋转：R_buff2world = 由 (x[4], 0, x[5]) 构成的 ZYX 矩阵。
//      注意 ypr 的第二个分量（pitch）**恒为 0** —— 这是「圆盘竖直安装」
//      这个物理前提的体现。圆盘只会绕竖直轴转，不会前后倾。
//      而 x[4] 是圆盘法向的水平方位，x[5] 是绕法向的旋转相位。
//   2) 平移：圆心在世界系里的位置，由圆心的球坐标 (R_dis, R_pitch, R_yaw)
//      换算成直角坐标。
//
// ⚠️ 这个函数**读的是 ekf_.x，不是参数**。所以它是一个「基于当前状态」的
// 查询，不能用来在任意状态 x 处求值。这一点在 update 里 h2 的用法上有坑，
// 见那里的说明。
// ---------------------------------------------------------------------------
Eigen::Vector3d Target::point_buff2world(const Eigen::Vector3d & point_in_buff) const
{
  if (unsolvable_) return Eigen::Vector3d(0, 0, 0);
  // 用「相位」和「roll」构建 buff→world 的旋转，pitch 固定 0
  Eigen::Matrix3d R_buff2world =
    tools::rotation_matrix(Eigen::Vector3d(ekf_.x[4], 0.0, ekf_.x[5]));  // pitch = 0

  // 圆心的球坐标分量
  auto R_yaw = ekf_.x[0];
  auto R_pitch = ekf_.x[2];
  auto R_dis = ekf_.x[3];
  // 球坐标 → 直角坐标（和 tools::ypd2xyz 同一个公式，这里手写了一遍，
  // 大概是为了避免构造 vector 的开销。规范化的话应该调 tools::ypd2xyz）
  Eigen::Vector3d point_in_world =
    R_buff2world * point_in_buff + Eigen::Vector3d(
                                     R_dis * std::cos(R_pitch) * std::cos(R_yaw),
                                     R_dis * std::cos(R_pitch) * std::sin(R_yaw),
                                     R_dis * std::sin(R_pitch));
  return point_in_world;
}

bool Target::is_unsolve() const { return unsolvable_; }

// 返回 EKF 状态的**拷贝**（VectorXd 按值返回）。
// 上层（buff_aimer）用它读 x[5] 当旋转相位。拷贝 7/10 个 double，开销可忽略。
Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

/// SmallTarget

SmallTarget::SmallTarget() : Target() {}

// ---------------------------------------------------------------------------
// get_target：每帧的入口（模板方法：判断该 init 还是 update）
//
// 流程：
//   1) 没检测到 → 标记不可用，丢帧计数 +1，返回
//   2) 第一次 → init
//   3) 连续丢帧太多 → 重置（first_in_ = true，下次重新 init）
//   4) 正常 → update
//   5) 发散检测 → 重置
//
// ⚠️⚠️ 这个函数有两个关于 static 局部变量的问题，都很实在：
//
//   【问题 1·已修复】lost_cn 原来只在「>6」的分支里清零，**成功时不清零**。
//             也就是说：丢 1 帧 → 成功 100 帧 → 再丢 1 帧……累计 7 次零星丢失，
//             就会触发一次「丢失buff」重置。而语义上「丢失」应该是**连续**的。
//             后果是打符时间一长会莫名重置几次（云台突然跳一下、重新收敛）。
//             现已在成功路径末尾补上 `lost_cn = 0;`。
//
//   【问题 2】lost_cn 和 start_timestamp 都是**函数内静态变量**，
//             也就是整个程序只有一份，被所有 SmallTarget 实例共享。
//             正常比赛只创建一个对象，所以看不出来；但调试程序里同时 new 两个
//             （比如对比两组参数）就会互相干扰：A 的丢失计数会算到 B 头上。
//             而且 static 局部变量在多线程下不安全（这里的调用都在主线程，暂时没暴露）。
//
//             正确做法是把这两个变量提到类成员里去。
// ---------------------------------------------------------------------------
void SmallTarget::get_target(
  const std::optional<PowerRune> & p, std::chrono::steady_clock::time_point & timestamp)
{
  // 如果没有识别，退出函数
  static int lost_cn = 0;
  if (!p.has_value()) {
    unsolvable_ = true;
    lost_cn++;
    return;
  }

  // 注意这里取的是「相对于第一次调用时刻的累计时间」，不是「相对上一帧的间隔」。
  // 名字叫 time_gap 容易误解。而 lasttime_ 存的也是这个累计值，
  // 所以 update 里 `nowtime - lasttime_` 才是真正的两帧间隔。
  static std::chrono::steady_clock::time_point start_timestamp = timestamp;
  auto time_gap = tools::delta_time(timestamp, start_timestamp);

  // init
  if (first_in_) {
    // 初始化这一帧先标记不可用，因为 EKF 还没有可信状态，
    // 让上层这一帧不要瞄准。
    unsolvable_ = true;
    init(time_gap, p.value());
    first_in_ = false;
  }

  // 处理识别时间间隔过大
  // 阈值 6 帧 ≈ 46ms @130fps。比 buff_detector 的 LOSE_MAX(20) 严格得多。
  // 这里判断的是「检测器给不出结果」，而 buff_detector 判断的是「彻底丢目标」，
  // 两层阈值独立，改的时候别只改一处。
  if (lost_cn > 6) {
    unsolvable_ = true;
    tools::logger()->debug("[Target] 丢失buff");
    lost_cn = 0;
    first_in_ = true;
    return;
  }

  // kalman update
  unsolvable_ = false;
  update(time_gap, p.value());

  // 处理发散
  // ★ 这是「用已知的物理约束兜底」：小符的角速度规则规定就是 π/3（60°/s），
  //   如果 EKF 估出来的 ω 偏离这个值超过 10°（CV_PI/18），说明状态已经坏了，
  //   直接重置重来。
  //   比「等协方差变大再判」更直接，对小符这种速度已知的场景很有效。
  if (std::abs(ekf_.x[6]) > SMALL_W + CV_PI / 18 || std::abs(ekf_.x[6]) < SMALL_W - CV_PI / 18) {
    unsolvable_ = true;
    tools::logger()->debug("[Target] 小符角度发散spd: {:.2f}", ekf_.x[6] * 180 / CV_PI);
    first_in_ = true;
    return;
  }

  // 【已修复】成功走完一帧就清零丢失计数。
  // 原来只在"丢失超过 6 次后重置"那一支里清零，于是 lost_cn 记的是**累计**丢失次数：
  // 打符几十秒下来，零星丢帧累到 7 次就会莫名重置 —— 表现为云台突然跳一下、
  // 重新收敛。现在改成严格的"连续丢失"语义。
  // 放在函数末尾而不是开头，是为了保留"丢了 7 次后第一帧成功仍触发重置"的行为。
  lost_cn = 0;
}

// ---------------------------------------------------------------------------
// predict：EKF 的预测步
//
// A_ 是 7×7 的状态转移（离散形式）：
//   第 0 行：R_yaw  += dt·v_R_yaw      （线性，位置 = 位置 + 速度·dt）
//   第 1 行：v_R_yaw 不变               （假设圆心方位匀速——车在动时会失效）
//   第 2 行：R_pitch 不变               （圆心高度不变，合理）
//   第 3 行：R_dis   不变               （距离不变，车在动时失效）
//   第 4 行：yaw 不变                   （圆盘法向的方位：固定）
//   第 5 行：roll += dt·ω               （相位随时间推进 ← 核心）
//   第 6 行：ω 不变                     （小符匀速）
//
// 注意只有 R_yaw 和 roll 两个量在动。其余五个都是「保持不变」，
// 因为小符几秒钟内圆心不动、速度不变。这是针对场景的简化，不是通用模型。
//
// Q_ 只有左上 2×2 有值，其余全零 —— 也就是说**只有 R_yaw/v_R_yaw 这一对
// 被认为有过程噪声**，roll 和 ω 完全按确定性模型推进。
// 这对小符是对的（速度已知），代价是一旦实际速度和规则不符，滤波器不会自我纠正，
// 只能靠上面的发散检测重置。
// ---------------------------------------------------------------------------
void SmallTarget::predict(double dt)
{
  // 预测下一个状态
  // clang-format off
  A_ << 1.0,  dt, 0.0, 0.0, 0.0, 0.0, 0.0, // R_yaw
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // R_v_yaw
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // R_pitch
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // R_dis
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // yaw
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  dt, // roll
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0; // spd

  // 过程噪声协方差矩阵                            //// 调整
  // 这三个系数的含义（标准「匀加速模型」的离散化）：
  //   a = dt⁴/4、b = dt³/2、c = dt²
  // 它们来自「位置-速度」两状态在**加速度扰动**下的协方差传播：
  //   Q = v1 · [[dt⁴/4, dt³/2], [dt³/2, dt²]]
  // 其中 v1 是角加速度的方差（这里取 0.001，很小）。
  // 注意这个 Q 只作用在 R_yaw/v_R_yaw 上，其他五个状态完全没有噪声。
  auto v1 = 0.001;  // 角加速度方差
  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  Q_ << a * v1, b * v1, 0.0, 0.0, 0.0, 0.0, 0.0,
        b * v1, c * v1, 0.0, 0.0, 0.0, 0.0, 0.0,
           0.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
           0.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
           0.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
           0.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
           0.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
  // clang-format on 
  // ★ 非线性状态转移函数 f(x)：在 A_ 的线性预测之后，逐个把角度折回 (-π, π]。
  //   为什么要这一步：R_yaw / R_pitch / yaw / roll 都是角度，
  //   线性累加会越过 ±π。不折回的话，后面算「角度差」会出现 ±2π 的跳变，
  //   于是 EKF 以为状态突变了。
  //   注意这里**没有**折 x[1]（速度）和 x[6]（角速度）—— 它们不是角度。
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = A_ * x;
    x_prior[0] = tools::limit_rad(x_prior[0]);
    x_prior[2] = tools::limit_rad(x_prior[2]);
    x_prior[4] = tools::limit_rad(x_prior[4]);
    x_prior[5] = tools::limit_rad(x_prior[5]);
    return x_prior;
  };
  ekf_.predict(A_, Q_, f);
}

// ---------------------------------------------------------------------------
// init：第一次拿到目标时构造状态
//
// 状态初值（7 维）：
//   x0_[0] = 圆心的 yaw      ← 直接取观测值
//   x0_[1] = 0               ← 圆心方位速度，假设 0（车不动时正确）
//   x0_[2] = 圆心的 pitch    ← 观测
//   x0_[3] = 圆心的距离      ← 观测
//   x0_[4] = 圆盘法向方位    ← ypr[0]
//   x0_[5] = roll（相位）    ← ypr[2]
//   x0_[6] = ±SMALL_W        ← 规则规定的 60°/s，符号由 Voter 决定
//
// 注意最后一项：初始化时 Voter 还没投票（clockwise_ = 0 → 返回 -1），
// 所以**默认假设逆时针**。如果实际是顺时针，第一帧的速度就是反的，
// 要靠 update 里的 `if (voter.clockwise() * ekf_.x[6] < 0) ekf_.x[6] *= -1;` 翻回来。
// 这也是为什么 update 里要有那一行。
//
// P0_ 初始协方差：前 6 个都是 10（很大，表示「不知道」），
// 最后一个是 1e-2（很小，表示「速度很确定」）——因为 SMALL_W 是规则给定的。
// 这个不对称的初值很关键：它让滤波器一开始就信任速度、怀疑位置。
// ---------------------------------------------------------------------------
void SmallTarget::init(double nowtime, const PowerRune & p)
{
  // 初始化内部变量
  lasttime_ = nowtime;

  // 初始状态协方差矩阵
  x0_.resize(7);
  P0_.resize(7, 7);
  A_.resize(7, 7);
  Q_.resize(7, 7);
  // ⚠️ H_ 和 R_ 在这里分配了 7×7，但**从未被使用**——
  //    update 里每次都用局部的 H1/R1/H2/R2。这是死代码（而且尺寸也不对，
  //    真正的观测是 4 维和 3 维，不是 7 维）。
  H_.resize(7, 7);//z x
  R_.resize(7, 7);//z z
  // [R_yaw]
  // [v_R_yaw]
  // [R_pitch]
  // [R_dis]
  // [yaw]
  // [angle/row]
  // [spd]   w=CV_PI/6
  // ↑ 这个注释里写 CV_PI/6（30°），而实际 SMALL_W 是 CV_PI/3（60°）。
  //   大概是早期版本留下的，别被带偏。

  // clang-format off
  // 初始状态
  x0_ << p.ypd_in_world[0], 0.0, p.ypd_in_world[1], p.ypd_in_world[2],
         p.ypr_in_world[0], p.ypr_in_world[2], 
         SMALL_W * voter.clockwise();
  // 初始状态协方差矩阵
  P0_ << 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0, 10.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0, 10.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0, 10.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0, 10.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1e-2;
  // 状态转移矩阵
  // A_ 
  // 过程噪声协方差矩阵                            //// 调整
  // Q_ 
  // 测量方程矩阵
  // H_
  // 测量噪声协方差矩阵                            //// 调整
  // R_

  // clang-format on

  // 防止夹角求和出现异常值
  // x_add 是 EKF 用来做「状态相加」的自定义函数（EKF 内部更新时用 x + K·residual）。
  // 角度分量相加后必须折回，否则会累加到 ±2π 之外。
  // 注意它折的是 0/2/4/5 四个角度分量，和 predict 里的 f 完全一致——
  // 这两处**必须同步**，改一处忘了另一处就会出现「预测正常、更新后跳 2π」的怪现象。
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[0] = tools::limit_rad(c[0]);
    c[2] = tools::limit_rad(c[2]);
    c[4] = tools::limit_rad(c[4]);
    c[5] = tools::limit_rad(c[5]);
    return c;
  };
  // 创建扩展卡尔曼滤波器对象
  ekf_ = tools::ExtendedKalmanFilter(x0_, P0_, x_add);
}

// ---------------------------------------------------------------------------
// ★★★ update：一次调用做两次 EKF 更新 ★★★
//
// 这是整个打符 EKF 最精妙的设计。为什么要两次：
//
//   观测其实有两组，精度和维度都不同：
//     组 1（4 维）：[圆心 yaw, 圆心 pitch, 圆心距离, 圆盘 roll]
//                  稳定、每帧都有，但**不含目标扇叶的方位**
//     组 2（3 维）：[目标扇叶的 yaw, pitch, 距离]
//                  含目标信息，但对「扇叶是否切换」敏感，容易出离群点
//
//   先做组 1（线性，H1 是常数矩阵），让圆心和相位稳住；
//   再做组 2（非线性，用雅可比），把目标扇叶的观测融进去。
//   这样即使组 2 出现离群点，组 1 已经保证了基础状态不会崩。
//   这就是「序贯更新」（sequential update）的思路。
//
// 另外 update 开头有一段**扇叶跳变对齐**，是打符特有的处理：
// 目标切换时相位会突变 72°（2π/5），必须先把状态平移过去，
// 否则 EKF 会把它当成「圆盘瞬间倒转」而严重污染状态。
// ---------------------------------------------------------------------------
void SmallTarget::update(double nowtime, const PowerRune & p)
{
  // [R_yaw]     angle0
  // [v_R_yaw]
  // [R_pitch]   angle2
  // [R_dis]
  // [yaw]       angle4
  // [angle/row] angle5
  // [spd]   w=CV_PI/6
  const Eigen::VectorXd & R_ypd = p.ypd_in_world;  // R
  const Eigen::VectorXd & ypr = p.ypr_in_world;
  const Eigen::VectorXd & B_ypd = p.blade_ypd_in_world;  // center of blade

  // ---- 扇叶跳变对齐 ----
  // 判据：观测到的 roll 和状态里的 roll 差超过 15°（CV_PI/12）。
  // 做法：在「当前 roll + i·72°」里找一个最接近观测值的（i ∈ [-5, 5]），
  //       把状态平移过去。
  //
  // 为什么用 72° 的整数倍：5 片扇叶均匀分布，任何一片转过来，
  // 相位都恰好差 2π/5 的整数倍。所以「真实相位 + i·72°」才可能对应观测。
  //
  // 注意 i 从 -5 到 5 是 11 个值，覆盖 ±360°，其实只需 ±2 就够（±144°）。
  // 多写是为了保险，代价只是多几次比较。
  //
  // 还有一个细节：如果差值在 15°~36° 之间，i=0 就满足 <36°，修正量为 0
  // ——等于「不修正」。这是对的，因为 15°~36° 的偏差更可能是检测误差而不是切换。
  // 但如果偏差真的在 36°~72° 之间（切换了一半？），就会找错。
  // 好在物理上相位是离散跳变的（整 72°），不会出现半跳。
  if (abs(ypr[2] - ekf_.x[5]) > CV_PI / 12) {
    for (int i = -5; i <= 5; i++) {
      double angle_c = ekf_.x[5] + i * 2 * CV_PI / 5;
      if (std::fabs(angle_c - ypr[2]) < CV_PI / 5) {
        ekf_.x[5] += i * 2 * CV_PI / 5;
        break;
      }
    }
  }

  // vote判断是顺时针还是逆时针旋转
  // 注意投票比较的是**对齐后**的 roll，所以比较的是「这一帧和上一帧」的真实增量。
  voter.vote(ekf_.x[5], ypr[2]);
  // ★ 强制把角速度的符号改成与投票一致。
  //   为什么需要：初始化时默认逆时针（见 init 的说明），如果实际是顺时针，
  //   ω 的符号一开始就是错的。而 ω 在 Q_ 里没有过程噪声，
  //   光靠更新修正不了，必须主动翻符号。
  //   这是「用先验知识纠正滤波器」的典型做法。
  if (voter.clockwise() * ekf_.x[6] < 0) ekf_.x[6] *= -1;  // spd

  // 预测下一个状态
  // 用的是「这次时间 - 上次时间」，即真实的两帧间隔。
  predict(nowtime - lasttime_);

  // [R_yaw]     angle0
  // [R_pitch]   angle1
  // [R_dis]
  // [angle/row] angle3
  // [B_yaw]     angle4
  // [B_pitch]   angle5
  // [B_dis]

  /// 1.

  // [R_yaw]     angle0
  // [R_pitch]   angle1
  // [R_dis]
  // [angle/row] angle3

  // clang-format off
  // ---- 第一次更新：圆心 + 圆盘 roll（4 维，线性观测）----
  // H1 是从 7 维状态里「挑出」这 4 个分量，所以每行只有一个 1。纯线性，无雅可比。
  Eigen::MatrixXd H1{
    {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // R_yaw
    {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0}, // R_pitch
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}, // R_dis
    {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}  // roll
  };

  // R1 是这 4 个观测的噪声方差（对角阵）：
  //   角度 0.01 rad²（≈0.6° 标准差）
  //   距离 0.5 m²（≈0.7m 标准差，很宽松——单目测距确实不准）
  //   roll 0.1 rad²（≈18°？比角度宽，因为扇叶切换/倾斜会让 roll 更抖）
  Eigen::MatrixXd R1{
    {0.01, 0.0, 0.0,  0.0}, // R_yaw
    {0.0, 0.01, 0.0,  0.0}, // R_pitch
    {0.0,  0.0, 0.5,  0.0}, // R_dis
    {0.0,  0.0, 0.0,  0.1}  // roll
  };
  // clang-format on

  // 防止夹角求差出现异常值
  // 残差 = 观测 - 预测，其中第 0/1/3 个分量是角度，必须折回。
  auto z_subtract1 = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;  //4 1
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  // 观测向量：圆心的 (yaw, pitch, dis) + 圆盘的 roll
  // 注意第 4 个分量取的是 ypr[2]（roll），它和状态里的 x[5] 是同一个量。
  Eigen::VectorXd z1{{R_ypd[0], R_ypd[1], R_ypd[2], ypr[2]}};  // R_ypd roll

  ekf_.update(z1, H1, R1, z_subtract1);

  ///2.

  // [B_yaw]     angle4
  // [B_pitch]   angle5
  // [B_dis]

  // clang-format off
  // ---- 第二次更新：目标扇叶的位置（3 维，非线性观测）----
  Eigen::MatrixXd H2 = h_jacobian();  // 3*7

  // 噪声比第一次小（0.01 rad²，距离 0.5）。这里有个微妙的取舍：
  // 扇叶位置的观测其实**更准**（有明确的 4 个角点做 PnP），
  // 但它更容易因「扇叶切换」产生离群点。用较小的 R 就是「信任它，但靠第一次更新兜底」。
  Eigen::MatrixXd R2{
    {0.01, 0.0, 0.0}, // B_yaw
    {0.0, 0.01, 0.0}, // B_pitch
    {0.0,  0.0, 0.5}  // B_dis
  };
  // clang-format on

  // 定义非线性转换函数h: x -> z
  //
  // ⚠️⚠️ 这个 lambda 有写法问题：它的参数 x **只用了一半**。
  //   R_ypd 确实来自 x[0]/x[2]/x[3]，但下一行的
  //   `point_buff2world(...)` 内部读的是 **ekf_.x**，不是参数 x。
  //   也就是说 x[4]（相位）和 x[5]（roll）根本没被用上，
  //   实际用的是「当前滤波器状态」。
  //
  //   为什么现在能跑对：EKF 的 update 是先 predict（把 x 变成先验）再调 h(x_prior)，
  //   此时 ekf_.x 恰好**就是** x_prior。所以「读 ekf_.x」和「读参数 x」结果相同。
  //   但这是**隐式依赖**——如果哪天换成迭代 EKF、或者 EKF 内部用别的状态调 h，
  //   这里就会算错，而且错得很隐蔽（因为大部分时候结果一样）。
  //
  //   正确写法：把 point_buff2world 改成接受一个显式的状态向量，
  //   或者在这个 lambda 里用 x 重新算一遍旋转和平移。
  //
  //   另外 R_xyz 和 R_xyz_and_yr 两行算出来**从未使用**，是死代码。
  auto h2 = [&](const Eigen::VectorXd & x) -> Eigen::Vector3d {
    Eigen::VectorXd R_ypd{{x[0], x[2], x[3]}};
    Eigen::VectorXd R_xyz = tools::ypd2xyz(R_ypd);
    Eigen::VectorXd R_xyz_and_yr{{R_ypd[0], R_ypd[1], R_ypd[2], x[4], x[5]}};
    Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
    Eigen::VectorXd B_ypd = tools::xyz2ypd(B_xyz);
    return B_ypd;
  };

  // 防止夹角求差出现异常值
  auto z_subtract2 = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;  //6 1
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    return c;
  };

  // 观测：目标扇叶中心的球坐标（来自 Solver 的 blade_ypd_in_world）
  Eigen::VectorXd z2{{B_ypd[0], B_ypd[1], B_ypd[2]}};

  ekf_.update(z2, H2, R2, h2, z_subtract2);

  // 更新lasttime
  lasttime_ = nowtime;
  return;
}

// ---------------------------------------------------------------------------
// ★ h_jacobian：用链式法则拼出 3×7 的雅可比
//
// 这是本文件最值得学的工程技巧。要直接对
//   z = xyz2ypd( R(state)·(0,0,0.7) + 圆心(state) )
// 求 3×7 的解析雅可比，几乎不可能手推正确。作者把它拆成四步连乘：
//
//   Z(3×1) = H3(3×3) · H2(3×5) · H1(5×5) · H0(5×7) · x(7×1)
//
// 每一步都有清晰的物理含义，可以独立验证：
//
//   H0 (5×7)：从 7 维状态里挑出 5 个相关量 [R_yaw, R_pitch, R_dis, 相位, roll]
//             只是选择矩阵，没有数学内容
//   H1 (5×5)：把 (圆心 ypd, 相位, roll) 变成 (圆心 xyz, 相位, roll)
//             = blkdiag( ∂ypd2xyz/∂ypd , I₂ )，直接调用 tools::ypd2xyz_jacobian
//   H2 (3×5)：「原点 + R·(0,0,0.7)」对 [圆心xyz, 相位, roll] 求偏导
//             前 3×3 是单位阵（平移直接相加），后 2 列是 R 对两个角的偏导 × 0.7
//   H3 (3×3)：xyz → ypd 的雅可比，调用 tools::xyz2ypd_jacobian
//
// 这种「分解成可独立验证的小块」的做法，比一个 3×7 的大矩阵好维护得多。
// 以后圆盘尺寸变了（0.7 变别的），只需要改 H2 里那三处 0.7。
// ---------------------------------------------------------------------------
Eigen::MatrixXd SmallTarget::h_jacobian() const
{
  /// Z(3,1) = H3(3,3) * H2(3,5) * H1(5,5) * H0(5,7) * x(7,1)

  // clang-format off
  // H0：从 7 维里挑 5 维（R_yaw, R_pitch, R_dis, 相位=x[4]?, roll=x[5]）
  // 注意第 4 行挑的是 x[4]（yaw），第 5 行挑的是 x[5]（roll）
  Eigen::MatrixXd H0{
    {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}
  };// 5*7

  // H1：球坐标 → 直角坐标的雅可比（3×3），拼成 5×5 的块对角
  Eigen::VectorXd R_ypd{{ekf_.x[0], ekf_.x[2], ekf_.x[3]}};
  Eigen::MatrixXd H_ypd2xyz = tools::ypd2xyz_jacobian(R_ypd);  // 3*3
  Eigen::MatrixXd H1{
    {H_ypd2xyz(0, 0), H_ypd2xyz(0, 1), H_ypd2xyz(0, 2), 0.0, 0.0},
    {H_ypd2xyz(1, 0), H_ypd2xyz(1, 1), H_ypd2xyz(1, 2), 0.0, 0.0},
    {H_ypd2xyz(2, 0), H_ypd2xyz(2, 1), H_ypd2xyz(2, 2), 0.0, 0.0},
    {            0.0,             0.0,             0.0, 1.0, 0.0},
    {            0.0,             0.0,             0.0, 0.0, 1.0}
  };// 5*5

  // H2：扇叶位置 = 圆心xyz + R(yaw, roll)·(0,0,0.7) 对 [圆心xyz, yaw, roll] 求偏导
  //
  // 前 3 列是单位阵（平移项），后两列是对两个转角的偏导。
  // 注意 H2 里那些 0.7 —— 它就是圆盘半径，和 OBJECT_POINTS 里
  // 「扇叶中心在 (0,0,0.7)」是同一个数。改尺寸必须三处一起改：
  //   1) OBJECT_POINTS（buff_solver.hpp）
  //   2) 这里的 0.7（共 5 处）
  //   3) buff_aimer.cpp 里 point_buff2world 的 (0,0,0.7)
  //
  // 这些偏导的具体形式来自对 R(yaw,0,roll)·(0,0,0.7) 求导后展开，
  // 其中 sin_roll / cos_roll 的符号比较容易抄错——如果打符总是「偏高/偏低」，
  // 第一件事就是验证这三行。
  // double pitch = 0;
  double yaw = ekf_.x[4];
  double roll = ekf_.x[5];
  double cos_yaw = cos(yaw);
  double sin_yaw = sin(yaw);
  double cos_roll = cos(roll);
  double sin_roll = sin(roll);
  Eigen::MatrixXd H2{
    {1.0, 0.0, 0.0, 0.7 * cos_yaw * sin_roll,  0.7 * sin_yaw * cos_roll},
    {0.0, 1.0, 0.0, 0.7 * sin_yaw * sin_roll, -0.7 * cos_yaw * cos_roll},
    {0.0, 0.0, 1.0,                      0.0,           -0.7 * sin_roll}
  };// 3*5

  // H3：xyz → ypd 的雅可比（3×3）
  // 注意它用的是「当前状态预测出的扇叶位置」处的雅可比——
  // 这是 EKF 的标准做法（在预测点线性化），但意味着它**依赖 ekf_.x 的当前值**，
  // 和 point_buff2world 一样不是纯函数。
  Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  Eigen::MatrixXd H3 = tools::xyz2ypd_jacobian(B_xyz);// 3*3
  // clang-format on

  return H3 * H2 * H1 * H0;  // 3*7

  // 下面这段是被注释掉的 h(x) 草稿，和 update 里那个 h2 内容一样。
  // 留在这里大概是写 Jacobian 时为了对照。
  // auto h2 = [&](const Eigen::VectorXd & x) -> Eigen::Vector3d {
  //   Eigen::VectorXd R_ypd{{x[0], x[2], x[3]}};
  //   Eigen::VectorXd R_xyz = tools::ypd2xyz(R_ypd);
  //   Eigen::VectorXd R_xyz_and_yr{{R_ypd[0], R_ypd[1], R_ypd[2], x[4], x[5]}};
  //   Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  //   Eigen::VectorXd B_ypd = tools::xyz2ypd(B_xyz);
  //   return B_ypd;
  // };
}

/// BigTarget

// 构造函数里给 RansacSineFitter 传了四个参数：
//   (100, 0.5, 1.884, 2.000)
// 从用法推断（找不到 RansacSineFitter 的注释）：
//   100     最多保留多少历史点
//   0.5     内点判定的阈值
//   1.884 / 2.000   角速度 w 的搜索范围（下限/上限）
// 后两个数很关键：1.884 rad/s ≈ 108°/s，2.000 rad/s ≈ 114.6°/s ——
// 大符的基准转速就在这附近（规则里约 120°/s），把搜索范围锁这么窄
// 是因为「转速是规则给定的」，不需要广搜。
BigTarget::BigTarget() : Target(), spd_fitter_(100, 0.5, 1.884, 2.000) {}

// ---------------------------------------------------------------------------
// get_target：和 SmallTarget 结构完全一样，只有发散检测不同
//
// ⚠️⚠️ 这里有一个**与 SmallTarget 不一致的地方，而且是 bug**：
//
//   SmallTarget 的发散检测里写了 `unsolvable_ = true;`
//   BigTarget   的发散检测里**没写**，只设了 `first_in_ = true`。
//
//   但 update 之前刚执行过 `unsolvable_ = false;`，所以发散时
//   unsolvable_ 仍然是 false ——**上层完全不知道状态坏了**，
//   会拿着一个明显发散的 EKF 状态去瞄准。
//
//   对比两段代码就能看出是漏写。修法：在 `first_in_ = true;` 前后加
//   `unsolvable_ = true;`。
//
// 发散判据：a ∈ [0.78, 1.045]、w ∈ [1.884, 2.0]，这里放宽到 1.5 倍区间。
// 用 1.5 倍而不是原始区间，是因为这两个参数收敛慢，太严会频繁重置。
// ---------------------------------------------------------------------------
void BigTarget::get_target(
  const std::optional<PowerRune> & p, std::chrono::steady_clock::time_point & timestamp)
{
  // 如果没有识别，退出函数
  // ⚠️ 同样的 static 问题：lost_cn 是函数内静态变量，多实例共享（清零逻辑已修）。
  //    详见 SmallTarget::get_target 的说明。而且注意：**这个 static 和
  //    SmallTarget 里那个是两份独立的变量**（不同的函数作用域），
  //    所以两个子类各自的计数不会互相污染。但同类的多个实例会。
  static int lost_cn = 0;
  if (!p.has_value()) {
    unsolvable_ = true;
    lost_cn++;
    return;
  }

  static std::chrono::steady_clock::time_point start_timestamp = timestamp;
  auto time_gap = tools::delta_time(timestamp, start_timestamp);

  // init
  if (first_in_) {
    unsolvable_ = true;
    init(time_gap, p.value());
    first_in_ = false;
  }

  // 处理识别时间间隔过大
  if (lost_cn > 6) {
    unsolvable_ = true;
    tools::logger()->debug("[Target] 丢失buff");
    lost_cn = 0;
    first_in_ = true;
    return;
  }

  // kalman update
  unsolvable_ = false;
  update(time_gap, p.value());

  // 处理发散
  // 【已修复】原来这里缺少 `unsolvable_ = true;`，而上一行刚把它置成 false，
  // 于是发散时上层完全不知道状态坏了，会拿着明显发散的 EKF 状态去瞄准。
  // 与 SmallTarget::get_target 对齐。
  if (
    ekf_.x[7] > 1.045 * 1.5 || ekf_.x[7] < 0.78 / 1.5 || ekf_.x[8] > 2.0 * 1.5 ||
    ekf_.x[8] < 1.884 / 1.5) {
    unsolvable_ = true;
    tools::logger()->debug("[Target] 大符角度发散a: {:.2f}b:{:.2f}", ekf_.x[7], ekf_.x[8]);
    first_in_ = true;
    return;
  }

  // 【已修复】同 SmallTarget：成功一帧即清零，改为严格的"连续丢失"语义
  lost_cn = 0;
}

// ---------------------------------------------------------------------------
// ★ predict：大符的预测步（10 维）
//
// 核心是把「转速」建模成一条正弦曲线：
//
//   ω(t) = a·sin(w·t + φ) + (2.09 − a)
//
//   其中 2.09 rad/s ≈ 120°/s 是大符的**基准转速**，
//   a 是速度波动的幅度（规则规定 0.78~1.045 rad/s），
//   w 是波动频率（1.884~2.000 rad/s），
//   φ 是相位（未知，需要估计）。
//
// 这个公式来自 RM 规则：大符的转速会按正弦规律在「基准 ± 幅度」之间变化。
// 把它写成 4 个参数（a, w, φ, 基准 2.09）之后，只需要估 3 个未知量。
//
// 状态向量的后 4 位就是这套模型：
//   x[6] = ω（导出量，由 a/w/φ 决定，本身不参与预测）
//   x[7] = a
//   x[8] = w
//   x[9] = φ
//
// A_ 的第 7 行（ω 那一行）写的是 ω 对 a/w/φ 的偏导，而不是「ω 的线性外推」——
// 因为 ω 不是自回归量。这解释了为什么 A_(6,6) = 0。
// ---------------------------------------------------------------------------
void BigTarget::predict(double dt)
{
  // 预测下一个状态
  // 注意 spd 取自 fit_spd_（RANSAC 拟合的结果），而不是 ekf_.x[6]。
  // 下面那行 `// double spd = ekf_.x[6];` 是被注释掉的旧方案——
  // 说明作者试过「直接用 EKF 估的速度」，后来改成「用拟合值」，大概是拟合更稳。
  double spd = fit_spd_;
  // double spd = ekf_.x[6];
  double a = ekf_.x[7];
  double w = ekf_.x[8];
  double fi = ekf_.x[9];
  // t 是「从开始计时到预测时刻」的绝对时间，而不是相对量。
  // 因为 ω(t) 是时间 t 的函数，必须有统一的原点。
  // lasttime_ 就是那个原点（相对 start_timestamp 的累计秒数）。
  double t = lasttime_ + dt;
  // clang-format off
  //
  // A_ 的各行：
  //   0 R_yaw   += dt·v_R_yaw
  //   5 roll    += voter.clockwise()·dt   ← 注意！这里的系数是**风扇方向**，不是 ω
  //              只用±1，也就是「每帧推进固定 1 弧度」？——不对，是 dt 的系数，
  //              等于每秒推进 1 弧度（57°）。这显然**不是真实转速**。
  //              真实相位推进在 f(x) 里用解析积分算（见下），A_ 这一行只是
  //              给协方差传播用的近似线性化。
  //   6 ω       由 a/w/φ 的偏导给出（sin(wt+φ)−1 对 a、t·a·cos 对 w、a·cos 对 φ）
  //   7 a       = 1（不变）
  //   8 w       = 1（不变）
  //   9 φ       = 1（不变）
  //   ↑ 也就是 a/w/φ 本身**不做任何预测**，它们是慢变量，靠观测慢慢收敛。
  A_ << 1.0,  dt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,//R_yaw
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,//v_R_yaw
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,//R_pitch
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,//R_dis
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,//yaw
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, voter.clockwise() * dt , 0.0, 0.0, 0.0,//row
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sin(w * t + fi) - 1, t * a * cos(w * t + fi), a * cos(w * t + fi),//spd
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,//a
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,//w
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;//theta
        
  // 过程噪声协方差矩阵                            //// 调整
  // v1 取 0.9，比 SmallTarget 的 0.001 大三个数量级。
  // 因为大符的速度**本来就在变**，必须给足够的过程噪声，否则滤波器跟不上。
  // 这个值如果调小，表现是「速度跟不上、总打在实际位置的后面」。
  auto v1 = 0.9;  // 角加速度方差
  auto a1 = dt * dt * dt * dt / 4;
  auto b1 = dt * dt * dt / 2;
  auto c1 = dt * dt;
  Q_ << a1 * v1, b1 * v1, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        b1 * v1, c1 * v1, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            0.0,     0.0, 0.0, 0.0, 0.0, 0.09,  0.0,  0.0,  0.0,  0.0,//row
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,// spd 0.5  1
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,// a
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,// w
            0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  1.0;// fi
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,// spd  2
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  4.0;

            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 
            // 0.0,     0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0;
  //
  // 注意 Q_ 的非零项：roll(0.09)、ω(0.5)、φ(1.0)。
  // 给 φ 这么大的噪声（1.0）说明它最难估——相位是隐变量，只能从 ω 的积分反推。
  // 下面那几行被注释掉的，是「给 a/w 也加噪声」的尝试（spd 2.0、fi 4.0），
  // 后来没启用，说明当前设置够用。

  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = x;
    x_prior[0] = tools::limit_rad(x_prior[0] + dt * x_prior[1]);
    x_prior[2] = tools::limit_rad(x_prior[2]);
    x_prior[4] = tools::limit_rad(x_prior[4]); // yaw
    // ★ 相位的预测**不是**线性累加，而是对 ω(t) 做解析积分：
    //
    //   ∫[lasttime, t] (a·sin(wτ+φ) + 2.09 − a) dτ
    //     = −a/w·cos(wt+φ) + a/w·cos(w·last+φ) + (2.09−a)·(t−last)
    //
    // 这就是下面这行的来历。注意 2.09 这个常数是**硬编码**的基准转速，
    // 和 RansacSineFitter 里的 1.884/2.0、以及 init 里的 1.942 都是同一组
    // 「大符转速规格」数字，散落在三处，改的时候要一起改。
    x_prior[5] = tools::limit_rad(x_prior[5] + voter.clockwise() * 
    (-a / w * std::cos(w * t + fi) + a / w * std::cos(w * lasttime_ + fi) + (2.09 - a) * dt)); // roll
    // ω 直接按模型算出（不是积分），因为它是 t 的显函数
    x_prior[6] = a * sin(w * t + fi) + 2.09 - a; // spd
    return x_prior;
  };
  // clang-format on
  ekf_.predict(A_, Q_, f);
}

// ---------------------------------------------------------------------------
// init：10 维状态初值
//
// 前 6 维和 SmallTarget 完全一样，后 4 维是速度模型的参数：
//   x[6] = 1.1775       ω 初值 = a·sin(0+0) + 2.09 − a = 2.09 − 0.9125 = 1.1775
//                       （φ=0 时 sin=0，所以 ω = 基准 − 幅度）
//   x[7] = 0.9125       a 初值：取规则范围 [0.78, 1.045] 的中点
//   x[8] = 1.942        w 初值：取范围 [1.884, 2.0] 的中点
//   x[9] = 0.0          φ 初值：假设 0（最乐观的假设）
//
// 这组初值是「规则规格的中点」，也就是说一开始假设符在**平均状态**，
// 靠观测慢慢收敛。旁边的注释 `//std::atan((spd - 2.09) / 0.9125 + 1`
// 是作者想「从实测速度反解 φ」的草稿，没写完，也没启用。
//
// P0_ 里 x[6]（ω）的初值方差是 **100**（远大于其他 10），
// 表示「速度完全不知道」——这是对的，因为速度要靠拟合。
// x[9]（φ）的方差 400 更大，几乎是「完全不信任」。
// ---------------------------------------------------------------------------
void BigTarget::init(double nowtime, const PowerRune & p)
{
  // 初始化内部变量
  lasttime_ = nowtime;
  // 注意这里比 SmallTarget 多一行 unsolvable_ = true。
  // 其实构造函数里已经是 true 了，这行是冗余的，但至少无害。
  unsolvable_ = true;

  // 初始状态协方差矩阵
  x0_.resize(10);
  P0_.resize(10, 10);
  A_.resize(10, 10);
  Q_.resize(10, 10);
  // 同样，H_ 和 R_ 在这里分配的尺寸（7×10 / 7×7）和实际用的
  // （4×10 / 3×10）不一致，而且从未被使用。死代码。
  H_.resize(7, 10);
  R_.resize(7, 7);

  // [R_yaw]
  // [v_R_yaw]
  // [R_pitch]
  // [R_dis]
  // [yaw]
  // [angle/row]
  // [spd]       角速度 a*sin(wt) + 2.09 - a
  // [a]         0.78-1.045
  // [w]         1.884-2.000
  // [fi]

  // clang-format off
  // 初始状态
  x0_ << p.ypd_in_world[0], 0.0, p.ypd_in_world[1], p.ypd_in_world[2],
         p.ypr_in_world[0], p.ypr_in_world[2], 
         1.1775, 0.9125, 1.942, 0.0;//std::atan((spd - 2.09) / 0.9125 + 1
  // 初始状态协方差矩阵
  P0_ << 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0, 10.0,  0.0,  0.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 100.0, 0.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 10.0,  0.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 10.0,  0.0,
          0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 400.0;
  // 状态转移矩阵
  // A_
  // 过程噪声协方差矩阵                            //// 调整
  // Q_
  // 测量方程矩阵
  // H_
  // 测量噪声协方差矩阵                            //// 调整
  // R_

  // clang-format on

  // 防止夹角求和出现异常值
  // 和 SmallTarget 相比多折了 x[9]（φ），因为 φ 也是角度。
  // 注意**没折 x[6]/x[7]/x[8]**（ω/a/w），它们不是角度。
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[0] = tools::limit_rad(c[0]);
    c[2] = tools::limit_rad(c[2]);
    c[4] = tools::limit_rad(c[4]);
    c[5] = tools::limit_rad(c[5]);
    c[9] = tools::limit_rad(c[9]);
    return c;
  };
  // 创建扩展卡尔曼滤波器对象
  ekf_ = tools::ExtendedKalmanFilter(x0_, P0_, x_add);
}

// ---------------------------------------------------------------------------
// update：和 SmallTarget 几乎一样，但多了「用 RANSAC 拟合速度曲线」这一步
//
// 注意大符的 update 里**没有** `if (voter.clockwise() * ekf_.x[6] < 0)` 那行
// 翻符号的代码 —— 因为大符的速度由正弦模型给出，符号由 a 和 sin 决定，
// 不再需要靠投票强制翻转。
// 但 predict 里 A_ 的 roll 行仍然用了 voter.clockwise()，两处不一致，
// 说明这个子类是从 SmallTarget 复制后改的，有些地方改了、有些没改。
// ---------------------------------------------------------------------------
void BigTarget::update(double nowtime, const PowerRune & p)
{
  // [R_yaw]
  // [v_R_yaw]
  // [R_pitch]
  // [R_dis]
  // [yaw]
  // [angle/row] 角度
  // [spd]       角速度 a*sin(wt) + 2.09 - a
  // [a]         0.78-1.045
  // [w]         1.884-2.000
  // [fi]
  const Eigen::VectorXd & R_ypd = p.ypd_in_world;  // R
  const Eigen::VectorXd & ypr = p.ypr_in_world;
  const Eigen::VectorXd & B_ypd = p.blade_ypd_in_world;  // center of blade

  // 处理扇叶跳变 angle/row
  // 和 SmallTarget 完全一样，见那里的详细说明
  if (abs(ypr[2] - ekf_.x[5]) > CV_PI / 12) {
    for (int i = -5; i <= 5; i++) {
      double angle_c = ekf_.x[5] + i * 2 * CV_PI / 5;
      if (std::fabs(angle_c - ypr[2]) < CV_PI / 5) {
        ekf_.x[5] += i * 2 * CV_PI / 5;
        break;
      }
    }
  }

  // vote判断是顺时针还是逆时针旋转
  voter.vote(ekf_.x[5], ypr[2]);

  // 保存「更新前的相位」，最后用来算实测速度。
  // 注意它是在 vote 之后、predict 之前取的，所以是「上一帧的状态值」。
  auto anglelast = ekf_.x[5];  ///

  // 预测下一个状态
  predict(nowtime - lasttime_);

  // [R_yaw]     angle0
  // [R_pitch]   angle1
  // [R_dis]
  // [angle/row] angle3
  // [B_yaw]     angle4
  // [B_pitch]   angle5
  // [B_dis]

  /// 1.

  // [R_yaw]     angle0
  // [R_pitch]   angle1
  // [R_dis]
  // [angle/row] angle3

  // clang-format off
  // 第一次更新：圆心 + roll（4 维）。H1 是 4×10 的选择矩阵。
  Eigen::MatrixXd H1{
    {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // R_yaw
    {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // R_pitch
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // R_dis
    {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0}  // roll
  };

  // roll 的噪声这里写 0.1，旁边注释 `1: 0.01 2:0.04` 是调参记录，
  // 说明试过 0.01 和 0.04，最终选了 0.1（更宽容）。
  Eigen::MatrixXd R1{
    {0.01, 0.0, 0.0,  0.0}, // R_yaw
    {0.0, 0.01, 0.0,  0.0}, // R_pitch
    {0.0,  0.0, 0.5,  0.0}, // R_dis
    {0.0,  0.0, 0.0, 0.1}  // roll  1: 0.01 2:0.04
  };
  // clang-format on

  // 防止夹角求差出现异常值
  auto z_subtract1 = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;  //4 1
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  Eigen::VectorXd z1{{R_ypd[0], R_ypd[1], R_ypd[2], ypr[2]}};  // R_ypd roll

  ekf_.update(z1, H1, R1, z_subtract1);

  ///2.

  // [B_yaw]     angle4
  // [B_pitch]   angle5
  // [B_dis]

  // clang-format off
  Eigen::MatrixXd H2 = h_jacobian();  // 3*10

  Eigen::MatrixXd R2{
    {0.01, 0.0, 0.0}, // B_yaw
    {0.0, 0.01, 0.0}, // B_pitch
    {0.0,  0.0, 0.5}  // B_dis
  };
  // clang-format on

  // 定义非线性转换函数h: x -> z
  // ⚠️ 和 SmallTarget 里那个 h2 有同样的问题：
  //    参数 x 只用了前一部分，point_buff2world 读的是 ekf_.x。
  //    详见 SmallTarget::update 里的说明。
  auto h2 = [&](const Eigen::VectorXd & x) -> Eigen::Vector3d {
    Eigen::VectorXd R_ypd{{x[0], x[2], x[3]}};
    Eigen::VectorXd R_xyz = tools::ypd2xyz(R_ypd);
    Eigen::VectorXd R_xyz_and_yr{{R_ypd[0], R_ypd[1], R_ypd[2], x[4], x[5]}};
    Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
    Eigen::VectorXd B_ypd = tools::xyz2ypd(B_xyz);
    return B_ypd;
  };

  // 防止夹角求差出现异常值
  auto z_subtract2 = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;  //6 1
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    return c;
  };

  Eigen::VectorXd z2{{B_ypd[0], B_ypd[1], B_ypd[2]}};

  ekf_.update(z2, H2, R2, h2, z_subtract2);

  // ---- 速度的第二步处理：RANSAC 正弦拟合 ----
  // 对ekf速度进行最小二乘拟合 ekf_.x[6] -> fitting_speed -> predict position
  //
  // 为什么要额外拟合：EKF 里的 ω 是「瞬时速度」，噪声大且只能反映当前时刻。
  // 而打符需要的是「未来几十毫秒后的速度」——这需要对速度的**变化规律**建模。
  // 用 RANSAC 拟合一条正弦曲线，就能外推到未来任意时刻。
  //
  // `ekf_.x[6] < 2.1 && >= 0` 这个条件是在过滤离群点：
  // 大符速度理论在 [0.97, 2.87] 之间（2.09 ± 1.045 的一半？），
  // 实测超过 2.1 或者为负的都当成噪声丢弃，不喂给拟合器。
  // 这个阈值的来源不明，可能是经验值。
  if (ekf_.x[6] < 2.1 && ekf_.x[6] >= 0) spd_fitter_.add_data(nowtime, ekf_.x[6]);
  spd_fitter_.fit();

  // 用拟合结果算出「当前时刻」的速度
  fit_spd_ = spd_fitter_.sine_function(
    nowtime, spd_fitter_.best_result_.A, spd_fitter_.best_result_.omega,
    spd_fitter_.best_result_.phi, spd_fitter_.best_result_.C);

  // 下面两行是纯调试代码：
  //   第一行用「相位差 / 时间差」算实测速度（可行但噪声大）
  //   第二行立刻被 `spd = fit_spd_;` 覆盖 —— 所以第一行的结果**完全没用上**。
  //   最后 `if (abs(spd) > 4) spd = 0;` 又给它加了个钳位。
  //   而 spd 是 Target 基类的 public 调试字段，没有任何地方读它。
  //   这三行可以直接删掉，不影响任何功能。
  spd = voter.clockwise() * (ekf_.x[5] - anglelast) / (nowtime - lasttime_);  // 仅供调试
  spd = fit_spd_;
  if (std::abs(spd) > 4) spd = 0;

  // 更新lasttime
  lasttime_ = nowtime;
  // 注意这里在最后把 unsolvable_ 置 false（和 SmallTarget 不同：
  // SmallTarget 是在 update 之前置的）。效果一样，但位置不一致，
  // 说明两个子类是分别写的。
  unsolvable_ = false;
  return;
}

// ---------------------------------------------------------------------------
// h_jacobian：10 维版本的雅可比
//
// 结构和 SmallTarget 的几乎一样，只有 H0 从 5×7 变成 5×10。
//
// ⚠️ 注释里的维度没更新：`// 5*7` 和 `// 3*7` 是从上面复制过来的，
//    实际是 5×10 和 3×10。不影响运行，但会误导读代码的人。
//
// 另外，H0 挑的是 x[0], x[2], x[3], x[4], x[5] —— 也就是
// 「圆心 ypd + 相位 + roll」，**完全没有用到 a/w/φ**。
// 这是对的：扇叶的**位置**只取决于相位，不取决于角速度。
// 而 a/w/φ 是通过 ω 影响「下一帧的相位」间接起作用的。
// 也就是说：观测方程对 a/w/φ 的偏导全为 0，它们只能靠「跨帧的相位变化」收敛。
// 这也解释了为什么 φ 的初值方差是 400（几乎全靠猜）。
// ---------------------------------------------------------------------------
Eigen::MatrixXd BigTarget::h_jacobian() const
{
  /// Z(3,1) = H3(3,3) * H2(3,5) * H1(5,5) * H0(5,10) * x(10,1)

  // clang-format off
  Eigen::MatrixXd H0{
    {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0}
  };// 5*7
  // ↑ 注释写 5*7，实际是 5*10

  Eigen::VectorXd R_ypd{{ekf_.x[0], ekf_.x[2], ekf_.x[3]}};
  Eigen::MatrixXd H_ypd2xyz = tools::ypd2xyz_jacobian(R_ypd);  // 3*3
  Eigen::MatrixXd H1{
    {H_ypd2xyz(0, 0), H_ypd2xyz(0, 1), H_ypd2xyz(0, 2), 0.0, 0.0},
    {H_ypd2xyz(1, 0), H_ypd2xyz(1, 1), H_ypd2xyz(1, 2), 0.0, 0.0},
    {H_ypd2xyz(2, 0), H_ypd2xyz(2, 1), H_ypd2xyz(2, 2), 0.0, 0.0},
    {            0.0,             0.0,             0.0, 1.0, 0.0},
    {            0.0,             0.0,             0.0, 0.0, 1.0}
  };// 5*5

  // H2 / H3 和 SmallTarget 完全相同（同样的 0.7、同样的 cos/sin 组合）
  // double pitch = 0;
  double yaw = ekf_.x[4];
  double roll = ekf_.x[5];
  double cos_yaw = cos(yaw);
  double sin_yaw = sin(yaw);
  double cos_roll = cos(roll);
  double sin_roll = sin(roll);
  Eigen::MatrixXd H2{
    {1.0, 0.0, 0.0, 0.7 * cos_yaw * sin_roll,  0.7 * sin_yaw * cos_roll},
    {0.0, 1.0, 0.0, 0.7 * sin_yaw * sin_roll, -0.7 * cos_yaw * cos_roll},
    {0.0, 0.0, 1.0,                      0.0,           -0.7 * sin_roll}
  };// 3*5

  Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  Eigen::MatrixXd H3 = tools::xyz2ypd_jacobian(B_xyz);// 3*3
  // clang-format on

  return H3 * H2 * H1 * H0;  // 3*7
  // ↑ 注释写 3*7，实际是 3*10

  // 同样是被注释掉的 h(x) 草稿
  // auto h2 = [&](const Eigen::VectorXd & x) -> Eigen::Vector3d {
  //   Eigen::VectorXd R_ypd{{x[0], x[2], x[3]}};
  //   Eigen::VectorXd R_xyz = tools::ypd2xyz(R_ypd);
  //   Eigen::VectorXd R_xyz_and_yr{{R_ypd[0], R_ypd[1], R_ypd[2], x[4], x[5]}};
  //   Eigen::VectorXd B_xyz = point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  //   Eigen::VectorXd B_ypd = tools::xyz2ypd(B_xyz);
  //   return B_ypd;
  // };
}
}  // namespace auto_buff
