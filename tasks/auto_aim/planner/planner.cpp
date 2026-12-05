// ============================================================================
// planner.cpp —— MPC 规划器（TinyMPC 封装）
//
// ★ 这个文件只在标准串口云台的三个程序里被使用：
//     standard_mpc / auto_aim_debug_mpc / auto_buff_debug_mpc
//   CAN 底盘的步兵走的是 Aimer，不经过这里。
//
// 它解决的问题可以一句话概括：
//   「目标在未来 1 秒内的理想角度轨迹我已经算出来了（center_differential），
//     现在请给我一条**平滑、加速度受限、可执行**的轨迹去跟随它。」
//
// 完整流程（plan() 的五步）：
//   1) 粗算飞行时间：取最近的装甲板，用弹道解算得到 fly_time
//   2) 生成参考轨迹：把目标状态向前推 HORIZON 步，每步算一次理想 yaw/pitch，
//      再用中心差分求角速度 → 得到 4×100 的参考矩阵 traj
//   3) 解 yaw：以 traj 的前两行为 Xref，跑一次 TinyMPC
//   4) 解 pitch：同样，后两行
//   5) 取**中间那一列**（HALF_HORIZON = 50）作为输出，外加开火判断
//
// 注意第 5 步：算 100 步只输出第 50 步。那 100 步的作用不是「滚动优化」，
// 而是「让中间那个点被前后的约束和平滑项拉得更合理」。换句话说，这个 MPC
// 实际做的是**轨迹平滑 + 加速度限幅**，不是经典意义上的 receding horizon 控制。
// ============================================================================

#include "planner.hpp"

#include <vector>

#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace auto_aim
{
// ---------------------------------------------------------------------------
// 构造：读参数 + 建两个求解器
//
// 注意这些参数和 Aimer 用的是**同一套 yaml 键**（yaw_offset / decision_speed /
// high_speed_delay_time 等），所以同一个配置文件既能驱动 Aimer 也能驱动 Planner。
// 好处是不用维护两份配置，坏处是「给 Aimer 调的参数会被 Planner 继承」，
// 两者对同一个名字的期望值未必一致。
// ---------------------------------------------------------------------------
Planner::Planner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  // 两个角度偏移，配置里是度，这里转弧度。
  // 用途是补偿「相机光轴 ≠ 枪管轴线」的安装误差，也就是手眼标定残差。
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  // decision_speed 是「高速/低速」的分界线（目标角速度），
  // 用来选下面两个延迟补偿中的哪一个。和 Aimer 里的用法完全一致。
  decision_speed_ = tools::read<double>(yaml, "decision_speed");
  high_speed_delay_time_ = tools::read<double>(yaml, "high_speed_delay_time");
  low_speed_delay_time_ = tools::read<double>(yaml, "low_speed_delay_time");

  setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);
}

// ---------------------------------------------------------------------------
// plan(Target, bullet_speed)：核心入口
// ---------------------------------------------------------------------------
Plan Planner::plan(Target target, double bullet_speed)
{
  // 0. Check bullet speed
  // 弹速异常（下位机还没发、或者发错）时兜底成 22 m/s。
  // 22 是步兵/英雄的典型值，所以这个兜底能让程序「至少还能打」。
  // 但注意它**不报警**——弹速真的坏掉时，你会看到一个「工作正常但总是打偏」的视觉。
  if (bullet_speed < 10 || bullet_speed > 25) {
    bullet_speed = 22;
  }

  // 1. Predict fly_time
  // 取**水平距离最近**的那块装甲板，用它算飞行时间。
  // 注意 xyza.head<2>().norm() 是水平距离 √(x²+y²)，不是斜距。
  // 选最近的板是合理的：子弹最先到达它，而且它通常正对镜头。
  Eigen::Vector3d xyz;
  auto min_dist = 1e10;
  for (auto & xyza : target.armor_xyza_list()) {
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      xyz = xyza.head<3>();
    }
  }
  // 弹道解算得到飞行时间，然后把目标状态预测到「子弹到达的时刻」。
  // 注意这一步修改的是**参数 target**（按值传入，所以是本地副本），
  // 调用方的 Target 不受影响。
  auto bullet_traj = tools::Trajectory(bullet_speed, min_dist, xyz.z());
  target.predict(bullet_traj.fly_time);

  // 2. Get trajectory
  // 先算出一个「基准 yaw」（yaw0），再以它为原点生成相对轨迹。
  // 为什么要相对：yaw 在 ±π 处会跳变，直接对绝对值做 MPC 会在跳变点产生巨大误差。
  // 减掉 yaw0 之后，整条轨迹都在 0 附近，就没这个问题了。
  double yaw0;
  Trajectory traj;
  try {
    yaw0 = aim(target, bullet_speed)(0);
    traj = get_trajectory(target, yaw0, bullet_speed);
  } catch (const std::exception & e) {
    // 弹道无解（目标太远/太近/弹速不合理）时返回 control=false，
    // 上层会据此不发指令。日志里打的是弹速，方便判断是哪一类问题。
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }

  // 3. Solve yaw
  // ★★★ 这里是整条链路最值得质疑的一行 ★★★
  //
  //   x0 << traj(0, 0), traj(1, 0);
  //
  // traj 是**参考轨迹**，不是云台的实际状态。也就是说初值被设成
  // 「理想轨迹的第 0 个点」——等价于假设「云台此刻完美地待在参考轨迹上」。
  //
  // MPC 的全部价值在于「从当前真实状态出发，向参考轨迹收敛」。初值一旦
  // 等于参考的第一个点，求解出来的就是参考轨迹本身的平滑版本，
  // 与云台实际在哪毫无关系。ADC（ADMM）迭代再多次也只是在平滑一条已知曲线。
  //
  // 这解释了 std_vision README 里那句「其输入不包含云台的实际状态」。
  // 改法只要一行（standard_mpc.cpp 里已经有 gimbal.state()）：
  //   auto gs = gimbal.state();
  //   x0 << tools::limit_rad(gs.yaw - yaw0), gs.yaw_vel;
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);

  // Xref 直接整个赋值给求解器的内部工作区。
  // 注意这里拿的是 yaw_solver_->work 这个**内部指针**——TinyMPC 没有封装
  // 「设置参考轨迹」的接口，只能这么穿透访问。所以 TinyMPC 升级时会直接编不过。
  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  tiny_solve(yaw_solver_);

  // 4. Solve pitch
  // 和 yaw 完全同构，只是取 traj 的第 2、3 行（pitch 和 pitch_vel）。
  // 两个轴分开解 = 忽略了二轴耦合（真实云台的 yaw 运动会带来 pitch 的
  // 科氏项和离心项）。代价是精度，收益是问题规模从 4 状态降到 2 状态，求解飞快。
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  tiny_solve(pitch_solver_);

  Plan plan;
  plan.control = true;

  // 5. 取中间列作为输出
  //
  // ★ 注意 target_yaw 和 target_pitch 的写法**不对称**：
  //     target_yaw   = traj(0, HH) + yaw0    ← 加回基准
  //     target_pitch = traj(2, HH)            ← 不加任何偏移
  //   这是因为 get_trajectory 里 traj 第 0 行存的是「相对 yaw0 的偏差」，
  //   而第 2 行存的是「绝对 pitch」。两个语义不一样，所以一个加一个不加。
  //   读这段代码时如果没注意到这个不对称，会以为 pitch 漏加了偏移。
  plan.target_yaw = tools::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  // MPC 的解：位置 + 速度 + 加速度，全部取中间那一列。
  // x(0,·)=位置 x(1,·)=速度 u(0,·)=输入（即加速度）
  plan.yaw = tools::limit_rad(yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
  plan.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);

  plan.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  plan.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  plan.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);

  // ---- 开火判断 ----
  // 思路挺巧：看「20ms 之后（HALF_HORIZON + 2），MPC 解的轨迹和参考轨迹
  // 差多少」。如果偏差小于 fire_thresh_，说明规划器跟得很紧、云台「来得及」，
  // 就允许开火。
  //
  // 两个问题：
  //   1) shoot_offset_ = 2 是**硬编码**的，2 个 DT = 20ms。
  //      真实开火延迟（拨弹电机 + 摩擦轮 + 弹丸出膛）通常在 30~80ms，
  //      和这个 20ms 没有关系。想真的按「开火延迟」补偿，得把它做成配置项
  //      并用实测值。
  //   2) 注意这里的数学：traj(0,·) 是相对 yaw 偏差，而 x(0,·) 也是相对的，
  //      所以两者可以直接相减——这一点是对的。但 pitch 那边 traj(2,·) 是绝对、
  //      x(0,·) 也是绝对，同样可比。所以偏移量的语义在两边一致，没有 bug。
  //      只是「用预测误差代替瞄准误差」这个近似的物理意义比较弱：
  //      它衡量的是「规划器和参考轨迹的一致程度」，而不是「枪口指向目标的程度」。
  auto shoot_offset_ = 2;
  plan.fire =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  return plan;
}

// ---------------------------------------------------------------------------
// plan(optional<Target>, bullet_speed)：带延迟补偿的重载
//
// 这才是外部实际调用的版本（standard_mpc.cpp 里传的是 optional）。
// 它做两件事：
//   1) 按目标角速度选一个延迟补偿时间（高速目标补得多）
//   2) 把目标状态预测到「现在 + 延迟」的时刻，再调上面那个 plan
//
// ⚠️ 这里的基准是 **steady_clock::now()**，不是图像的时间戳。
//    也就是说，「从曝光到现在」那一段（相机传输 + 推理 + 排队，典型 10~30ms）
//    完全不在补偿范围内。它补的只是「从现在到开火」的未来一段。
//
//    正确做法需要传入图像时间戳 t，用 (now - t) + delay 作为总预测时长。
//    但 plan() 的签名里没有时间戳，所以现在做不到——这也是这套 MPC
//    和上一轮讨论的「时间轴没对上」互相叠加的地方。
// ---------------------------------------------------------------------------
Plan Planner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) return {false};

  // ekf_x()[7] 是目标**角速度**（11 维状态里的 w）。
  // 取绝对值判断「是不是在快速旋转」——小陀螺或高速横移时补得更多。
  double delay_time =
    std::abs(target->ekf_x()[7]) > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;

  auto future = std::chrono::steady_clock::now() + std::chrono::microseconds(int(delay_time * 1e6));

  // 把目标状态外推到 future 时刻。注意 predict(time_point) 是绝对时刻版本，
  // 内部会算 dt = future - 上次更新时刻。
  target->predict(future);

  return plan(*target, bullet_speed);
}

// ---------------------------------------------------------------------------
// setup_yaw_solver：建 yaw 的 QP 问题
//
// 模型是标准的**双积分器**（角度 + 角速度，输入是角加速度）：
//   A = [[1, DT], [0, 1]]      x_{k+1} = A x_k + B u_k
//   B = [[0], [DT]]
// 也就是 x = [θ, ω]，u = α，状态方程 θ' = θ + DT·ω，ω' = ω + DT·α。
// 这个模型假设「加速度直接可控」，对云台是个近似（电机有非线性、摩擦、延迟）。
//
// tiny_setup 的参数含义（按 TinyMPC 的接口）：
//   A, B, f        —— 系统矩阵、输入矩阵、仿射项（这里全是 0）
//   Q, R           —— 状态/输入权重（对角阵）
//   1.0            —— rho，ADMM 的惩罚参数（影响收敛速度）
//   2, 1           —— nx（状态维数）、nu（输入维数）
//   HORIZON        —— 预测步数（100 步 = 1 秒）
//   0              —— 是否启用输入惩罚缩放之类的开关（这里默认）
//
// ⚠️ 注意 x_min/x_max 是 ±1e17，**等于没有约束**。
//    真实云台有角速度上限（电机最大转速）、有机械限位。这里一个都没加，
//    规划出来的 yaw_vel 可能超过电机能做到的值——只不过加速度被限住了，
//    所以结果看起来「平滑」但并不「可达」。
//    要加的话，改 x_min/x_max 的第 1 行（速度那一行）即可。
// ---------------------------------------------------------------------------
void Planner::setup_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_yaw_acc = tools::read<double>(yaml, "max_yaw_acc");
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  // Q/R 从 yaml 里读成 vector，再转成对角阵。Eigen::Matrix<double,2,1> Q(Q_yaw.data())
  // 直接用指针构造固定尺寸向量——要求 yaml 里正好 2 个数，否则会读越界。
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  // 状态无约束（±1e17 相当于无穷），只约束输入（角加速度）。
  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  // 注意这里的列数是 HORIZON - 1，因为「输入」连接的是相邻两个状态，
  // 100 个状态点之间有 99 个输入。
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  // ADMM 迭代次数上限 10。对 2 状态 1 输入的小问题足够了；
  // 如果加了约束导致收敛变慢，这个值要往上调。
  yaw_solver_->settings->max_iter = 10;
}

// ---------------------------------------------------------------------------
// setup_pitch_solver：和上面**逐字重复**，只有三个配置项名不同
// （max_pitch_acc / Q_pitch / R_pitch）。
//
// 这两个函数完全可以合并成一个 setup_solver(solver, "yaw" | "pitch")，
// 通过参数拼键名。现在这样改一处要改两处，是典型的复制粘贴债。
//
// 一个不对称的地方：pitch 的真实机械限位（一般 -20°~+35°）同样没加约束。
// 而 pitch 比 yaw 更需要限位——规划出一条 -60° 的轨迹，云台根本转不过去，
// 下位机会一直顶着机械限位，甚至触发保护。
// ---------------------------------------------------------------------------
void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = 10;
}

// ---------------------------------------------------------------------------
// aim：一次「理想瞄准」，不经过 MPC
//
// 逻辑和 Aimer::aim 的核心很像：
//   1) 取水平距离最近的装甲板（和 plan 里选的是同一块）
//   2) 方位角 azim = atan2(y, x)
//   3) 弹道解算得到 pitch（注意返回时取了负号：-bullet_traj.pitch）
//
// 负号的原因：Solver 的坐标系是「x 向前、y 向左、z 向上」，pitch 正方向是抬头，
// 而 tools::Trajectory 算出来的是弹道仰角（也是抬头为正）。所以这里出现负号
// 是因为**云台的 pitch 轴方向和世界坐标的 pitch 方向相反**（多数云台是这样，
// 低头是正）。这属于「硬件约定」，改云台就要跟着改。
//
// debug_xyza：把选中的装甲板位置和朝向存到成员变量里，供调试程序画图。
//   ⚠️ 命名没有下划线后缀，和项目里其他成员变量（xxx_）不一致，容易误认为是局部变量。
// ---------------------------------------------------------------------------
Eigen::Matrix<double, 2, 1> Planner::aim(const Target & target, double bullet_speed)
{
  Eigen::Vector3d xyz;
  double yaw;
  auto min_dist = 1e10;

  for (auto & xyza : target.armor_xyza_list()) {
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      xyz = xyza.head<3>();
      yaw = xyza[3];
    }
  }
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = tools::Trajectory(bullet_speed, min_dist, xyz.z());
  // 弹道无解时抛异常，由 plan() 捕获并返回 control=false。
  // 注意这里用的是 runtime_error 而不是自定义类型，所以调用方只能靠
  // 「catch 到任何异常」来处理，没法区分「无解」和「其他错误」。
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  // yaw 加 yaw_offset_ 补偿安装误差；pitch 取负再减 pitch_offset_。
  return {tools::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

// ---------------------------------------------------------------------------
// ★ get_trajectory：生成参考轨迹（4×100）
//
// 这是整个 Planner 里最巧妙也最绕的一段。它要做的是：
//   「未来 100 个时刻（每步 10ms），目标应该在什么 yaw/pitch？变化多快？」
//
// 用**中心差分**求速度，这是关键：
//   要算第 i 步的速度，既需要第 i 步的位置，也需要第 i-1 步和第 i+1 步的位置。
//   所以循环开始前要先「退一步」，循环里再「进一步」。
//
// 具体走法（HALF_HORIZON = 50）：
//   predict(-DT * (HALF_HORIZON + 1))   ← 退到 -51 步
//   aim → yaw_pitch_last                ← 这是 -51 步的理想角度
//   predict(DT)                          ← 回到 -50 步
//   aim → yaw_pitch                     ← 这是 -50 步的理想角度
//   for i in 0..99:
//     predict(DT)                        ← 前进到 -49, -48, ...
//     aim → yaw_pitch_next               ← 下一点
//     vel = (next - last) / (2·DT)       ← 中心差分，注意是 2 倍 DT
//     traj[:, i] = [yaw - yaw0, yaw_vel, pitch, pitch_vel]
//     last ← yaw;  yaw ← next            ← 滑动
//
// 所以：
//   - traj 的第 0 行是 **相对 yaw0 的偏差**（减过了，避免 ±π 跳变）
//   - traj 的第 2 行是 **绝对 pitch**（没减）
//   这个不对称是 plan() 里 target_yaw 要加 yaw0、target_pitch 不加的原因。
//
// 两个细节：
//   1) yaw_vel 用 limit_rad 处理差值——因为 yaw 跨 ±π 时差值是 ±2π 量级，
//      不折回就会算出荒谬的角速度。pitch 不需要，因为 pitch 不会跨圈。
//   2) 每步都调用 aim() → 每步都要做一次弹道解算（Trajectory 构造函数里
//      有数值迭代）。100 步 = 100 次弹道解算 + 100 次 target.predict。
//      这是 Planner 路径的主要开销，比 MPC 求解本身贵得多。
//
// 顺带：这个循环把 target 的状态一路向前推了 100 步（1 秒）。
// 注意 target 是按引用传入的，所以**调用方的 Target 会被修改**——
// 这也解释了 plan(optional<Target>) 为什么要先拷贝一份再调用。
// ---------------------------------------------------------------------------
Trajectory Planner::get_trajectory(Target & target, double yaw0, double bullet_speed)
{
  Trajectory traj;

  // 退一步，给中心差分准备「前一个点」
  target.predict(-DT * (HALF_HORIZON + 1));
  auto yaw_pitch_last = aim(target, bullet_speed);

  // 回到轨迹起点。[0] = -HALF_HORIZON * DT -> [HALF_HORIZON] = 0
  // ↑ 作者注释：因为前面退了 51 步，现在前进 1 步，正好落在 -50 步，
  //   而 traj 的第 50 列对应「当前时刻（0）」。
  target.predict(DT);  // [0] = -HALF_HORIZON * DT -> [HHALF_HORIZON] = 0
  auto yaw_pitch = aim(target, bullet_speed);

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT);
    auto yaw_pitch_next = aim(target, bullet_speed);

    // 中心差分：(下一点 - 上一点) / (2·DT)。
    // 用中心差分而不是前向差分，精度从一阶升到二阶，
    // 代价是要多算一个点（就是上面那次「退一步」）。
    auto yaw_vel = tools::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    // 第 0 行减 yaw0 变成相对量（避免 ±π 跳变），第 2 行保持绝对 pitch。
    traj.col(i) << tools::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    // 滑动：last 前进一格，yaw_pitch 也前进一格（变成 next）
    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

}  // namespace auto_aim
