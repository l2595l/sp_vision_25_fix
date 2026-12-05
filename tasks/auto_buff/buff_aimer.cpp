// ============================================================================
// buff_aimer.cpp —— 打符瞄准实现
//
// 三个函数，职责分层：
//   aim()           角度版（CAN）
//   mpc_aim()       角度 + 速度/加速度（串口）
//   get_send_angle() 公共核心：目标 → 角度
//
// aim 和 mpc_aim 前半段**逐字相同**（延迟补偿 + 换扇叶判断），
// 只在后半段分叉：一个填 io::Command，一个填 auto_aim::Plan 并多算前馈。
// 这是典型的「复制粘贴后各自演化」——改一边不会同步另一边。
// ============================================================================

#include "buff_aimer.hpp"

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"

namespace auto_buff
{
Aimer::Aimer(const std::string & config_path)
{
  auto yaml = YAML::LoadFile(config_path);
  // 两个安装偏差，配置里是度，这里转弧度。
  // 注意打符和自瞄用的是**同一批配置键名**（yaw_offset / pitch_offset），
  // 但两个类各自读一份——所以同一个 yaml 同时给两个模块用，
  // 无法给「打符」和「自瞄」配不同的偏移。如果你的打符和自瞄
  // 校准结果差很多，这里会成为问题。
  yaw_offset_ = yaml["yaw_offset"].as<double>() / 57.3;      // degree to rad
  pitch_offset_ = yaml["pitch_offset"].as<double>() / 57.3;  // degree to rad
  fire_gap_time_ = yaml["fire_gap_time"].as<double>();
  predict_time_ = yaml["predict_time"].as<double>();

  // 初始化为当前时刻，意味着「启动瞬间」不能开火，要等一个 fire_gap_time_。
  last_fire_t_ = std::chrono::steady_clock::now();
}

// ---------------------------------------------------------------------------
// aim：输出角度指令
//
// 流程：
//   1) 算总预测时长 future
//   2) get_send_angle 算出 yaw/pitch
//   3) 判断「是不是在换扇叶」→ 决定 control 和 shoot
// ---------------------------------------------------------------------------
io::Command Aimer::aim(
  auto_buff::Target & target, std::chrono::steady_clock::time_point & timestamp,
  double bullet_speed, bool to_now)
{
  io::Command command = {false, false, 0, 0};
  if (target.is_unsolve()) return command;

  // 如果子弹速度小于10，将其设为24
  // 兜底值 24 是打符时的典型弹速（比自瞄的 22 略高，因为符比较远）。
  // 同样不报警——弹速异常时表现为「能打但总是差一点」。
  if (bullet_speed < 10) bullet_speed = 24;

  auto now = std::chrono::steady_clock::now();

  // ★ 延迟补偿的核心两行：
  //   detect_now_gap = 现在 - 图像时间戳 = 检测链路已经花掉的时间
  //   future         = 该时间 + predict_time_ = 还要往后预测多久
  //
  // to_now=false 时用固定 0.1s —— 这是个「不信任时间戳」的兜底策略。
  // 什么时候用：调试时时间戳对不上、或者相机驱动换了还没标定。
  auto detect_now_gap = tools::delta_time(now, timestamp);
  auto future = to_now ? (detect_now_gap + predict_time_) : 0.1 + predict_time_;
  // 【已修复】原来这里是 `double yaw, pitch;`（未初始化）外加一个从未被读取的
  // angle_changed —— 读未初始化值是 UB（虽然结果被丢弃所以没暴露）。
  // 死变量已删除，两个输出参数显式初始化；get_send_angle 会覆盖它们。
  double yaw = 0, pitch = 0;
  if (get_send_angle(target, future, bullet_speed, to_now, yaw, pitch)) {
    command.yaw = yaw;
    // 注意负号：世界坐标系里 pitch 向上为负，而云台的正方向是低头。
    // 这和自瞄 Aimer 里的处理一致。
    command.pitch = -pitch;  //世界坐标系下的pitch向上为负
    // ---- 换扇叶判断：三段逻辑 ----
    //
    //   ① mistake_count_ > 3：已经连续 4 次角度突变 → 认定确实换扇叶了，
    //      强制接管云台（control = true）。这是「别再犹豫了」的兜底。
    //   ② 角度变化 > 5°：可能是换扇叶，先把控制权交还下位机（control = false），
    //      让电控用自己的逻辑稳住，同时计数 +1。
    //   ③ 否则：角度稳定，正常接管（control = true），计数清零。
    //
    // 为什么要「先不控制」：换扇叶瞬间角度会跳 72°，如果视觉立刻把这个
    // 跳变发下去，云台会猛地甩过去。交还控制权，下位机能用更平滑的方式过渡。
    // 但如果连续 4 帧都在跳（说明是真的换了，不是噪声），就强制接管。
    if (mistake_count_ > 3) {
      switch_fanblade_ = true;
      mistake_count_ = 0;
      command.control = true;
    } else if (std::abs(last_yaw_ - yaw) > 5 / 57.3 || std::abs(last_pitch_ - pitch) > 5 / 57.3) {
      switch_fanblade_ = true;
      mistake_count_++;
      command.control = false;
    } else {
      switch_fanblade_ = false;
      mistake_count_ = 0;
      command.control = true;
    }
    last_yaw_ = yaw;
    last_pitch_ = pitch;
  }

  // ---- 开火判断 ----
  // 换扇叶期间绝不开火（打空还浪费弹），并且把计时器重置
  // ——这样转完之后还要再等一个 fire_gap_time_ 才开第一枪，给云台留稳定时间。
  if (switch_fanblade_) {
    command.shoot = false;
    last_fire_t_ = now;
  } else if (!switch_fanblade_ && tools::delta_time(now, last_fire_t_) > fire_gap_time_) {
    command.shoot = true;
    last_fire_t_ = now;
  }

  return command;
}

// ---------------------------------------------------------------------------
// mpc_aim：角度 + 前馈
//
// 前半段和 aim() 完全相同（延迟补偿、换扇叶判断），后半段多算速度和加速度。
// 这里只讲后半段，前半段的注释见 aim()。
//
// 前馈的算法是「用两次预测的差值求导」，属于**数值微分**：
//   yaw_vel = (当前预测角度 - 上一时刻预测角度) / (2·dt)
// 其中 dt 取 predict_time_。
//
// 为什么是 2·dt：和 auto_aim::Planner::get_trajectory 里的中心差分同源——
// 这里取的是「t-dt 到 t」的差，除以 2dt 其实应该是 dt；
// 用 2dt 会让速度**偏小一半**。这个系数看起来可疑，但注释里标了
// 下面还有几行被注释掉的 limit_min_max 钳制，说明作者也是边调边试。
// ---------------------------------------------------------------------------
auto_aim::Plan Aimer::mpc_aim(
  auto_buff::Target & target, std::chrono::steady_clock::time_point & timestamp, io::GimbalState gs,
  bool to_now)
{
  // 10 个字段依次是：control, fire, target_yaw, target_pitch, yaw, yaw_vel, yaw_acc,
  //                  pitch, pitch_vel, pitch_acc
  // 注意这里给了完整的零初始化，比 aim() 里的 {false,false,0,0} 更稳妥。
  auto_aim::Plan plan = {false, false, 0, 0, 0, 0, 0, 0, 0, 0};
  if (target.is_unsolve()) return plan;

  double bullet_speed;
  // 如果子弹速度小于10，将其设为24
  if (gs.bullet_speed < 10)
    bullet_speed = 24;
  else
    bullet_speed = gs.bullet_speed;

  auto now = std::chrono::steady_clock::now();

  auto detect_now_gap = tools::delta_time(now, timestamp);
  auto future = to_now ? (detect_now_gap + predict_time_) : 0.1 + predict_time_;
  // 【已修复】同 aim()：删掉读未初始化值的死变量 angle_changed
  double yaw = 0, pitch = 0;
  if (get_send_angle(target, future, bullet_speed, to_now, yaw, pitch)) {
    plan.yaw = yaw;
    plan.pitch = -pitch;  //世界坐标系下的pitch向上为负
    if (mistake_count_ > 3) {
      switch_fanblade_ = true;
      mistake_count_ = 0;
      plan.control = true;
      // 强制接管时置 first_in_aimer_，下面会把前馈清零
      first_in_aimer_ = true;
    } else if (std::abs(last_yaw_ - yaw) > 5 / 57.3 || std::abs(last_pitch_ - pitch) > 5 / 57.3) {
      switch_fanblade_ = true;
      mistake_count_++;
      plan.control = false;

      first_in_aimer_ = true;
    } else {
      switch_fanblade_ = false;
      mistake_count_ = 0;
      plan.control = true;
    }
    last_yaw_ = yaw;
    last_pitch_ = pitch;

    // ---- 前馈计算（只在接管云台时才有意义）----
    if (plan.control) {
      if (first_in_aimer_) {
        // 刚接管：前馈清零。因为不知道上一刻云台在哪，
        // 强行给一个速度会让云台突跳。这一步是必要的保护。
        plan.yaw_vel = 0;
        plan.yaw_acc = 0;
        plan.pitch_vel = 0;
        plan.pitch_acc = 0;
        first_in_aimer_ = false;
      } else {
        auto dt = predict_time_;
        double last_yaw_mpc, last_pitch_mpc;
        // 再算一次「上一时刻」的目标角度：把 predict_time 取负，
        // 也就是「往前推 predict_time_ 秒」。两次角度一减就是变化量。
        // 注意这次调用会**再次修改 target 的状态**（predict 有副作用），
        // 所以算完之后 target 已经不是「future 时刻」的状态了。
        // 后面的代码没有再用 target，所以安全，但这属于隐式副作用。
        get_send_angle(
          target, predict_time_ * -1, bullet_speed, to_now, last_yaw_mpc, last_pitch_mpc);
        // 速度：角度差 / (2·dt)。
        // ⚠️ 用 2·dt 会让结果偏小一半（两次采样间隔实际是 dt）。
        //    也可能作者是想模仿「中心差分」，但中心差分需要 t-dt 和 t+dt 两点，
        //    而这里只有 t-dt 和 t 两点，所以正确分母应该是 dt。
        plan.yaw_vel = tools::limit_rad(yaw - last_yaw_mpc) / (2 * dt);
        // plan.yaw_vel = tools::limit_min_max(plan.yaw_vel, -6.28, 6.28);
        // ⚠️ 加速度的公式更可疑：
        //    (yaw - gs.yaw) - (gs.yaw - last_yaw_mpc)
        //    第一项是「目标角 - 实测角」，第二项是「实测角 - 上一目标角」。
        //    两个不同来源的量相减，物理意义很模糊。
        //    更常见的写法是 (yaw - 2·gs.yaw + last_yaw_mpc) / dt²，
        //    也就是标准的二阶差分——恰好等于上面这个式子展开。所以数学上是对的，
        //    但它混合了「目标」和「实测」，得到的是「目标加速度 + 跟踪误差加速度」。
        plan.yaw_acc = (tools::limit_rad(yaw - gs.yaw) - tools::limit_rad(gs.yaw - last_yaw_mpc)) /
                       std::pow(dt, 2);
        // plan.yaw_acc = tools::limit_min_max(plan.yaw_acc, -50, 50);

        // ⚠️ pitch 的两个公式和 yaw **不对称**：
        //    yaw   : (yaw - gs.yaw) - (gs.yaw - last_yaw)
        //    pitch : (-pitch) - gs.pitch - (gs.pitch + last_pitch)
        //  展开后 pitch 是 -pitch - 2·gs.pitch - last_pitch，
        //  而 yaw 是 yaw - 2·gs.yaw + last_yaw。
        //  最后一项的符号相反。考虑到 pitch 整体取了负号（向上为负），
        //  这可能是为了对齐符号，但更可能是手写时抄错了一处。
        //  如果 MPC 的 pitch 前馈效果不对，这里是第一个要查的地方。
        plan.pitch_vel = tools::limit_rad(-pitch + last_pitch_mpc) / (2 * dt);
        // plan.pitch_vel = tools::limit_min_max(plan.pitch_vel, -6.28, 6.28);
        plan.pitch_acc = (-pitch - gs.pitch - (gs.pitch + last_pitch_mpc)) / std::pow(dt, 2);
        // plan.pitch_acc = tools::limit_min_max(plan.pitch_acc, -100, 100);
      }
    }
  }

  // 开火逻辑和 aim() 完全相同
  if (switch_fanblade_) {
    plan.fire = false;
    last_fire_t_ = now;
  } else if (!switch_fanblade_ && tools::delta_time(now, last_fire_t_) > fire_gap_time_) {
    plan.fire = true;
    last_fire_t_ = now;
  }

  return plan;
}

// ---------------------------------------------------------------------------
// get_send_angle：目标 → 角度（打符的核心算法）
//
// 这是一个**两轮迭代**的弹道解算，因为存在循环依赖：
//   想算角度 → 要知道打多远 → 要知道打多远 → 要知道目标在哪 → 要知道飞多久
//   而飞行时间又取决于距离。
//
// 做法：
//   第 1 轮：先按当前位置算距离 d，解弹道得到 fly_time0
//   第 2 轮：把目标预测到「当前位置 + fly_time0」，再算一次距离和解弹道
//   检查：两轮的飞行时间差 < 10ms 才认为收敛，否则放弃（返回 false）
//
// 这和自瞄 Aimer 里的做法同源，但多了一个「只迭代两次就停止」的判断——
// 自瞄那边是固定迭代 2~3 次。
// ---------------------------------------------------------------------------
bool Aimer::get_send_angle(
  auto_buff::Target & target, const double predict_time, const double bullet_speed,
  const bool to_now, double & yaw, double & pitch)
{
  // 考虑detecor所消耗的时间，此外假设aimer的用时可忽略不计
  // 如果 to_now 为 true，则根据当前时间和时间戳预测目标位置,deltatime = 现在时间减去当时照片时间，加上0.1
  //
  // 注意 predict_time 这个参数**已经包含了 detect_now_gap**（调用方算好的），
  // 所以这里直接用它预测就行。但参数名容易让人以为只是「提前量」。
  target.predict(predict_time);
  // std::cout << "gap: " << detect_now_gap << std::endl;
  // ekf_x()[5] 是状态里的「旋转相位角」（5 个扇叶、每片 72°）。
  // 这里赋值给成员 angle，但**之后没有任何地方用它**——纯调试遗留。
  angle = target.ekf_x()[5];

  // 计算目标点的空间坐标
  // ★ 硬编码 (0, 0, 0.7)：打的是扇叶中心（z=0.7m 是圆盘半径）。
  //   注意和 buff_solver 里的 blade_xyz_in_buff 是同一个常数，两处必须一致。
  //   想改成打扇叶上沿（比如打中心容易擦边），改这里。
  auto aim_in_world = target.point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  double d = std::sqrt(aim_in_world[0] * aim_in_world[0] + aim_in_world[1] * aim_in_world[1]);
  double h = aim_in_world[2];

  // 创建弹道对象
  tools::Trajectory trajectory0(bullet_speed, d, h);
  if (trajectory0.unsolvable) {  // 如果弹道无法解算，返回未命中结果
    tools::logger()->debug(
      "[Aimer] Unsolvable trajectory0: {:.2f} {:.2f} {:.2f}", bullet_speed, d, h);
    return false;
  }

  // 根据第一个弹道飞行时间预测目标位置
  // 第二轮：把目标再往前推 fly_time（注意 predict 是累加的，不是重置）
  target.predict(trajectory0.fly_time);
  angle = target.ekf_x()[5];

  // 计算新的目标点的空间坐标
  aim_in_world = target.point_buff2world(Eigen::Vector3d(0.0, 0.0, 0.7));
  // 【已修复】把 fsqrt 改成 std::sqrt。
  // fsqrt 不是 C/C++ 标准函数（标准只有 sqrtf / sqrt / std::sqrt），
  // 全项目仅此一处调用；能编过是因为某些平台的 libm 提供了它，**不可移植**。
  d = std::sqrt(aim_in_world[0] * aim_in_world[0] + aim_in_world[1] * aim_in_world[1]);
  h = aim_in_world[2];
  tools::Trajectory trajectory1(bullet_speed, d, h);
  if (trajectory1.unsolvable) {  // 如果弹道无法解算，返回未命中结果
    tools::logger()->debug(
      "[Aimer] Unsolvable trajectory1: {:.2f} {:.2f} {:.2f}", bullet_speed, d, h);
    return false;
  }

  // 计算时间误差
  // 收敛判据：两轮算出的飞行时间差 < 10ms。
  // 10ms 对应弹丸在 24m/s 下飞 24cm，所以这个容差实际上挺宽的。
  // 超过就放弃（返回 false）——宁可这一帧不打，也不要打一个明显偏的弹。
  auto time_error = trajectory1.fly_time - trajectory0.fly_time;
  if (std::abs(time_error) > 0.01) {  // 如果时间误差过大，返回未命中结果
    tools::logger()->debug("[Aimer] Large time error: {:.3f}", time_error);
    return false;
  }

  // 计算偏航角和俯仰角，并返回命中结果
  // yaw 是标准 atan2 + 安装偏差；pitch 直接取弹道解的仰角 + 偏差（**没有取负**）。
  // 注意这里 pitch 是「世界坐标系的仰角」（向上为正），取负号的操作在调用方做
  // （aim() 里的 `command.pitch = -pitch`）。这个分工要记住，别在这里又取一次负。
  yaw = std::atan2(aim_in_world[1], aim_in_world[0]) + yaw_offset_;
  pitch = trajectory1.pitch + pitch_offset_;
  return true;
};

}  // namespace auto_buff
