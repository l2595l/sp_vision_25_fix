// ============================================================================
// commandgener.cpp —— 指令生成线程（多线程版本的第三个线程）
//
// 为什么需要这个线程：
//   检测只有 130fps，但下位机希望持续收到指令（否则会掉进失控保护/保持上一帧）。
//   而且「算瞄准点」和「判断开火」这两件事比推理便宜得多，没必要跟推理抢同一帧。
//
//   于是流水线变成三条：
//     线程1（采集+推理）  camera.read → detector.push
//     线程2（后处理+跟踪）detector.pop → tracker.track → commandgener.push
//     线程3（本文件）     取最新 targets → aim → shoot → cboard.send，500Hz 轮询
//
// 这个设计的关键取舍：**用「最新覆盖」而不是队列**。
// 过期的目标没有价值，队列只会让指令越来越滞后，所以 push() 直接覆盖 latest_。
// ============================================================================

#include "commandgener.hpp"

#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace multithread
{

CommandGener::CommandGener(
  auto_aim::Shooter & shooter, auto_aim::Aimer & aimer, io::CBoard & cboard,
  tools::Plotter & plotter, bool debug)
: shooter_(shooter), aimer_(aimer), cboard_(cboard), plotter_(plotter), stop_(false), debug_(debug)
{
  // 构造即启动线程。注意成员初始化列表的顺序必须和头文件里的声明顺序一致，
  // 否则编译器会警告（stop_ 在头文件里声明在 thread_ 之后，但这里是按
  // 头文件顺序初始化，所以没问题）。
  thread_ = std::thread(&CommandGener::generate_command, this);
}

// ---------------------------------------------------------------------------
// 析构：通知线程退出并 join
//
// 这里用 mutex 保护 stop_ 的写入，是为了和 generate_command 里的读取形成
// 「happens-before」关系。不过下面会看到，读取侧并没有加锁，
// 所以严格讲仍是数据竞争（只是实践上 bool 的读写不会撕裂）。
// 正确的做法是把 stop_ 改成 std::atomic<bool>。
// ---------------------------------------------------------------------------
CommandGener::~CommandGener()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

// ---------------------------------------------------------------------------
// push：由「后处理+跟踪」线程调用，投递最新的目标列表
//
// 注意这里是**整体覆盖**，不是排队。如果消费者慢，中间的数据就被丢掉——
// 这是刻意的：棋盘上第 3 帧的目标对第 10 帧毫无意义。
//
// 拷贝成本：std::list<Target> 是深拷贝，而 Target 内部含有
// Eigen 矩阵（11 维状态 + 11×11 协方差）、std::list<Armor>。
// 一次拷贝大致是几微秒到几十微秒，按 130Hz 调用，占比不高。
// 但注意下面 generate_command 里还会**再拷一次**，那一次是按 500Hz 发生的。
// ---------------------------------------------------------------------------
void CommandGener::push(
  const std::list<auto_aim::Target> & targets, const std::chrono::steady_clock::time_point & t,
  double bullet_speed, const Eigen::Vector3d & gimbal_pos)
{
  std::lock_guard<std::mutex> lock(mtx_);
  latest_ = {targets, t, bullet_speed, gimbal_pos};
  cv_.notify_one();
}

// ---------------------------------------------------------------------------
// generate_command：线程主体，约 500Hz 轮询
// ---------------------------------------------------------------------------
void CommandGener::generate_command()
{
  // t0 只用于 plotter 打时间轴，没有其他用途
  auto t0 = std::chrono::steady_clock::now();
  while (!stop_) {
    std::optional<Input> input;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      // ★ 新鲜度检查：只有 0.2 秒内的数据才用。
      //
      // 这个 0.2s 是「安全兜底」：如果跟踪线程卡住/崩了，或者相机断流，
      // latest_ 里会一直是旧数据。没有这个检查，视觉会拿着几秒前的目标
      // 疯狂转云台——比不动更危险。
      //
      // 0.2s 对应 26 帧（130fps），相当宽松。实际上超过 50ms 的指令就已经
      // 明显滞后了，所以这个阈值只防「彻底失效」，不防「轻微延迟」。
      if (latest_ && tools::delta_time(std::chrono::steady_clock::now(), latest_->t) < 0.2) {
        input = latest_;
      } else
        input = std::nullopt;
    }

    if (input) {
      // ---- 1. 算瞄准点 ----
      // 注意 aimer_.aim() 内部会用 input->t 做 EKF 外推和弹道迭代，
      // 也就是说它是**幂等**的：同样的 targets + t + bullet_speed，
      // 每次调用都会得到完全相同的结果。
      //
      // 但这里每秒会调用 500 次，而数据只有 130Hz 更新——
      // 意味着**同一个目标被重复解算了约 4 次**，纯属浪费。
      // 更合理的做法是：只在 push() 更新数据时算一次，把结果缓存起来，
      // 然后 500Hz 重复发送缓存的指令。（下位机需要的是指令流的连续性，不是重算）
      auto command = aimer_.aim(input->targets_, input->t, input->bullet_speed);

      // ---- 2. 判断是否开火 ----
      // ★ 这是全项目**唯一**调用 Shooter 的地方。
      // 单线程版本（standard.cpp）虽然构造了 Shooter，但从不调用它，
      // 所以 standard 程序永远不开火——这是两个 main 之间最实质的差别。
      command.shoot = shooter_.shoot(command, aimer_, input->targets_, input->gimbal_pos);

      // ---- 3. 算水平距离，塞进 CAN 帧 ----
      // 注意用的是 EKF 状态的前两项：ekf_x()[0] 是 cx，ekf_x()[2] 是 cy。
      // （x[1] 和 x[3] 是 vx/vy 速度，别搞混）
      // 所以这是**整车旋转中心在水平面上的距离**，不是装甲板到枪口的距离。
      //
      // 两者有区别：装甲板在车体半径上，可能比中心近 0.2~0.3 米；
      // 而枪口又不在世界原点。严格来说应该用「枪口到装甲板」的距离。
      // 但电控那边如果只是拿它做个粗略补偿，这个近似够用。
      //
      // 另外：front() 取的是 Tracker 排序后的第一个目标，即优先级最高的那个。
      // 如果列表为空就发 0——这要求电控能正确处理「距离=0」代表无效。
      // 而 CAN 帧里 int16 × 1e4 的量程只有 ±3.27 米（见 cboard.cpp 的说明），
      // 超过就会溢出，这个字段的实际可用性存疑。
      command.horizon_distance = input->targets_.empty()
                                   ? 0
                                   : std::sqrt(
                                       tools::square(input->targets_.front().ekf_x()[0]) +
                                       tools::square(input->targets_.front().ekf_x()[2]));

      // ---- 4. 发出去 ----
      // 注意 send() 里把 yaw/pitch 乘 1e4 转 int16 时，量程只有 ±3.2767 rad，
      // 刚好覆盖 ±π，不会再溢出。
      cboard_.send(command);

      // ---- 5. 调试绘图 ----
      // 通过 UDP 发给 plotter（默认 127.0.0.1:9870），配合 Python 脚本看实时曲线。
      // 单位换成度只是为了看着直观。
      if (debug_) {
        nlohmann::json data;
        data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);
        data["cmd_yaw"] = command.yaw * 57.3;
        data["cmd_pitch"] = command.pitch * 57.3;
        data["shoot"] = command.shoot;
        data["horizon_distance"] = command.horizon_distance;
        plotter_.plot(data);
      }
    }
    // 2ms 周期 → 名义 500Hz。
    // 注意这是 sleep_for，不是精确定时：实际周期是 2ms + 循环体耗时。
    // 而循环体里包含着一次 aim()（含弹道迭代）和一次 CAN 写，
    // 在 Jetson 上可能耗时 0.3~1ms，所以真实频率大概是 300~450Hz。
    // 下位机那边如果不依赖固定周期，这没问题；如果要，就得换成定时器。
    std::this_thread::sleep_for(std::chrono::milliseconds(2));  //approximately 500Hz
  }
}

}  // namespace multithread

}  // namespace auto_aim
