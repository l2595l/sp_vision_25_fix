// ============================================================================
// cboard.cpp —— 与下位机（C 板）的 CAN 通信
//
// 这是整个视觉系统里**唯一的时间轴源头**，也是「时间戳偏差」问题的一半。
// 它干三件事：
//   1) 接收下位机发来的 IMU 四元数，带时间戳进队列
//   2) imu_at(t) —— 给定任意时刻，插值出那一刻的云台姿态
//   3) send()   —— 把 yaw / pitch / 距离打包成 8 字节 CAN 帧发出去
//
// 数据流向：
//   CAN 中断/线程 ──callback──> queue_ ──imu_at(t)──> standard.cpp 里的 q
//                                                            ↓
//                                                     Solver::set_R_gimbal2world
// ============================================================================

#include "cboard.hpp"

#include <algorithm>

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
// ---------------------------------------------------------------------------
// 构造
//
// 成员初始化列表的顺序 = 头文件里声明的顺序，不是这里写的顺序。这一点很关键：
//   queue_ 在 cboard.hpp 里声明在 can_ **之前**，所以 queue_ 先构造。
//   如果反过来（can_ 先于 queue_），can_ 一构造完就会开始收包，
//   callback 里会 push 到一个还没构造好的队列上 → 未定义行为 / 死锁。
//   头文件里那句注释就是提醒这件事。
//
// 后半句注释同样重要：callback 的运行会早于构造函数体执行完。
// 也就是说构造期间随时可能有 IMU 数据进来，此时 data_ahead_ / data_behind_
// 还是默认构造的空对象（时间戳为 epoch、四元数未初始化）。
// 所以构造函数最后两行**必须**先把前两帧 pop 出来，把这两个成员填成有效值，
// 否则第一次 imu_at() 会拿一个垃圾姿态去插值。
// ---------------------------------------------------------------------------
CBoard::CBoard(const std::string & config_path)
: mode(Mode::idle),
  shoot_mode(ShootMode::left_shoot),
  bullet_speed(0),
  // 队列深度 5000。按 200~500Hz 的 IMU 频率算，可缓冲 10~25 秒。
  // 之所以给这么大：imu_at() 是「消费到超过目标时刻为止」的滑动窗口，
  // 如果消费端卡住（比如某帧推理特别慢），生产端不能丢数据，
  // 否则补不回来。代价是内存（每个元素约 40 字节，5000 个才 200KB，可以接受）。
  queue_(5000),
  // can_ 的构造参数是「接口名」，由 read_yaml 从配置文件里读出来（如 "can0"）。
  // 第二个参数是回调函数，绑定到 this 的 callback 上。
  // 注意：这里传的是裸 this，如果 CBoard 对象被移动/销毁而 CAN 线程还在跑，
  // 就是悬垂指针。实际使用中 CBoard 是全局生命周期，所以没问题。
  can_(read_yaml(config_path), std::bind(&CBoard::callback, this, std::placeholders::_1))
// 注意: callback的运行会早于Cboard构造函数的完成
{
  tools::logger()->info("[Cboard] Waiting for q...");
  // 阻塞等待至少两帧，把滑动窗口的「前后两点」初始化好。
  // 没有超时机制：如果下位机没开机 / CAN 没起来，程序会永远停在这里，
  // 只打印一行 "Waiting for q..."。这是设计上的取舍——启动时宁可卡住，
  // 也不要拿着未初始化的姿态去跑。
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  tools::logger()->info("[Cboard] Opened.");
}

// ---------------------------------------------------------------------------
// imu_at：插值出 timestamp 时刻的云台姿态
//
// 这是整个链路里最需要看懂的一段。它的核心是一个「滑动窗口」：
// 维护两个相邻的 IMU 采样，让 timestamp 始终被夹在 [data_ahead_, data_behind_] 之间。
//
// 命名注意：data_ahead_ 是**时间上更早**的那帧，data_behind_ 是**更晚**的那帧。
// 中文的「前/后」和时间上的「前/后」正好相反，代码里是按队列位置命名的，
// 读的时候容易搞混。
//
// 一次调用的完整过程（假设 IMU 200Hz，间隔 5ms，目标时刻 t 落在 t3 和 t4 之间）：
//
//   ... t3 ──── t ──── t4 ...
//        ↑              ↑
//    data_ahead_    data_behind_
//
//   1) 如果上一轮的 data_behind_ 还早于 t，就把它退休成 ahead（窗口右移一格）
//   2) 循环 pop，直到取出一帧晚于 t 的，作为新的 behind
//      此时 ahead 自然就是它的前一帧
//   3) 算比例 k = (t - t3) / (t4 - t3)
//   4) slerp 插值
// ---------------------------------------------------------------------------
Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  // 快速路径：如果上一次的「后点」还没走到目标时刻，
  // 说明目标时刻更靠后，可以把后点直接升为前点，少 pop 一次。
  // 这行在连续调用的场景下（每帧一次，时间单调递增）几乎总是成立的优化。
  if (data_behind_.timestamp < timestamp) data_ahead_ = data_behind_;

  // 滑动窗口：一直取到「取出第一帧晚于 t 的」为止。
  //
  // 注意这是**阻塞**的 pop。如果下位机断流（CAN 掉线、下位机死机），
  // 这里会永久卡死——程序不崩、不打日志，机器人就那么定住。
  // 现场排查极其费时。加个超时保护只要几行（比如记录连续 pop 次数，
  // 超过 50 次就 warn 并返回上一次的姿态），但原版没有。
  while (true) {
    queue_.pop(data_behind_);
    if (data_behind_.timestamp > timestamp) break;
    data_ahead_ = data_behind_;
  }

  // 归一化：CAN 传来的是 int16 / 1e4，量化误差会让模长略微偏离 1，
  // slerp 要求输入是单位四元数，所以先归一化。
  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  // 四元数插值
  // k ∈ [0, 1]，表示 t 在两帧之间的比例位置。
  // 用 slerp（球面线性插值）而不是线性插值，原因是：
  //   - 四元数是单位球面上的点，线性插值后模长 < 1，不是合法旋转
  //   - slerp 沿大圆匀速插值，角速度恒定；线性插值两端慢中间快
  // 最后再 .normalized() 是兜底，防止数值误差让模长偏离 1。
  //
  // 备注：两帧间隔只有 5ms、转角通常 < 1°，用 nlerp（线性插值+归一化）
  // 误差可以忽略且快得多。这里用 slerp 是稳妥选择，不是性能瓶颈。
  auto k = t_ac / t_ab;
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

// ---------------------------------------------------------------------------
// send：把指令打包成 8 字节 CAN 帧发出
//
// 协议（大端，即高字节在前）：
//   data[0]      control  bool → 1 字节
//   data[1]      shoot    bool → 1 字节
//   data[2..3]   yaw      int16，单位 rad × 1e4（即 0.0001 rad 分辨率）
//   data[4..5]   pitch    int16，同上
//   data[6..7]   horizon_distance  int16，单位 m × 1e4
//
// 定点编码的好处是不依赖浮点格式、跨平台稳定、8 字节刚好塞满一帧 CAN。
// 代价是**范围受限**：
//   int16 上限 32767 → yaw/pitch 最大 ±3.2767 rad（±187°），刚好够用（yaw ∈ ±π）
//                    → horizon_distance 最大 3.2767 米
//
// 最后一处是个隐患：horizon_distance 超过 3.27 米就会**静默溢出**
// （强转 int16 是未定义/实现定义行为，实际表现为回绕成负数）。
// 自瞄常见交战距离 4~8 米，如果这个字段被电控用来做弹道补偿，就会算出负距离。
// 注释里标一下——这不是崩溃型 bug，是「数据悄悄错了」这类最难查的 bug。
// ---------------------------------------------------------------------------
void CBoard::send(Command command) const
{
  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  frame.data[0] = (command.control) ? 1 : 0;
  frame.data[1] = (command.shoot) ? 1 : 0;
  // 高位写法：(int16_t)(x) >> 8 取高字节。
  // 注意负数的 >> 是算术右移（实现定义，但所有主流编译器都是算术右移），
  // 结果赋给 uint8_t 时只保留低 8 位，所以行为正确。
  frame.data[2] = (int16_t)(command.yaw * 1e4) >> 8;
  frame.data[3] = (int16_t)(command.yaw * 1e4);
  frame.data[4] = (int16_t)(command.pitch * 1e4) >> 8;
  frame.data[5] = (int16_t)(command.pitch * 1e4);
  // 【已修复】horizon_distance 先钳制到 int16 量程再编码。
  // 原来直接 (int16_t)(distance * 1e4)：超过 3.2767m 就会回绕成负数
  // （自瞄常见 4~8m，如果电控拿这个字段做弹道补偿，就会按负距离去算）。
  // 现在超量程时饱和到上限，语义从"悄悄错"变成"明确到达量程边界"。
  const double hd = std::clamp(command.horizon_distance, -3.2767, 3.2767);
  const auto hd_fixed = static_cast<int16_t>(hd * 1e4);
  frame.data[6] = hd_fixed >> 8;
  frame.data[7] = hd_fixed;

  // 写 CAN 可能失败（总线没起来、缓冲区满、对端不在）。
  // 这里吞掉异常只打 warn，是为了让主循环不因为一次通信失败就退出。
  // 对比赛来说这是对的选择：偶发丢帧不如继续跑。
  try {
    can_.write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

// ---------------------------------------------------------------------------
// callback：CAN 收包回调（由 SocketCAN 的接收线程调用）
//
// 按 can_id 分两种帧：
//   quaternion_canid_  —— IMU 姿态，高频（200~500Hz）
//   bullet_speed_canid_ —— 弹速 + 模式 + 发射角，低频（约 1Hz 或状态变化时）
// ---------------------------------------------------------------------------
void CBoard::callback(const can_frame & frame)
{
  // ★ 时间戳 = 主机收到 CAN 帧的时刻。
  //
  // 这是整条时间轴上第一个、也是最大的偏差源：
  //   真实时刻 = 下位机采样 IMU 的时刻
  //   记录时刻 = 主机从 CAN 控制器读出这一帧的时刻
  // 两者之间隔着：下位机的发送延迟、CAN 总线仲裁与传输、驱动中断处理、
  // 用户态唤醒调度。典型 1~3ms，抖动可达几 ms。
  //
  // 更糟的是，这个时间戳并不是「IMU 采样时刻」，但对于 200Hz 的采样率、
  // 且 CAN 传输抖动相对固定，它作为一个「近似均匀的时钟」还算能用。
  // 这也是为什么后面 image 时间戳对齐时还得再补一个 1ms 的经验常数——
  // 两个都有偏差的时钟在互相凑。
  //
  // 正确做法：下位机在自己的时间戳里带上 IMU 采样计数或时间，
  // 主机端做一次线性回归把「下位机时钟」映射到「主机时钟」。
  auto timestamp = std::chrono::steady_clock::now();

  if (frame.can_id == quaternion_canid_) {
    // 4 个 int16 / 1e4 → 四元数分量。
    // 字节顺序是大端：data[0] 是高字节，data[1] 是低字节。
    // 注意编译器会在 `frame.data[0] << 8 | frame.data[1]` 里做整型提升，
    // 强转 int16_t 才把结果解释成有符号数。
    auto x = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e4;
    auto y = (int16_t)(frame.data[2] << 8 | frame.data[3]) / 1e4;
    auto z = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;
    auto w = (int16_t)(frame.data[6] << 8 | frame.data[7]) / 1e4;

    // 合法性校验：单位四元数必须满足 |q|² = 1。
    // 容差 1e-2 是给 int16 量化误差留的余量：
    //   每个分量量化误差最大 5e-5，四个分量累计对 |q|² 的影响约 2e-4 量级，
    //   所以 1e-2 已经非常宽松。
    //
    // 这个校验的实际价值：识别「下位机还没初始化好」的情况。
    // 刚上电时四元数可能是全 0，|q|² = 0，会被这里拦住。
    if (std::abs(x * x + y * y + z * z + w * w - 1) > 1e-2) {
      tools::logger()->warn("Invalid q: {} {} {} {}", w, x, y, z);
      return;
    }

    // 注意 Eigen 的构造顺序是 (w, x, y, z)，而 CAN 帧里的顺序是 (x, y, z, w)。
    // 这里显式写成 {w, x, y, z} 是对的，但代码里看着像是反的，容易误读。
    queue_.push({{w, x, y, z}, timestamp});
  }

  else if (frame.can_id == bullet_speed_canid_) {
    // 弹速：int16 / 1e2，单位 m/s。典型 15~30 m/s，精度 0.01。
    bullet_speed = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e2;
    // 工作模式：idle / auto_aim / small_buff / big_buff / outpost
    // 由下位机（遥控器拨杆）决定，视觉端只读不写。
    mode = Mode(frame.data[2]);
    // 哨兵专有：左/右/双枪管
    shoot_mode = ShootMode(frame.data[3]);
    // 无人机专有：发射角偏移
    ft_angle = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;

    // 限制日志输出频率为1Hz
    // 用函数内 static 变量做限频，简单有效。缺点是这不是线程安全的
    // （多线程同时进 callback 会有竞争），但 SocketCAN 只有一个接收线程，
    // 所以实际安全。
    static auto last_log_time = std::chrono::steady_clock::time_point::min();
    auto now = std::chrono::steady_clock::now();

    // bullet_speed > 0 这个条件是「过滤掉还没装弹/没开机的状态」，
    // 避免启动时刷一堆 0.00 m/s 的日志。
    if (bullet_speed > 0 && tools::delta_time(now, last_log_time) >= 1.0) {
      tools::logger()->info(
        "[CBoard] Bullet speed: {:.2f} m/s, Mode: {}, Shoot mode: {}, FT angle: {:.2f} rad",
        bullet_speed, MODES[mode], SHOOT_MODES[shoot_mode], ft_angle);
      last_log_time = now;
    }
  }
}

// 实现方式有待改进
// ---------------------------------------------------------------------------
// read_yaml：从配置里读 CAN 相关的三个 id + 接口名
//
// 作者自己标了「实现方式有待改进」，问题在于：
// 这个函数既有副作用（写成员变量），又返回一个值（接口名）给 can_ 的构造用。
// 而且它是在初始化列表里被调用的——此时对象还没构造完，写成员变量属于
// 「在构造过程中修改正在构造的对象」，虽然能工作，但很脆弱。
//
// 更干净的做法是让 read_yaml 返回一个 struct，构造函数里统一赋值。
// 不过这里功能正确，不影响使用。
// ---------------------------------------------------------------------------
std::string CBoard::read_yaml(const std::string & config_path)
{
  auto yaml = tools::load(config_path);

  // 三个 CAN id 的分工：
  //   quaternion_canid_   下位机 → 视觉，IMU 姿态帧
  //   bullet_speed_canid_ 下位机 → 视觉，弹速/模式帧
  //   send_canid_         视觉 → 下位机，指令帧
  // 这三个必须和电控代码里的定义严格一致，改一个就要同步改另一边。
  quaternion_canid_ = tools::read<int>(yaml, "quaternion_canid");
  bullet_speed_canid_ = tools::read<int>(yaml, "bullet_speed_canid");
  send_canid_ = tools::read<int>(yaml, "send_canid");

  // can_interface 用 operator[] 判断存在性 + 手动抛异常，
  // 因为它是字符串不是数字，tools::read 只处理了数值类型。
  // 抛异常而不是给默认值，是为了避免「静默连到错误接口」。
  if (!yaml["can_interface"]) {
    throw std::runtime_error("Missing 'can_interface' in YAML configuration.");
  }

  return yaml["can_interface"].as<std::string>();
}

}  // namespace io
