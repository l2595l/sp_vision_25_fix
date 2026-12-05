// ============================================================================
// gimbal.cpp —— 串口云台通信实现
//
// 一个接收线程 + 主线程发送，和 SocketCAN 的架构同源，但有两处关键差异：
//   - 串口是**字节流**，没有帧边界。所以要自己用帧头 'S''P' 同步 + CRC16 校验
//   - 出错后不是「守护线程自动重连」，而是「累计 5000 次错误才重连一次」
//
// 数据强度：这是唯一带 yaw_vel/yaw_acc 的通路，MPC 链路的命根子。
// ============================================================================

#include "gimbal.hpp"

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
// ---------------------------------------------------------------------------
// 构造：打开串口 → 起接收线程 → 阻塞等第一帧姿态
//
// 注意串口打开失败时直接 exit(1)，这是全项目**唯一**这么干的地方
// （CBoard / SocketCAN / HikRobot 都是 warn + 后台重试）。
// 后果：忘插串口线时程序会立刻消失，不打日志堆栈，VSCode 里只看到退出码 1。
// 调试时容易误以为程序崩溃，其实是主动退出。
// ---------------------------------------------------------------------------
Gimbal::Gimbal(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto com_port = tools::read<std::string>(yaml, "com_port");

  try {
    serial_.setPort(com_port);
    serial_.open();
  } catch (const std::exception & e) {
    tools::logger()->error("[Gimbal] Failed to open serial: {}", e.what());
    exit(1);
  }

  thread_ = std::thread(&Gimbal::read_thread, this);

  // 阻塞等一帧，确保 q(t) 一上来就有数据可用。
  // 注意这一帧被直接**丢弃**了（pop 之后没有保存），只是用来确认链路通。
  queue_.pop();
  tools::logger()->info("[Gimbal] First q received.");
}

Gimbal::~Gimbal()
{
  // 顺序：置 quit → join → 关串口。先关串口会让接收线程拿到异常而退出，
  // 也不算错，但会打一条莫名的 warn。
  quit_ = true;
  if (thread_.joinable()) thread_.join();
  serial_.close();
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}

// 模式转字符串，只用于日志和调试输出。非法值返回 "INVALID" 而不是抛异常。
std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

// ---------------------------------------------------------------------------
// q(t)：插值出 t 时刻的姿态
//
// 和 CBoard::imu_at 目标相同、实现不同，值得对照着看：
//
//   CBoard::imu_at   维护两个成员 data_ahead_/data_behind_ 当滑动窗口，
//                    原地 pop，不删数据但也不丢引用；
//   Gimbal::q(t)     每次调用都从队列**弹出** q_a，再看 front() 当 q_b，
//                    区间不含 t 就 continue（此时 q_a 已被丢弃，窗口自动前移）。
//
// 后者的写法更短，但有两个后果：
//   1) 每次调用都会**丢掉**若干帧（直到追上 t），所以队列不能太深，
//      也不需要像 CBoard 那样保存 5000 帧
//   2) 如果 t 落在「队列最旧数据之前」（比如相机时间戳比 IMU 落后很多），
//      会走 `if (t < t_a) return q_c` 分支——此时 k 是负的或超出 [0,1]，
//      slerp 实际在做**外推**。Eigen 的 slerp 对 k>1 是合法的数学运算，
//      但结果不是「两帧之间的姿态」，而是沿着大圆继续外推的角度。
//      最后 .normalized() 只修正模长，不修正角度。
//
// 换句话说：正常路径是精确插值，异常路径是静默外推。没有报错、没有日志。
// ---------------------------------------------------------------------------
Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  while (true) {
    // pop 返回 tuple 的拷贝（不是引用），然后结构化绑定拆开
    auto [q_a, t_a] = queue_.pop();
    // front() 是「看一眼下一个」，同样返回拷贝
    auto [q_b, t_b] = queue_.front();
    // 注意 delta_time(a,b) = a - b，所以这里 t_ab = t_a - t_b 是**负值**，
    // 不影响 k 的正负号判断（分子分母同为负）。
    auto t_ab = tools::delta_time(t_a, t_b);
    auto t_ac = tools::delta_time(t_a, t);
    auto k = t_ac / t_ab;
    Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();
    // 兜底：目标时刻比手上最旧的数据还早 → 外推返回
    if (t < t_a) return q_c;
    // 不在 [t_a, t_b] 区间 → 继续弹下一帧（q_a 已被丢弃，相当于窗口右移）
    if (!(t_a < t && t <= t_b)) continue;

    return q_c;
  }
}

// ---------------------------------------------------------------------------
// send（结构体版）：把 VisionToGimbal 的字段逐个搬进 tx_data_，补 CRC 后发出
//
// 为什么要逐个搬而不是直接 tx_data_ = VisionToGimbal？
//   因为传入的结构体里 crc16 是调用方给的（可能是 0），必须重算。
//   逐个赋值 + 最后填 crc16 是最直白的做法。
//
// 注意 CRC 的范围是 sizeof(tx_data_) - sizeof(crc16)，
// 也就是从 head 一直到 pitch_acc，正好排除末尾的校验和自身。
// ---------------------------------------------------------------------------
void Gimbal::send(io::VisionToGimbal VisionToGimbal)
{
  tx_data_.mode = VisionToGimbal.mode;
  tx_data_.yaw = VisionToGimbal.yaw;
  tx_data_.yaw_vel = VisionToGimbal.yaw_vel;
  tx_data_.yaw_acc = VisionToGimbal.yaw_acc;
  tx_data_.pitch = VisionToGimbal.pitch;
  tx_data_.pitch_vel = VisionToGimbal.pitch_vel;
  tx_data_.pitch_acc = VisionToGimbal.pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  // 写失败只 warn 不抛。理由和 CBoard::send 一样：比赛里偶发通信错误
  // 不该让主循环崩掉。但同样的问题也存在——500Hz 循环下会刷日志。
  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

// ---------------------------------------------------------------------------
// send（裸参数版）：打符调试程序用的重载
//
// mode 的编码是这里**唯一**做映射的地方：
//   control=false            → 0（不控制）
//   control=true, fire=false → 1（控制但不开火）
//   control=true, fire=true  → 2（控制且开火）
// 这个三元编码和下行帧的 0/1/2/3（空闲/自瞄/小符/大符）完全不同，
// 看协议时不要混。
// ---------------------------------------------------------------------------
void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc)
{
  tx_data_.mode = control ? (fire ? 2 : 1) : 0;
  tx_data_.yaw = yaw;
  tx_data_.yaw_vel = yaw_vel;
  tx_data_.yaw_acc = yaw_acc;
  tx_data_.pitch = pitch;
  tx_data_.pitch_vel = pitch_vel;
  tx_data_.pitch_acc = pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

// ---------------------------------------------------------------------------
// read：读满 size 字节才算成功
//
// 关键在 `== size`：串口可能在超时前只返回一部分字节，
// 这里把「部分读」直接当失败处理（返回 false），由调用方累加 error_count。
// 这样虽然会丢数据，但保证了后续按结构体解析时不会错位——是对的选择。
//
// 注意异常被静默吞掉（日志那行被注释了），因为串口在这种低层读取里
// 报错太频繁（每次超时都会抛），打日志会刷屏。
// ---------------------------------------------------------------------------
bool Gimbal::read(uint8_t * buffer, size_t size)
{
  try {
    return serial_.read(buffer, size) == size;
  } catch (const std::exception & e) {
    // tools::logger()->warn("[Gimbal] Failed to read serial: {}", e.what());
    return false;
  }
}

// ---------------------------------------------------------------------------
// read_thread：接收线程
//
// 协议解析是「分两段读」的：
//   1) 先只读 2 字节帧头，检查是不是 'S''P'
//   2) 是的话再读剩下的部分，然后校验 CRC16
//
// 为什么分成两次：如果直接读整个结构体，遇到半帧（比如下位机重启导致
// 流从中间开始）就会整帧丢弃；先读帧头可以逐字节滑动找同步点。
//
// ⚠️ 但这里有个不彻底的地方：帧头不匹配时 `continue` 并没有 reset error_count，
//    也没有「跳过一字节」的显式动作。因为 read 是按 2 字节对齐读的，
//    如果真实帧头是奇数偏移，就会永远对不齐（每次读到的都是 'P''S' 的错位组合）。
//    实际靠 error_count 累到 5000 触发重连来兜底——代价是最多等 5000 次读取。
// ---------------------------------------------------------------------------
void Gimbal::read_thread()
{
  tools::logger()->info("[Gimbal] read_thread started.");
  int error_count = 0;

  while (!quit_) {
    // 5000 次错误才重连一次。按串口 1kHz 的轮询频率算，大约 5 秒。
    // 阈值这么高是为了避免「偶发超时」引发不必要的重连（重连会清空队列，
    // 丢掉所有姿态数据，反而造成更大抖动）。
    if (error_count > 5000) {
      error_count = 0;
      tools::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    if (!read(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_.head))) {
      error_count++;
      continue;
    }

    // 帧头校验。注意 head 是 uint8_t[2]，比较的是字符 'S'(0x53) 'P'(0x50)。
    if (rx_data_.head[0] != 'S' || rx_data_.head[1] != 'P') continue;

    // ★ 时间戳在这里取：读完帧头、还没读数据体的时候。
    // 和 HikRobot 一样，这是「主机处理到这一帧的时刻」，不是「下位机采样时刻」。
    // 而且这里更粗——取的是帧头到达的时刻，数据体可能还在传。
    // 好在下位机帧很小（≤64 字节），传输时间可以忽略，主要误差来自调度。
    auto t = std::chrono::steady_clock::now();

    // 第二段：从 head 之后读到底。注意是 `+ sizeof(head)` 的**字节偏移**，
    // 不是指针 +1（那样会跳过整个结构体）。
    if (!read(
          reinterpret_cast<uint8_t *>(&rx_data_) + sizeof(rx_data_.head),
          sizeof(rx_data_) - sizeof(rx_data_.head))) {
      error_count++;
      continue;
    }

    // CRC 覆盖整个结构体（包括 crc16 字段本身吗？看 tools::check_crc16 的实现）
    // ——按惯例应该是「重算前面部分，和末尾的 crc16 比较」，不包含自身。
    if (!tools::check_crc16(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_))) {
      tools::logger()->debug("[Gimbal] CRC16 check failed.");
      continue;
    }

    error_count = 0;
    // 注意这里按 (w,x,y,z) 顺序构造，和 GimbalToVision::q 的约定一致。
    Eigen::Quaterniond q(rx_data_.q[0], rx_data_.q[1], rx_data_.q[2], rx_data_.q[3]);
    queue_.push({q, t});

    // state_ / mode_ 的更新在锁内。注意 push 在锁外——这是对的，
    // 队列本身是线程安全的，不需要外层再加锁。
    std::lock_guard<std::mutex> lock(mutex_);

    state_.yaw = rx_data_.yaw;
    state_.yaw_vel = rx_data_.yaw_vel;
    state_.pitch = rx_data_.pitch;
    state_.pitch_vel = rx_data_.pitch_vel;
    state_.bullet_speed = rx_data_.bullet_speed;
    state_.bullet_count = rx_data_.bullet_count;

    // 模式映射：0=空闲 1=自瞄 2=小符 3=大符。
    // 注意和**上行**帧的 mode 编码无关（上行是 0=不控制 1=控制 2=控制+开火），
    // 两套编码共用一个字段名，改协议时最容易错。
    switch (rx_data_.mode) {
      case 0:
        mode_ = GimbalMode::IDLE;
        break;
      case 1:
        mode_ = GimbalMode::AUTO_AIM;
        break;
      case 2:
        mode_ = GimbalMode::SMALL_BUFF;
        break;
      case 3:
        mode_ = GimbalMode::BIG_BUFF;
        break;
      default:
        // 非法模式退化成 IDLE，并打 warn。这个兜底是对的：
        // 宁可不动，也不要拿着未知模式去控制云台。
        mode_ = GimbalMode::IDLE;
        tools::logger()->warn("[Gimbal] Invalid mode: {}", rx_data_.mode);
        break;
    }
  }

  tools::logger()->info("[Gimbal] read_thread stopped.");
}

// ---------------------------------------------------------------------------
// reconnect：最多重试 10 次，每次间隔 1 秒
//
// 注意 queue_.clear() 只在**重连成功后**做一次。
// 这是必要的：重连期间串口可能积了半帧垃圾，清空能避免 q(t) 拿到错位数据。
//
// 但如果 10 次全失败，函数就静默返回了——read_thread 会继续跑，
// 继续累 error_count，5 秒后再来一轮。所以是「永久重试」的效果，
// 只是每次尝试之间有 5 秒+10 秒的间隔。这个设计可以接受。
// ---------------------------------------------------------------------------
void Gimbal::reconnect()
{
  int max_retry_count = 10;
  for (int i = 0; i < max_retry_count && !quit_; ++i) {
    tools::logger()->warn("[Gimbal] Reconnecting serial, attempt {}/{}...", i + 1, max_retry_count);
    try {
      serial_.close();
      std::this_thread::sleep_for(std::chrono::seconds(1));
    } catch (...) {
      // 关串口失败无所谓，反正要重开
    }

    try {
      serial_.open();  // 尝试重新打开
      queue_.clear();
      tools::logger()->info("[Gimbal] Reconnected serial successfully.");
      break;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Reconnect failed: {}", e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
}

}  // namespace io
