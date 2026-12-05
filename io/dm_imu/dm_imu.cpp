// =============================================================================
// dm_imu.cpp —— 达妙 IMU 串口驱动的实现
//
// 【整体流程】
//   init_serial()      打开 /dev/ttyACM0
//   接收线程            读 4 字节帧头 → 校验 → 再读 53 字节 → 三段各自校验 → 转四元数入队
//   imu_at(t)           滑窗找夹住 t 的两帧 → slerp
//
// 【为什么先读 4 字节再读 53 字节】
//   这是为了"对齐帧头"：每轮只读 4 字节，检查是不是 55 AA 01 01。
//   如果不是就丢弃这 4 字节重新同步（相当于每次滑动 1 帧）。
//   ⚠️ 缺点：若数据流里出现伪帧头，会丢掉整包后续 53 字节，要等下一包才恢复。
//      而且失败时会**疯狂打 info 日志**（每 4 字节一条），串口乱码时能刷爆磁盘。
// =============================================================================

#include "dm_imu.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace io
{
// 队列深度 5000：按 200Hz 算约 25 秒缓冲。这么深是因为 imu_at 会消费历史数据，
// 但也意味着如果消费停了，程序不会立刻发现（要等缓冲满）
DM_IMU::DM_IMU() : queue_(5000)
{
  init_serial();
  rec_thread_ = std::thread(&DM_IMU::get_imu_data_thread, this);
  // 预取两帧，保证第一次 imu_at 有完整的插值区间
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  tools::logger()->info("[DM_IMU] initialized");
}

DM_IMU::~DM_IMU()
{
  stop_thread_ = true;
  if (rec_thread_.joinable()) {
    rec_thread_.join();
  }
  if (serial_.isOpen()) {
    serial_.close();
  }
}

// 打开串口。失败直接 exit(0)——全项目最激进的错误处理（其它驱动都是守护线程重试）
// 注意 exit(0) 返回的是"成功"退出码，脚本里看不出是错误
void DM_IMU::init_serial()
{
  try {
    serial_.setPort("/dev/ttyACM0");
    serial_.setBaudrate(921600);
    serial_.setFlowcontrol(serial::flowcontrol_none);
    serial_.setParity(serial::parity_none);  //default is parity_none
    serial_.setStopbits(serial::stopbits_one);
    serial_.setBytesize(serial::eightbits);
    serial::Timeout time_out = serial::Timeout::simpleTimeout(20);
    serial_.setTimeout(time_out);
    serial_.open();
    usleep(1000000);  //1s

    tools::logger()->info("[DM_IMU] serial port opened");
  }

  catch (serial::IOException & e) {
    tools::logger()->warn("[DM_IMU] failed to open serial port ");
    exit(0);
  }
}

// ---------------------------------------------------------------------------
// 接收线程
//
// 三个子帧的 CRC 分别校验（各 16 字节：4 字节头 + 12 字节数据）。
// 任一子帧校验失败 → 该组数据保持上一次的值（不清零），
// 所以"部分更新"是可能的：加速度是新的、陀螺仪是旧的。
//
// 四元数构造顺序：yaw(Z) → pitch(Y) → roll(X)，对应四元数右乘，
// 即 q = qz * qy * qx（与 math_tools::rotation_matrix 的 zyx 约定一致）。
// 角度单位是**度**，所以要乘 π/180。
// ---------------------------------------------------------------------------
void DM_IMU::get_imu_data_thread()
{
  while (!stop_thread_) {
    if (!serial_.isOpen()) {
      tools::logger()->warn("In get_imu_data_thread,imu serial port unopen");
    }

    serial_.read((uint8_t *)(&receive_data.FrameHeader1), 4);

    if (
      receive_data.FrameHeader1 == 0x55 && receive_data.flag1 == 0xAA &&
      receive_data.slave_id1 == 0x01 && receive_data.reg_acc == 0x01)

    {
      // 帧头对上了，一次读完剩余 53 字节（19*3 - 4）
      serial_.read((uint8_t *)(&receive_data.accx_u32), 57 - 4);

      if (tools::get_crc16((uint8_t *)(&receive_data.FrameHeader1), 16) == receive_data.crc1) {
        // ⚠️ 严格别名违规：把 uint32 的地址当 float 读。改 std::bit_cast/memcpy 更安全
        data.accx = *((float *)(&receive_data.accx_u32));
        data.accy = *((float *)(&receive_data.accy_u32));
        data.accz = *((float *)(&receive_data.accz_u32));
      }
      if (tools::get_crc16((uint8_t *)(&receive_data.FrameHeader2), 16) == receive_data.crc2) {
        data.gyrox = *((float *)(&receive_data.gyrox_u32));
        data.gyroy = *((float *)(&receive_data.gyroy_u32));
        data.gyroz = *((float *)(&receive_data.gyroz_u32));
      }
      if (tools::get_crc16((uint8_t *)(&receive_data.FrameHeader3), 16) == receive_data.crc3) {
        data.roll = *((float *)(&receive_data.roll_u32));
        data.pitch = *((float *)(&receive_data.pitch_u32));
        data.yaw = *((float *)(&receive_data.yaw_u32));
        // tools::logger()->debug(
        //   "yaw: {:.2f}, pitch: {:.2f}, roll: {:.2f}", static_cast<double>(data.yaw),
        //   static_cast<double>(data.pitch), static_cast<double>(data.roll));
      }
      // 时间戳同样是"解析完这一帧"的时刻，不是采样时刻（串口传输 + 缓冲延迟未补偿）
      auto timestamp = std::chrono::steady_clock::now();
      Eigen::Quaterniond q = Eigen::AngleAxisd(data.yaw * M_PI / 180, Eigen::Vector3d::UnitZ()) *
                             Eigen::AngleAxisd(data.pitch * M_PI / 180, Eigen::Vector3d::UnitY()) *
                             Eigen::AngleAxisd(data.roll * M_PI / 180, Eigen::Vector3d::UnitX());
      q.normalize();
      queue_.push({q, timestamp});
    } else {
      // ⚠️ 这里用 info 级别，串口乱码时每 4 字节刷一条，能瞬间写满日志目录
      tools::logger()->info("[DM_IMU] failed to get correct data");
    }
  }
}

// ---------------------------------------------------------------------------
// 插值到指定时刻（与 CBoard::imu_at 完全同构，只是数据源不同）
//
//   data_ahead_  : 时间上**更早**的那帧（命名按队列位置，容易误解）
//   data_behind_ : 时间上**更晚**的那帧
//
// 流程：先把上一轮的 behind 挪成 ahead（滑动窗口）→ 不断 pop 直到取到 t 之后的一帧
//      → k = (t - t_a) / (t_b - t_a) → slerp
//
// ⚠️ 两个隐患与 CBoard 相同：
//   1. while(true) 没有超时，串口断流会永久阻塞
//   2. 若 t 早于队列里最早的数据，pop 会一直等到有数据为止（而不是外推）
// ---------------------------------------------------------------------------
Eigen::Quaterniond DM_IMU::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  if (data_behind_.timestamp < timestamp) data_ahead_ = data_behind_;

  while (true) {
    queue_.pop(data_behind_);
    if (data_behind_.timestamp > timestamp) break;
    data_ahead_ = data_behind_;
  }

  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  // 四元数插值
  auto k = t_ac / t_ab;
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

}  // namespace io
