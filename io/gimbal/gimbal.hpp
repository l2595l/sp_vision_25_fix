// ============================================================================
// gimbal.hpp —— 串口云台通信（64 字节结构体协议）
//
// ★ 这是全项目**唯一能把速度/加速度前馈发给下位机**的通路。
//   CBoard 走 CAN 只有 8 字节（yaw/pitch 两个角），MPC 算出来的 yaw_vel/yaw_acc
//   在那里塞不进去；这里 64 字节够用，所以 standard_mpc / auto_aim_debug_mpc /
//   auto_buff_debug_mpc 这三个程序都用它。
//
// 协议是双向的，各一个结构体：
//   GimbalToVision（下位机 → 视觉）：姿态四元数 + 云台角/角速度 + 弹速 + 弹量 + 模式
//   VisionToGimbal（视觉 → 下位机）：模式 + 位置 + 速度 + 加速度（各两轴）
//
// 两个都用 __attribute__((packed))，也就是不按 4 字节对齐、字段紧挨着排，
// 保证 sizeof 精确等于「线上字节数」。
// ============================================================================

#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

#include "serial/serial.h"
#include "tools/thread_safe_queue.hpp"

namespace io
{
// ---------------------------------------------------------------------------
// 下行帧（下位机 → 视觉）
//
// ⚠️ 这个结构体是**直接 reinterpret_cast 到字节流**的，所以有三个隐含假设：
//   1) 主机是小端（x86 / ARM 都是，所以实际没问题；换大端平台必错）
//   2) float 是 IEEE754 单精度 4 字节
//   3) 编译器不会插入对齐填充（packed 保证了这点）
// 跨语言/跨平台通信时这是常见做法，但要清楚它不自描述——字节流里没有任何
// 类型信息，两边必须用同一份头文件。
// ---------------------------------------------------------------------------
struct __attribute__((packed)) GimbalToVision
{
  // 帧头 0x53 0x50（'S','P'）。用途是字节流错位时重新同步。
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 空闲, 1: 自瞄, 2: 小符, 3: 大符
  // 注意顺序是 wxyz，而 Eigen 的构造函数也是 (w,x,y,z)，但内部存储是 xyzw。
  // 解析时写了 q[0]..q[3] 直接喂构造函数，所以这里必须是 w 在前。
  float q[4];    // wxyz顺序
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;  // 子弹累计发送次数
  // CRC16 覆盖除自己以外的全部字节。校验失败就整帧丢弃。
  uint16_t crc16;
};

static_assert(sizeof(GimbalToVision) <= 64);

// ---------------------------------------------------------------------------
// 上行帧（视觉 → 下位机）
//
// 注意 mode 的语义和下行帧**不同名但同编码**：
//   下行 0/1/2/3 = 空闲/自瞄/小符/大符
//   上行 0/1/2   = 不控制 / 控制但不开火 / 控制且开火
// 两套映射完全不同，改协议时最容易在这里对不上。
// ---------------------------------------------------------------------------
struct __attribute__((packed)) VisionToGimbal
{
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 不控制, 1: 控制云台但不开火，2: 控制云台且开火
  // 位置 + 速度 + 加速度，各两轴。这就是「前馈」——下位机可以直接拿
  // yaw_acc 当力矩指令的输入，而不必自己从位置误差微分出来。
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  uint16_t crc16;
};

static_assert(sizeof(VisionToGimbal) <= 64);

enum class GimbalMode
{
  IDLE,        // 空闲
  AUTO_AIM,    // 自瞄
  SMALL_BUFF,  // 小符
  BIG_BUFF     // 大符
};

// 下位机回报的云台实际状态。★ 这是 MPC 唯一能拿到的「真实初值」——
// 源码里 Planner::plan() 目前没有用它（初值取自参考轨迹），
// 但接口已经把数据备好了，要改只需要一行。
struct GimbalState
{
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;
};

class Gimbal
{
public:
  Gimbal(const std::string & config_path);

  ~Gimbal();

  // 三个状态查询都是**加锁**的，因为 read_thread 在持续更新它们。
  // 返回的是值不是引用，避免调用方拿着引用跨线程读。
  GimbalMode mode() const;
  GimbalState state() const;
  std::string str(GimbalMode mode) const;

  // 插值出 t 时刻的姿态。逻辑和 CBoard::imu_at 同源（滑动窗口 + slerp），
  // 但实现细节有差异，见 .cpp 里的说明。
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);

  // 两个 send 重载：一个收结构体（standard_mpc 用），一个收裸参数（打符调试用）。
  // 注意前者会**按引用拷贝**结构体再补 CRC，所以调用方传进来的 crc16 会被覆盖。
  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc);

  void send(io::VisionToGimbal VisionToGimbal);

private:
  serial::Serial serial_;

  std::thread thread_;
  // quit_ 用了 atomic（比 CBoard 里的普通 bool 规范），但 mutex_ 保护的
  // 是 mode_/state_，两者分工不同。
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;

  // rx/tx 各一个缓冲区，复用以避免每帧分配。
  // 注意 rx_data_ 只在 read_thread 里访问，所以不需要加锁。
  GimbalToVision rx_data_;
  VisionToGimbal tx_data_;

  GimbalMode mode_ = GimbalMode::IDLE;
  GimbalState state_;
  // 深度 1000：按 200Hz 算能缓冲 5 秒。比 CBoard 的 5000 小，
  // 因为 q(t) 的消费逻辑会主动丢旧帧追上目标时刻，不需要那么深。
  tools::ThreadSafeQueue<std::tuple<Eigen::Quaterniond, std::chrono::steady_clock::time_point>>
    queue_{1000};

  bool read(uint8_t * buffer, size_t size);
  void read_thread();
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP
