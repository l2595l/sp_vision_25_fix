// =============================================================================
// dm_imu.hpp —— 达妙（DM）IMU 的串口直读驱动
//
// ⚠️ 全项目**没有任何地方引用它**（grep 过 io/dm_imu 之外无 include）。
//    属于"备选/实验路径"，从未上车。
//
// 【它和下位机 CAN 那条路线的区别】
//   比赛实际用的是 io/cboard 里收到的**四元数**——那是下位机电控做好融合之后发上来的。
//   这个驱动则是直接读 IMU 模块的原始寄存器（加速度 + 陀螺仪 + 欧拉角三组帧），
//   自己把欧拉角转成四元数。也就是说：**融合算法在下位机那里，不在这里**。
//   真要自己融合，还需要写互补滤波或 EKF——而这个类没有做（只是欧拉角直转）。
//
// 【协议格式：一包 57 字节，内含 3 个 19 字节的子帧】
//   每个子帧：帧头(1) 标志(1) 从机ID(1) 寄存器(1) 数据(12) CRC16(2) 帧尾(1)
//     子帧 1：reg=0x01 → 加速度 x/y/z（float，各 4 字节）
//     子帧 2：reg=0x02 → 陀螺仪 x/y/z
//     子帧 3：reg=0x03 → 欧拉角 roll/pitch/yaw（度）
//   12 字节数据 + 4 字节头 = 16 字节参与 CRC（所以 get_crc16 长度传 16）。
//
// ⚠️ 三重可移植性隐患（不要直接搬到别的 IMU 上）：
//   1. `__attribute__((packed))` 是 GCC 扩展，MSVC 不认（需 #pragma pack）
//   2. 把 uint32 当 float 读（`*((float*)&accx_u32)`）违反严格别名规则，
//      -O2 下某些编译器会优化出错误结果；正确写法是 memcpy 或 std::bit_cast
//   3. 结构体直接覆盖到串口缓冲区，依赖"字节序为小端"这一隐含前提
// =============================================================================

#ifndef IO__Dm_Imu_HPP
#define IO__Dm_Imu_HPP

#include <math.h>
#include <serial/serial.h>

#include <Eigen/Geometry>
#include <array>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <thread>

#include "tools/thread_safe_queue.hpp"

namespace io
{

// 一包 57 字节的接收缓冲（3 个 19 字节子帧拼在一起）
struct __attribute__((packed)) IMU_Receive_Frame
{
  uint8_t FrameHeader1;   // 0x55
  uint8_t flag1;          // 0xAA
  uint8_t slave_id1;      // 0x01
  uint8_t reg_acc;        // 0x01 = 加速度
  uint32_t accx_u32;      // 名义上是 uint32，实际是 float 的位模式
  uint32_t accy_u32;
  uint32_t accz_u32;
  uint16_t crc1;
  uint8_t FrameEnd1;      // 0x55

  uint8_t FrameHeader2;
  uint8_t flag2;
  uint8_t slave_id2;
  uint8_t reg_gyro;       // 0x02 = 陀螺仪
  uint32_t gyrox_u32;
  uint32_t gyroy_u32;
  uint32_t gyroz_u32;
  uint16_t crc2;
  uint8_t FrameEnd2;

  uint8_t FrameHeader3;
  uint8_t flag3;
  uint8_t slave_id3;
  uint8_t reg_euler;  //r-p-y   // 0x03 = 欧拉角
  uint32_t roll_u32;
  uint32_t pitch_u32;
  uint32_t yaw_u32;
  uint16_t crc3;
  uint8_t FrameEnd3;
};

// 解析后的物理量（加速度 m/s²、角速度 rad/s、欧拉角 度）
typedef struct
{
  float accx;
  float accy;
  float accz;
  float gyrox;
  float gyroy;
  float gyroz;
  float roll;
  float pitch;
  float yaw;
} IMU_Data;

class DM_IMU
{
public:
  DM_IMU();
  ~DM_IMU();

  // 插值到任意时刻的云台姿态（同 CBoard::imu_at 的思路：滑窗 + slerp）
  // ⚠️ 没有超时保护：串口断流时 queue_.pop 会永久阻塞
  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  void init_serial();          // 打开 /dev/ttyACM0 @921600（失败直接 exit(0)）
  void get_imu_data_thread();  // 接收线程：解析 57 字节包 → 转四元数 → 入队

  serial::Serial serial_;
  std::thread rec_thread_;

  tools::ThreadSafeQueue<IMUData> queue_;   // 深度 5000（约 10~25 秒的缓冲）
  IMUData data_ahead_, data_behind_;        // 夹住目标时刻的两帧

  std::atomic<bool> stop_thread_{false};
  IMU_Receive_Frame receive_data{};  //receive data frame
  IMU_Data data{};
};

}  // namespace io

#endif
