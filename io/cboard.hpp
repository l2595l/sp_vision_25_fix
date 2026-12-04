// ============================================================================
// cboard.hpp —— C 板（下位机）CAN 通信接口
//
// CBoard 承担两件互不相关的事：
//   1) 上行：接收 IMU 四元数 + 弹速/模式，并提供 imu_at(t) 的时间插值
//   2) 下行：把 yaw/pitch/距离打包成 8 字节 CAN 帧
//
// 这个类的复杂度几乎全在「时间」上——它是整条视觉时间轴的唯一数据源。
// ============================================================================

#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "io/command.hpp"
#include "io/socketcan.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
// 工作模式，由下位机（遥控器拨杆）决定，视觉端只读。
//   idle      待机，视觉不做任何事（但主循环仍需睡眠，否则会空转吃满一个核）
//   auto_aim  自瞄
//   small_buff 小能量机关
//   big_buff  大能量机关
//   outpost   打前哨站
// MODES 是给日志打印用的字符串表，**顺序必须和枚举严格一致**，
// 否则日志会打印出错误的模式名（越界时还会崩）。
enum Mode
{
  idle,
  auto_aim,
  small_buff,
  big_buff,
  outpost
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// 哨兵专有
// 哨兵有两个枪管，下位机告诉视觉当前用哪一侧（影响弹道补偿的横向偏移）。
// 其他兵种这个字段恒为 left_shoot，可以忽略。
enum ShootMode
{
  left_shoot,
  right_shoot,
  both_shoot
};
const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

class CBoard
{
public:
  // ---- 四个 public 成员，都是「下位机告诉视觉的状态」----
  // 弹速，m/s。Aimer 用它算飞行时间，进而算提前量。
  // 弹速会在比赛中变化（摩擦轮转速、电池电压），所以必须实时读，不能写死。
  double bullet_speed;
  Mode mode;
  ShootMode shoot_mode;
  double ft_angle;  //无人机专有

  CBoard(const std::string & config_path);

  // 给定任意时刻，插值出那一刻的云台姿态。
  //
  // 为什么需要它：相机 130fps、IMU 200~500Hz，两者时间戳几乎不可能重合。
  // 直接取「最新一帧」的误差最大可达一个 IMU 周期（5ms）；
  // 云台 720°/s 旋转时 5ms 就是 3.6°，5 米外偏 30cm。
  //
  // 注意：这是**阻塞**调用，会一直 pop 到取出一帧晚于 timestamp 的数据。
  // IMU 断流时会永久卡死（原版没有超时保护）。
  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command) const;

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    // 时间戳是「主机收到这一帧 CAN 的时刻」，不是 IMU 采样时刻。
    // 这一层偏差（下位机发送 + 总线传输 + 驱动中断 + 调度）是时间轴上
    // 第一个、也是最大的系统误差来源。
    std::chrono::steady_clock::time_point timestamp;
  };

  tools::ThreadSafeQueue<IMUData> queue_;  // 必须在can_之前初始化，否则存在死锁的可能
  // 上面这条注释很关键，解释一下：
  // 成员按**声明顺序**构造。can_ 一构造完就开始收 CAN 帧，回调里会 push 到 queue_。
  // 如果 can_ 声明在 queue_ 之前，就会出现「往还没构造好的队列里 push」→ 未定义行为。
  // 所以 queue_ 必须写在前面。改这个顺序会引入极难复现的启动期崩溃。

  SocketCAN can_;
  // 滑动窗口的两个端点，由 imu_at() 维护：
  //   data_ahead_  时间上更早的那帧（名字容易误解，是按队列位置命名的）
  //   data_behind_ 时间上更晚的那帧
  // data_behind_ 的初始值由构造函数里两次 pop 填入——因为回调可能在
  // 构造函数体执行前就已经跑起来了，不预填就是未初始化的垃圾值。
  IMUData data_ahead_;
  IMUData data_behind_;

  // 三个 CAN id，从配置读，必须和电控侧的定义一致：
  //   quaternion_canid_   收 IMU 姿态
  //   bullet_speed_canid_ 收弹速/模式
  //   send_canid_         发指令
  int quaternion_canid_, bullet_speed_canid_, send_canid_;

  // CAN 收包回调。由 SocketCAN 的接收线程调用，**不在主线程**。
  // 所以它里面只能做「解码 + 入队」这种轻量操作，绝不能做耗时的事（比如推理）。
  void callback(const can_frame & frame);

  // 注意这个函数的签名有点怪：既有副作用（写三个 can_id 成员），又返回值。
  // 而且它是在初始化列表里被调用的，属于「在构造过程中修改正在构造的对象」。
  // 能工作但脆弱，作者自己标了「实现方式有待改进」。
  std::string read_yaml(const std::string & config_path);
};

}  // namespace io

#endif  // IO__CBOARD_HPP
