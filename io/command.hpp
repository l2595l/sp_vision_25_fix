// ============================================================================
// command.hpp —— 视觉 → 下位机的指令结构
//
// 这是整条链路的「出口数据形态」。它很小，但决定了系统能力的天花板：
// 协议里有什么，下位机才能用什么。
//
// ★ 关键限制：**只有位置，没有速度/加速度前馈**。
//   而 MPC（TinyMPC）的产物正是一条带 yaw_vel / yaw_acc / pitch_vel / pitch_acc
//   的轨迹——所以 MPC 算出来的前馈在这条通路上**根本发不出去**。
//   这是"MPC 上赛季毫无用处"的直接技术原因之一。
//   （另一条通路 io::Gimbal 的串口协议是 64 字节，有这些字段，但步兵不用串口）
// ============================================================================

#ifndef IO__COMMAND_HPP
#define IO__COMMAND_HPP

namespace io
{
struct Command
{
  // ⚠️ 这两个 bool **没有默认初始化**，是未定义值。
  // 局部变量 io::Command cmd; 之后如果忘了赋值 control/shoot，读到的是垃圾。
  // （Aimer 返回时会显式填所有字段，所以主链路上没出问题；
  //   但 auto_buff 那条路径里 `io::Command buff_command;` 就是裸声明的，
  //   虽然紧接着两个分支都会赋值，逻辑上还算安全）
  bool control;  // 是否接管控制权。false 时下位机应该忽略后续字段
  bool shoot;    // 是否开火

  // 单位：弧度。目标云台的绝对 yaw / pitch 角。
  // 注意是**绝对角**不是增量——下位机拿它和当前角做差得到误差。
  // 这个设计意味着「视觉必须知道世界坐标系的方向」，所以 IMU 姿态是必需的。
  double yaw;
  double pitch;

  // 水平距离（米），**只有无人机用**。
  // 计算方式见 commandgener.cpp：sqrt(cx² + cy²)，取的是整车旋转中心。
  // 注意 CBoard::send() 里 ×1e4 转 int16，量程只有 ±3.27 米——
  // 超过就会溢出。步兵实际上不会用到这个字段（有默认值 0）。
  double horizon_distance = 0;  //无人机专有
};

}  // namespace io

#endif  // IO__COMMAND_HPP
