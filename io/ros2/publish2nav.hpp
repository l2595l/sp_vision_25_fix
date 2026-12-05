// =============================================================================
// publish2nav.hpp —— 哨兵 → 导航：发布"当前瞄准目标的位置"
//
// 【为什么要给导航发目标位置】
//   哨兵在场上需要"跟着目标移动"（走向敌方半场）。视觉选定了打谁，
//   这个目标的世界坐标就是导航最可靠的方位来源——比让导航自己看更准。
//
// ⚠️ 消息类型是 std_msgs/msg/String，内容是 "x,y,z,yaw" 拼成的字符串。
//    这是最省事但最脆弱的做法：
//      - 没有 schema，改字段两边必须同时改
//      - std::to_string 固定保留 6 位小数，字符串长度随数值变化（10~40 字节）
//      - 接收方必须自己 split + atof，错一位就整条消息废掉
//    正规做法是自定义 msg（本项目其实已有 sp_msgs 包，subscribe2nav 就用了）。
// =============================================================================

#ifndef IO__PBLISH2NAV_HPP
#define IO__PBLISH2NAV_HPP

#include <Eigen/Dense>  // For Eigen::Vector3d
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

namespace io
{
class Publish2Nav : public rclcpp::Node
{
public:
  Publish2Nav();   // 创建节点，话题名 auto_aim_target_pos

  ~Publish2Nav();

  // 阻塞式 spin（在 ROS2 门面里被单独一个线程调用）
  void start();

  // 把 (x, y, z, yaw) 序列化成字符串并发布
  void send_data(const Eigen::Vector4d & data);

private:
  // ROS2 发布者
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
};

}  // namespace io

#endif  // Publish2Nav_HPP_
