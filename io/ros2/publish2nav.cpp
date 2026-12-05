// =============================================================================
// publish2nav.cpp —— 目标位置发布者的实现
//
// 整条链路只有三步：构造发布者 → 拼字符串 → publish。
// 真正值得注意的是**序列化格式**（见下）。
// =============================================================================

#include "publish2nav.hpp"

#include <Eigen/Dense>
#include <chrono>
#include <memory>
#include <thread>

#include "tools/logger.hpp"

namespace io
{

Publish2Nav::Publish2Nav() : Node("auto_aim_target_pos_publisher")
{
  // 队列深度 10：允许积压 10 条（对 130fps 的视觉来说只有 77ms，实际几乎不积压）
  publisher_ = this->create_publisher<std_msgs::msg::String>("auto_aim_target_pos", 10);

  RCLCPP_INFO(this->get_logger(), "auto_aim_target_pos_publisher node initialized.");
}

Publish2Nav::~Publish2Nav()
{
  RCLCPP_INFO(this->get_logger(), "auto_aim_target_pos_publisher node shutting down.");
}

void Publish2Nav::send_data(const Eigen::Vector4d & target_pos)
{
  // 创建消息
  auto message = std::make_shared<std_msgs::msg::String>();

  // 将 Eigen::Vector3d 数据转换为字符串并存储在消息中
  // 格式："x,y,z,yaw"，各分量由 std::to_string 输出（默认 6 位小数）
  // ⚠️ 用逗号分隔而不是空格，是为了让接收端能直接用 split(',')；
  //    但 std::to_string 在部分平台上对非常小的负数会输出 "-0.000000"，
  //    接收端如果做严格数值比较可能误判。
  message->data = std::to_string(target_pos[0]) + "," + std::to_string(target_pos[1]) + "," +
                  std::to_string(target_pos[2]) + "," + std::to_string(target_pos[3]);

  // 发布消息
  publisher_->publish(*message);

  // RCLCPP_INFO(
  //   this->get_logger(), "auto_aim_target_pos_publisher node sent message: '%s'",
  //   message->data.c_str());
}

void Publish2Nav::start()
{
  RCLCPP_INFO(this->get_logger(), "auto_aim_target_pos_publisher node starting to spin...");
  // spin 直到 rclcpp::shutdown()；shared_from_this() 要求对象由 shared_ptr 管理
  rclcpp::spin(this->shared_from_this());
}

}  // namespace io
