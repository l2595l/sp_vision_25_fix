// =============================================================================
// ros2.cpp —— ROS2 门面的实现，全部是转发，唯一有逻辑的是线程管理
//
// 【顺序很重要】
//   构造：rclcpp::init → 建两个节点 → 各起一个 spin 线程
//   析构：rclcpp::shutdown → join 两个线程
//
// 为什么 shutdown 要在 join 之前：shutdown 会让 rclcpp::spin() 返回，
// 线程才能退出；反过来 join 会永久卡住。
//
// ⚠️ 一个小隐患：两个节点的创建顺序决定了命名，但 spin 线程是并行跑的。
//    如果在 init 之后、spin 之前有别的线程 publish，消息会丢（ROS2 的发现过程还没完成）。
//    实际使用中第一次 publish 发生在主循环里，此时已经过了几百毫秒，所以没问题。
// =============================================================================

#include "ros2.hpp"
namespace io
{
ROS2::ROS2()
{
  // 0 个参数：不解析命令行（因为 main 的 argv 在这里拿不到）
  rclcpp::init(0, nullptr);

  publish2nav_ = std::make_shared<Publish2Nav>();

  subscribe2nav_ = std::make_shared<Subscribe2Nav>();

  publish_spin_thread_ = std::make_unique<std::thread>([this]() { publish2nav_->start(); });

  subscribe_spin_thread_ = std::make_unique<std::thread>([this]() { subscribe2nav_->start(); });
}

ROS2::~ROS2()
{
  // 先 shutdown 让 spin 返回，再 join（顺序反了会死锁）
  rclcpp::shutdown();
  publish_spin_thread_->join();
  subscribe_spin_thread_->join();
}

void ROS2::publish(const Eigen::Vector4d & target_pos) { publish2nav_->send_data(target_pos); }

std::vector<int8_t> ROS2::subscribe_enemy_status()
{
  return subscribe2nav_->subscribe_enemy_status();
}

std::vector<int8_t> ROS2::subscribe_autoaim_target()
{
  return subscribe2nav_->subscribe_autoaim_target();
}

}  // namespace io
