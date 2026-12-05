// =============================================================================
// subscribe2nav.hpp —— 导航/决策 → 哨兵：订阅"敌方无敌状态"与"指定目标"
//
// 【两个话题，都是 sp_msgs 包里的自定义消息】
//   enemy_status  : EnemyStatusMsg，字段 invincible_enemy_ids（哪些编号处于无敌）
//                   用途：场上有人刚复活/处于无敌，打它没用，要换目标
//   autoaim_target: AutoaimTargetMsg，字段 target_ids（决策层要求优先打谁）
//                   用途：多目标时由上层策略指定，而不是视觉自己按距离挑
//
// 【回调里的"清空 + 压入"模式】
//   两个 callback 都是先 clear() 再 push()，队列深度 1 —— 永远只保留最新一条。
//   然后启动一个 1500ms 的 wall_timer，若 1.5 秒内没有新消息就清空队列。
//   这是为了实现"消息超时即视为无效"：敌方状态是易变的，1.5 秒前的数据不能信。
//
// ⚠️ 两个隐患：
//   1. 每次收到消息（>2 条后）都会 cancel 旧 timer 再建新 timer。
//      130Hz 的消息流下等于每秒创建 130 个 timer —— ROS2 的 timer 是堆对象，
//      这里存在持续的创建/销毁开销（虽然不至于出错，但不优雅）。
//   2. 回调在 spin 线程里执行，而 subscribe_* 在主循环线程里调 back(msg)，
//      队列本身有锁所以安全；但 clear() 与 back() 之间有窗口期，
//      可能取到空队列的默认构造 msg（back() 打印错误后 value 未变，即默认值）。
// =============================================================================

#ifndef IO__SUBSCRIBE2NAV_HPP
#define IO__SUBSCRIBE2NAV_HPP

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <sp_msgs/msg/detail/autoaim_target_msg__struct.hpp>
#include <vector>

#include "sp_msgs/msg/autoaim_target_msg.hpp"
#include "sp_msgs/msg/enemy_status_msg.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
class Subscribe2Nav : public rclcpp::Node
{
public:
  Subscribe2Nav();

  ~Subscribe2Nav();

  // 阻塞式 spin（单独线程）
  void start();

  // 取最新一条敌方无敌状态；队列空则返回空 vector
  std::vector<int8_t> subscribe_enemy_status();

  // 取最新一条"指定目标"；队列空则返回空 vector
  std::vector<int8_t> subscribe_autoaim_target();

private:
  void enemy_status_callback(const sp_msgs::msg::EnemyStatusMsg::SharedPtr msg);
  void autoaim_target_callback(const sp_msgs::msg::AutoaimTargetMsg::SharedPtr msg);

  int enemy_status_counter_;      // 累计收到条数（≥2 后才启用超时清理）
  int autoaim_target_counter_;

  rclcpp::TimerBase::SharedPtr enemy_status_timer_;      // 1.5s 无消息则清空
  rclcpp::TimerBase::SharedPtr autoaim_target_timer_;

  rclcpp::Subscription<sp_msgs::msg::EnemyStatusMsg>::SharedPtr enemy_status_subscription_;
  rclcpp::Subscription<sp_msgs::msg::AutoaimTargetMsg>::SharedPtr autoaim_target_subscription_;

  // 深度 1 的缓存队列：回调写、主循环读（跨线程，靠队列内部的锁保证安全）
  tools::ThreadSafeQueue<sp_msgs::msg::EnemyStatusMsg> enemy_statue_queue_;   // 注意：拼写 statue（原文如此）
  tools::ThreadSafeQueue<sp_msgs::msg::AutoaimTargetMsg> autoaim_target_queue_;
};
}  // namespace io

#endif  // IO__SUBSCRIBE2NAV_HPP
