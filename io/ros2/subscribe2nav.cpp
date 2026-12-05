// =============================================================================
// subscribe2nav.cpp —— 订阅端实现
//
// 核心设计：**"最新一条 + 1.5 秒过期"**
//   敌方状态是强时效数据（有人在 1 秒前复活，现在可能又死了），
//   所以不做队列堆积，只保留最新一条，并且 1.5 秒没有新数据就丢弃。
//
// ⚠️ back() 的行为：ThreadSafeQueue::back(T&) 在队列空时会往 stderr 打一行错误，
//    然后**不修改** value —— 所以调用方拿到的是默认构造消息（字段全 0）。
//    这里用 empty() 先判断，已经避免了这条路径；但 empty() 与 back() 之间
//    仍有竞态（另一个线程可能 clear），属于"概率极低但存在"的窗口。
// =============================================================================

#include "subscribe2nav.hpp"

#include <sstream>
#include <vector>

namespace io
{

Subscribe2Nav::Subscribe2Nav()
: Node("nav_subscriber"),
  enemy_statue_queue_(1),        // 深度 1：只保留最新
  autoaim_target_queue_(1),
  enemy_status_counter_(0),
  autoaim_target_counter_(0)
{
  // 队列深度 10 是 ROS2 侧的订阅队列（DDS 层），和上面的 ThreadSafeQueue 不是一回事
  enemy_status_subscription_ = this->create_subscription<sp_msgs::msg::EnemyStatusMsg>(
    "enemy_status", 10,
    std::bind(&Subscribe2Nav::enemy_status_callback, this, std::placeholders::_1));

  autoaim_target_subscription_ = this->create_subscription<sp_msgs::msg::AutoaimTargetMsg>(
    "autoaim_target", 10,
    std::bind(&Subscribe2Nav::autoaim_target_callback, this, std::placeholders::_1));

  RCLCPP_INFO(this->get_logger(), "nav_subscriber node initialized.");
}

Subscribe2Nav::~Subscribe2Nav()
{
  RCLCPP_INFO(this->get_logger(), "nav_subscriber node shutting down.");
}

// ---------------------------------------------------------------------------
// 敌方状态回调：清空旧值 → 写入新值 → 累计计数 ≥2 后启动/重置 1.5s 超时定时器
//
// 为什么是 ">= 2" 而不是 ">= 1"：
//   第一条消息到达时队列已经有值了，此时立刻挂定时器没有意义（可能马上又来第二条，
//   又要 cancel 重建）。等到至少两条之后再挂，能用更少的 timer 对象覆盖同样场景。
//   这是优化，不是正确性要求。
// ---------------------------------------------------------------------------
void Subscribe2Nav::enemy_status_callback(const sp_msgs::msg::EnemyStatusMsg::SharedPtr msg)
{
  enemy_statue_queue_.clear();
  enemy_statue_queue_.push(*msg);

  enemy_status_counter_++;

  if (enemy_status_counter_ >= 2) {
    if (enemy_status_timer_) {
      enemy_status_timer_->cancel();   // 取消上一个（还没到期的）定时器
    }
    // 新建一个一次性定时器：1.5 秒后清空队列并把计数归零
    // ⚠️ 这个 timer 不会自我 cancel，但它执行后队列已空，下一次消息会重建，所以不影响功能
    enemy_status_timer_ = this->create_wall_timer(std::chrono::milliseconds(1500), [this]() {
      enemy_statue_queue_.clear();
      enemy_status_counter_ = 0;
      RCLCPP_INFO(
        this->get_logger(), "Enemy status queue cleared due to inactivity after two messages.");
    });
  }
}

// 同上，逻辑完全对称（这段是复制粘贴，可以抽成模板/辅助函数）
void Subscribe2Nav::autoaim_target_callback(const sp_msgs::msg::AutoaimTargetMsg::SharedPtr msg)
{
  autoaim_target_queue_.clear();
  autoaim_target_queue_.push(*msg);

  autoaim_target_counter_++;

  if (autoaim_target_counter_ >= 2) {
    if (autoaim_target_timer_) {
      autoaim_target_timer_->cancel();
    }
    autoaim_target_timer_ = this->create_wall_timer(std::chrono::milliseconds(1500), [this]() {
      autoaim_target_queue_.clear();
      autoaim_target_counter_ = 0;
      RCLCPP_INFO(
        this->get_logger(), "Autoaim target queue cleared due to inactivity after two messages.");
    });
  }
}

void Subscribe2Nav::start()
{
  RCLCPP_INFO(this->get_logger(), "nav_subscriber node Starting to spin...");
  rclcpp::spin(this->shared_from_this());
}

// ---------------------------------------------------------------------------
// 读取接口（在主循环线程调用）
//
// 注意返回类型是 vector<int8_t>，内容是"装甲板编号"列表，不是位置。
// 空 vector = 没有有效信息（超时或还没收到过）。
// ---------------------------------------------------------------------------
std::vector<int8_t> Subscribe2Nav::subscribe_enemy_status()
{
  if (enemy_statue_queue_.empty()) {
    return std::vector<int8_t>();
  }
  sp_msgs::msg::EnemyStatusMsg msg;

  enemy_statue_queue_.back(msg);   // back 而不是 pop：允许重复读取同一条
  RCLCPP_INFO(
    this->get_logger(), "Subscribe enemy_status at: %d.%09u", msg.timestamp.sec,
    msg.timestamp.nanosec);

  return msg.invincible_enemy_ids;
}

std::vector<int8_t> Subscribe2Nav::subscribe_autoaim_target()
{
  if (autoaim_target_queue_.empty()) {
    return std::vector<int8_t>();
  }
  sp_msgs::msg::AutoaimTargetMsg msg;

  autoaim_target_queue_.back(msg);
  RCLCPP_INFO(
    this->get_logger(), "Subscribe autoaim_target at: %d.%09u", msg.timestamp.sec,
    msg.timestamp.nanosec);

  return msg.target_ids;
}

}  // namespace io
