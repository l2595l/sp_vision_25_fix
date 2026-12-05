// =============================================================================
// ros2.hpp —— ROS2 通信门面（哨兵与导航/决策模块的数据交换）
//
// 【只在哨兵上使用】
//   sentry.cpp / sentry_bp.cpp 会 `io::ROS2 ros2;`，然后：
//     ros2.publish(Vector4d)                  → 把选中的目标位置发给导航
//     ros2.subscribe_enemy_status()           → 收"哪些敌人处于无敌状态"
//     ros2.subscribe_autoaim_target()         → 收"决策要求打哪个编号"
//   而 CMake 里这三个文件是 **if(ROS2_FOUND)** 条件编译的——没装 ROS2 时
//   sentry 系列根本不会被构建，这就是为什么在 build/ 里找不到它们。
//
// 【结构】这层只是转发，真正的实现在 publish2nav / subscribe2nav：
//   本类持有一个 Publish2Nav 节点 + 一个 Subscribe2Nav 节点，
//   每个节点各开一个线程跑 rclcpp::spin（ROS2 的 spin 是阻塞的，必须独占线程）。
//
// ⚠️ 注意 rclcpp::init(0, nullptr) 在构造函数里调用、shutdown 在析构里调用。
//    这意味着**同一个进程只能有一个 io::ROS2 实例**，也不能和其它 rclcpp 使用者共存。
// =============================================================================

#ifndef IO__ROS2_HPP
#define IO__ROS2_HPP

#include "publish2nav.hpp"
#include "subscribe2nav.hpp"

namespace io
{
class ROS2
{
public:
  ROS2();   // rclcpp::init + 创建两个节点 + 起两个 spin 线程

  ~ROS2();  // rclcpp::shutdown + join 两个线程

  // 把目标位置 (x, y, z, yaw) 以 "x,y,z,yaw" 的字符串形式发到 auto_aim_target_pos 话题
  void publish(const Eigen::Vector4d & target_pos);

  // 敌方无敌状态（按装甲板编号）。队列空时返回空 vector
  std::vector<int8_t> subscribe_enemy_status();

  // 决策层指定的自瞄目标编号。当前 sentry.cpp 里这行是注释掉的
  std::vector<int8_t> subscribe_autoaim_target();

  // 通用发布者工厂。
  // ⚠️ 内部 detach 了一个 spin 线程，且这个线程永远不会退出（node 被 shared_ptr 续命）
  //    → 每调用一次泄漏一个线程 + 一个 node。当前项目中无人调用。
  template <typename T>
  std::shared_ptr<rclcpp::Publisher<T>> create_publisher(
    const std::string & node_name, const std::string & topic_name, size_t queue_size)
  {
    auto node = std::make_shared<rclcpp::Node>(node_name);

    auto publisher = node->create_publisher<T>(topic_name, queue_size);

    // 运行一个单独的线程来 spin 这个节点，确保消息可以被正确发布
    std::thread([node]() { rclcpp::spin(node); }).detach();

    return publisher;
  }

private:
  std::shared_ptr<Publish2Nav> publish2nav_;      // 上行：视觉 → 导航
  std::shared_ptr<Subscribe2Nav> subscribe2nav_;  // 下行：导航/决策 → 视觉

  std::unique_ptr<std::thread> publish_spin_thread_;
  std::unique_ptr<std::thread> subscribe_spin_thread_;
};

}  // namespace io
#endif
