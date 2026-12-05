// =============================================================================
// topic_loop_test.cpp —— ROS2 自发自收环回测试（单机验证通信配置）
//
// 【用途】一个进程里同时当发布者和订阅者，发出去的立刻能收回来。
//   如果能收到，说明 ROS2 环境（DDS、域名、RMW 实现）本身没问题，
//   那么"跨机通信不通"就只可能是网络/DDS 发现问题。
//
// ⚠️ 只有装了 ROS2 才会被编译。
// =============================================================================

#include <rclcpp/rclcpp.hpp>
#include <thread>

#include "io/ros2/ros2.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"

int main(int argc, char ** argv)
{
  tools::Exiter exiter;
  io::ROS2 ros2;
  rclcpp::Clock clock;
  auto string_publisher =
    ros2.create_publisher<sp_msgs::msg::EnemyStatusMsg>("temp_node", "enemy_status", 10);

  int i = 0;
  while (!exiter.exit()) {
    sp_msgs::msg::EnemyStatusMsg msg;
    msg.invincible_enemy_ids = {1, 2, 3};
    msg.timestamp = clock.now();
    string_publisher->publish(msg);
    RCLCPP_INFO(
      rclcpp::get_logger("msg send timestamp is"), "msg.timestamp: %d.%09u", msg.timestamp.sec,
      msg.timestamp.nanosec);

    i++;
    std::this_thread::sleep_for(std::chrono::microseconds(5));

    if (i % 3 == 0) {
      auto x = ros2.subscribe_enemy_status();
      // tools::logger()->info("invincible enemy ids size is{}", x.size());
    }

    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (i > 1000) break;
  }

  return 0;
}
