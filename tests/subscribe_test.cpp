// =============================================================================
// subscribe_test.cpp —— ROS2 接收端测试（只收，不发）
//
// 【用途】验证 subscribe2nav 的通路：订阅 enemy_status，把收到的敌方无敌编号打出来。
//   配合 publish_test / topic_loop_test 可以两端对着排查"话题名拼错 / 消息类型不匹配"。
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

  int i = 0;
  while (!exiter.exit()) {
    auto x = ros2.subscribe_enemy_status();
    // tools::logger()->info("invincible enemy ids size is{}", x.size());
    for (const auto & id : x) {
      tools::logger()->info("id:{}", id);
    }
    // i++;

    std::this_thread::sleep_for(std::chrono::microseconds(500));
    // if (i > 1000) break;
  }
  return 0;
}
