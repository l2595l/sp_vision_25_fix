// =============================================================================
// publish_test.cpp —— ROS2 发送端测试（只发，不收）
//
// 【用途】验证 publish2nav 的通路：每秒发一条 "i,i+1,1,name"，
//   在另一台机器（或另一个终端）跑 `ros2 topic echo auto_aim_target_pos` 看有没有数据。
//
// ⚠️ 只有装了 ROS2 才会被编译（CMake 里 if(ROS2_FOUND)）。
// ⚠️ 内容是拼出来的字符串，不是结构化消息——接收端要自己 split(',')。
// =============================================================================

#include <rclcpp/rclcpp.hpp>
#include <thread>

#include "io/ros2/ros2.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"

int main(int argc, char ** argv)
{
  tools::Exiter exiter;
  io::ROS2 ros2;

  double i = 0;
  while (!exiter.exit()) {
    Eigen::Vector4d data{i, i + 1, 1, auto_aim::ArmorName::sentry + 1};
    ros2.publish(data);
    i++;

    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (i > 1000) break;
  }
  return 0;
}
