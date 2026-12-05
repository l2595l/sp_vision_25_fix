// ============================================================================
// decider.hpp —— 哨兵全向感知决策器声明
//
// 三个 decide 重载对应哨兵的三代实现：
//   五参数（usbcam1 + usbcam2 + back）  → sentry.cpp，三路轮询
//   三参数（back）                      → sentry_bp.cpp，单相机降级
//   一个 vector<DetectionResult>        → sentry_multithread.cpp，并行感知结果
//
// 除此之外还有一批「辅助决策」的公开方法：过滤、定优先级、排序、
// 以及从导航/裁判系统同步「无敌名单」「指定目标」。
//
// 注意类里持有一个 YOLO detector_ 成员，但三个 decide 都要求**外部再传一个 yolo**。
// 也就是说这个成员从未被使用 —— 又一处「构造了但不用」的浪费
// （和 YOLOV8 里的 Detector、YOLO11 原来的 Detector 同一类问题）。
// 而且它构造时会加载一份模型，直接拖慢启动。
// ============================================================================

#ifndef OMNIPERCEPTION__DECIDER_HPP
#define OMNIPERCEPTION__DECIDER_HPP

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <iostream>
#include <list>
#include <unordered_map>

#include "detection.hpp"
#include "io/camera.hpp"
#include "io/command.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace omniperception
{
class Decider
{
public:
  Decider(const std::string & config_path);

  // 五参数：三路轮询（每帧只看一路，count_ 转圈）
  io::Command decide(
    auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & usbcam1,
    io::USBCamera & usbcam2, io::Camera & back_cammera);

  // 三参数：只用后相机
  io::Command decide(
    auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::Camera & back_cammera);

  // 检测结果队列：给并行感知用（列表已由 sort() 排过）
  io::Command decide(const std::vector<DetectionResult> & detection_queue);

  // 下面这几个都是 **public** 辅助方法，说明外部（perceptron / sentry 主循环）
  // 会直接调用它们，而不是全走 decide 一个入口。
  // 这也是为什么 Decider 更像「工具箱」而不是「一个决策函数」。
  Eigen::Vector2d delta_angle(
    const std::list<auto_aim::Armor> & armors, const std::string & camera);

  // 返回「过滤后是否为空」。注意语义：true = 什么都没剩下。
  bool armor_filter(std::list<auto_aim::Armor> & armors);

  void set_priority(std::list<auto_aim::Armor> & armors);
  //对队列中的每一个DetectionResult进行过滤，同时将DetectionResult排序
  // ⚠️ 这个函数内部有一处对空 list 调 front() 的 UB，详见 .cpp 的 sort() 说明。
  void sort(std::vector<DetectionResult> & detection_queue);

  // 给导航的目标信息包：[x, y, 1, name+1]（云台坐标系，不是世界坐标系）
  Eigen::Vector4d get_target_info(
    const std::list<auto_aim::Armor> & armors, const std::list<auto_aim::Target> & targets);

  // 从裁判系统同步「刚复活的无敌敌人」名单（协议编号从 1 开始，内部减 1）
  void get_invincible_armor(const std::vector<int8_t> & invincible_enemy_ids);

  // 从导航接收「指定打谁」的名单（带范围检查，比上面那个严谨）
  void get_auto_aim_target(
    std::list<auto_aim::Armor> & armors, const std::vector<int8_t> & auto_aim_target);

private:
  // 注意 img_width_/img_height_ 是 int，但构造里用 as<double>() 读再隐式截断。
  // 对 1920/1080 这种整数没问题，但类型不一致说明作者没细想。
  int img_width_;
  int img_height_;
  // 两套 FOV：fov_* 是相机原始视场，new_fov_* 是裁剪后的等效视场。
  // 实际计算只用 new_ 那套（fov_* 读了但没用到，又一处死成员）。
  double fov_h_, new_fov_h_;
  double fov_v_, new_fov_v_;
  // mode_ 决定用哪张优先级表（1 = MODE_ONE，2 = MODE_TWO）。
  // 声明成 int 而不是 PriorityMode 枚举，是「配置值直接塞进来」的实用主义写法。
  int mode_;
  // 三路轮询的游标，只增不减地 0→1→2→0 循环
  int count_;

  auto_aim::Color enemy_color_;
  // ★ 从未被使用的成员（三个 decide 都要求外部传 yolo）。
  //   但构造时照样加载了一份模型 —— 启动时间的浪费。
  auto_aim::YOLO detector_;
  std::vector<auto_aim::ArmorName> invincible_armor_;  //无敌状态机器人编号,英雄为1，哨兵为6

  // 定义ArmorName到ArmorPriority的映射类型
  using PriorityMap = std::unordered_map<auto_aim::ArmorName, auto_aim::ArmorPriority>;

  // 两张优先级表：**非 static 的 const 成员**。
  // 这意味着每个 Decider 对象都会构造两份 unordered_map（各 9 个节点，有堆分配）。
  // 实际上它们是编译期就固定的数据，应该写成 `static const`（或 constexpr 数组），
  // 那样所有对象共享一份，且省掉构造/析构开销。
  //
  // mode1：步兵优先（3/4 号最优先，工程排第四）
  // mode2：工程优先（two 最优先，其余步兵第二）
  // 两张表都完整覆盖了 9 个 ArmorName，所以 .at() 不会抛异常。
  const PriorityMap mode1 = {
    {auto_aim::ArmorName::one, auto_aim::ArmorPriority::second},
    {auto_aim::ArmorName::two, auto_aim::ArmorPriority::forth},
    {auto_aim::ArmorName::three, auto_aim::ArmorPriority::first},
    {auto_aim::ArmorName::four, auto_aim::ArmorPriority::first},
    {auto_aim::ArmorName::five, auto_aim::ArmorPriority::third},
    {auto_aim::ArmorName::sentry, auto_aim::ArmorPriority::third},
    {auto_aim::ArmorName::outpost, auto_aim::ArmorPriority::fifth},
    {auto_aim::ArmorName::base, auto_aim::ArmorPriority::fifth},
    {auto_aim::ArmorName::not_armor, auto_aim::ArmorPriority::fifth}};

  const PriorityMap mode2 = {
    {auto_aim::ArmorName::two, auto_aim::ArmorPriority::first},
    {auto_aim::ArmorName::one, auto_aim::ArmorPriority::second},
    {auto_aim::ArmorName::three, auto_aim::ArmorPriority::second},
    {auto_aim::ArmorName::four, auto_aim::ArmorPriority::second},
    {auto_aim::ArmorName::five, auto_aim::ArmorPriority::second},
    {auto_aim::ArmorName::sentry, auto_aim::ArmorPriority::third},
    {auto_aim::ArmorName::outpost, auto_aim::ArmorPriority::third},
    {auto_aim::ArmorName::base, auto_aim::ArmorPriority::third},
    {auto_aim::ArmorName::not_armor, auto_aim::ArmorPriority::third}};
};

// 注意这个枚举定义在类**外面**（在 namespace 里），而 mode_ 是 int。
// 所以配置文件里的 mode 值直接和 MODE_ONE/MODE_TWO 比较，没有类型约束——
// 写 3 也不会报错，只是永远走 mode2 分支。
enum PriorityMode
{
  MODE_ONE = 1,
  MODE_TWO
};

}  // namespace omniperception

#endif
