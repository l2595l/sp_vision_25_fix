#ifndef AUTO_AIM__TRACKER_HPP
#define AUTO_AIM__TRACKER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <list>
#include <string>

#include "armor.hpp"
#include "solver.hpp"
#include "target.hpp"
#include "tasks/omniperception/perceptron.hpp"
#include "tools/thread_safe_queue.hpp"

// =============================================================================
// tracker.hpp —— 状态机 + 目标管理（"该看谁、要不要重置"的决策层）
//
// 【职责】它不做几何、不做滤波，只做三件事：
//   1. 过滤：丢掉颜色不对（队友）、编号不对、明显离群的观测
//   2. 状态机：跟踪一个目标的全生命周期（见 state_machine）
//   3. 选板/选车：多辆车同时在视野里时，决定"跟哪一辆、打哪一块"
//
// 【五状态机】（tracker.cpp:state_machine）
//   detect    → 正在积累观测（还没确认是不是真目标）
//   tracking  → 已确认，正常跟踪
//   temp_lost → 短暂丢失（遮挡、转板），保持预测继续等
//   lost      → 长时间丢失，准备释放
//   idle      → 没有目标
//   阈值来自 yaml：min_detect_count（确认需要的帧数）、max_temp_lost_count（容忍帧数）
//
// 【两个 track 重载的区别】
//   第一个：单相机（步兵/英雄/无人机）——输入一个装甲板列表
//   第二个：多相机（哨兵）——输入 4 路 DetectionResult 的队列，内部先做融合与
//           优先级仲裁，再走同一套状态机
// =============================================================================

namespace auto_aim
{
class Tracker
{
public:
  Tracker(const std::string & config_path, Solver & solver);

  // 当前状态名（detect/tracking/temp_lost/lost/idle），给 logger 和调试界面用
  std::string state() const;

  // 单相机版本：返回当前所有"活着的"目标（通常只有 1 个，哨兵场景可能多个）
  //   armors        : 输入输出参数——内部的 Solver::solve 会把世界坐标写回这些 Armor
  //   use_enemy_color: false 时不过滤颜色（调试/标定用）
  std::list<Target> track(
    std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
    bool use_enemy_color = true);

  // 多相机版本（哨兵）：额外返回被选中的那一路 DetectionResult（用于可视化/上报）
  std::tuple<omniperception::DetectionResult, std::list<Target>> track(
    const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
    std::chrono::steady_clock::time_point t, bool use_enemy_color = true);

private:
  Solver & solver_;            // 引用：Tracker 不拥有 Solver（Solver 生命周期更长）
  Color enemy_color_;          // 己方颜色，用于过滤队友
  int min_detect_count_;       // detect → tracking 需要连续命中几帧
  int max_temp_lost_count_;    // tracking → lost 的容忍帧数
  int detect_count_;           // 当前连续命中计数
  int temp_lost_count_;        // 当前连续丢失计数
  int outpost_max_temp_lost_count_;   // 前哨站的容忍帧数（单独一套，因为它是静止靶）
  int normal_temp_lost_count_;        // 普通兵种的容忍帧数
  std::string state_, pre_state_;     // 当前/上一次状态（用于检测状态跳变）
  Target target_;                     // 当前跟踪的唯一目标（哨兵也只用这一个）
  std::chrono::steady_clock::time_point last_timestamp_;
  ArmorPriority omni_target_priority_;  // 哨兵多路融合后选定的优先级

  // 画面中心点。用于"优先选靠近画面中心的装甲板"这条策略。
  // 【优化】原来写死 1440×1080，换相机（mvs/sentry 配置分辨率不同）后策略失效。
  // 现在从 yaml 的 image_width / image_height 读取，读不到才用 1440×1080 兜底。
  cv::Point2f img_center_{720.0f, 540.0f};

  // 状态机推进。found = 本帧是否匹配到了目标
  void state_machine(bool found);

  // 状态为 idle/lost 时调用：从候选装甲板里挑一块，尝试初始化一个新 Target。
  // 返回 true 表示成功建立目标。
  bool set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t);

  // 已有目标时调用：把本帧观测喂给 Target::update，并检查收敛/发散。
  // 返回 false 表示本帧没有匹配到属于当前目标的装甲板（即"丢失"）。
  bool update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TRACKER_HPP