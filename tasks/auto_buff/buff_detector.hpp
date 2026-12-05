// ============================================================================
// buff_detector.hpp —— 能量机关检测器
//
// 和装甲板检测器的思路差别很大：
//   装甲板：一张图里可能有 0~10 个目标，各自独立
//   能量机关：整张图只有一个圆盘，先找扇叶，再**反推圆心**，再组装成圆盘
//
// 三个入口对应三种用法：
//   detect()        单候选，取置信度最高的那个扇叶（大符：只有 1 片亮）
//   detect_24()     多候选，把多个扇叶一起收（小符：可能同时亮多片）
//   detect_debug()  多候选 + 额外筛选条件，给调试程序用
//
// 注意文件名是 buff_detector，但头文件的 include guard 写的是
// AUTO_BUFF__TRACK_HPP / DETECTOR_HPP —— 说明这个文件是从别的模块
// 改名/复制过来的，guard 没同步改。不影响编译，但会让人误以为有 tracker。
// ============================================================================

#ifndef AUTO_BUFF__TRACK_HPP
#define AUTO_BUFF__TRACK_HPP

#include <yaml-cpp/yaml.h>

#include <deque>
#include <optional>

#include "buff_type.hpp"
#include "tools/img_tools.hpp"
#include "yolo11_buff.hpp"
// 连续丢失多少帧才判定「彻底丢了」。
// 20 帧 @ 130fps ≈ 154ms，比人眨一次眼还短。
// 设计意图：短暂遮挡（队友走过、云台转动出画）不应该清掉状态，
// 因为一旦清掉，重新捕获需要重新判断 target，容易判断错。
const int LOSE_MAX = 20;  // 丢失的阙值
namespace auto_buff
{
class Buff_Detector
{
public:
  Buff_Detector(const std::string & config);

  // 多候选：小符用（可能同时亮 2~3 片）
  // 名字里的 24 大概是「2024 赛季」或某个版本号，仓库里没有说明。
  std::optional<PowerRune> detect_24(cv::Mat & bgr_img);

  // 单候选：大符用（同一时刻只有 1 片亮）
  std::optional<PowerRune> detect(cv::Mat & bgr_img);

  // 调试用的检测，多一个筛选向量 v：只保留「到圆心的方向与 v 一致」的扇叶。
  // 注意它**不更新状态机**（不碰 status_/lose_/last_powerrune_），
  // 所以可以在不干扰主循环的情况下反复调用。
std::optional<PowerRune> detect_debug(cv::Mat & bgr_img, cv::Point2f v);

private:
  // 灰度 → 二值化 → 膨胀。给 get_r_center 做轮廓提取用。
  void handle_img(const cv::Mat & bgr_img, cv::Mat & dilated_img);

  // 由若干扇叶反推旋转中心。这是最"玄"的一个函数，全靠启发式。
  cv::Point2f get_r_center(std::vector<FanBlade> & fanblades, cv::Mat & bgr_img);

  // 丢失计数 + 状态机迁移。⚠️ 这里有一个逻辑错误，见 .cpp。
  void handle_lose();

  // 打符专用的检测器（YOLO11，INT8 量化，6 关键点输出）
  YOLO11_BUFF MODE_;
  Track_status status_;
  int lose_;  // 丢失的次数
  // lastlen_ 声明了但**从未被赋值或使用**，是遗留字段。
  double lastlen_;
  // 上一帧组装好的圆盘。用于「判断哪个扇叶是 target」——见 buff_type.cpp。
  std::optional<PowerRune> last_powerrune_ = std::nullopt;
};
}  // namespace auto_buff
#endif  // DETECTOR_HPP
