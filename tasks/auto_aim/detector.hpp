// ============================================================================
// detector.hpp —— 传统灯条法检测器声明
//
// 这个类有两个入口，用途完全不同（详见 detector.cpp 的注释）：
//   detect(img, frame_count)  → 全图检测，纯传统方法
//   detect(armor, img)        → 局部精修，YOLO 路径调用
//
// 注意构造函数默认 debug = true！这是本项目里唯一默认开调试的类。
// YOLOV5 内部构造它时显式传了 false（detector_(config_path, false)），
// 但如果有人自己写 Detector d(config) 就会默认弹窗。
// ============================================================================

#ifndef AUTO_AIM__DETECTOR_HPP
#define AUTO_AIM__DETECTOR_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "armor.hpp"
#include "classifier.hpp"

namespace auto_aim
{

class Detector
{
public:
  Detector(const std::string & config_path, bool debug = true);

  // 全图检测。frame_count 只用于调试窗口左上角的帧号显示。
  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count = -1);

  // 局部精修：在 armor 已有角点附近重新找灯条，原地修改 armor.points。
  // 返回值表示「是否成功修正」——false 时 armor 保持不变（保留网络原值）。
  bool detect(Armor & armor, const cv::Mat & bgr_img);

  // 只给 YOLOV8 开了友元，说明 YOLOV8 的实现里直接访问了 Detector 的私有成员。
  // YOLOV5 / YOLO11 没有这个待遇，它们只调 public 的 detect(armor, img)。
  friend class YOLOV8;

private:
  // 传统法认数字用的是独立的 CNN 分类器（tiny_resnet，32×32 灰度输入），
  // 而不是 YOLO 的 38 类头。这是历史遗留：YOLO 出现之前，传统法负责找板，
  // 分类器负责认数字。现在 YOLO 直接从 38 类里给答案，这个分类器只在
  // 传统路径上还有用。
  Classifier classifier_;

  // ---- 九个阈值，全部来自 yaml ----
  // 注意单位：max_angle_error_ 和 max_rectangular_error_ 在构造时从度转成了弧度，
  // 其余都是比值或像素。改配置时不要给这两个传弧度。
  double threshold_;              // 二值化阈值 0~255
  double max_angle_error_;        // 灯条倾角容差（内部是弧度）
  double min_lightbar_ratio_, max_lightbar_ratio_;  // 灯条长宽比范围
  double min_lightbar_length_;    // 灯条最短长度（像素）
  double min_armor_ratio_, max_armor_ratio_;        // 装甲板长宽比范围
  double max_side_ratio_;         // 左右灯条长度差比例上限
  double min_confidence_;         // 分类器置信度下限
  double max_rectangular_error_;  // 四边形直角偏差容差（内部是弧度）

  bool debug_;
  // 难例落盘目录（"patterns"）。注意本类的 save() 是启用的，
  // 不像 YOLOV5 那边被注释掉——跑起来会持续写图片。
  std::string save_path_;

  // 利用PCA回归角点，参考自https://github.com/CSU-FYT-Vision/FYT2024_vision
  // ↑ 这是个很好的习惯：注明算法来源（中南大学 FYT 战队 2024 赛季）。
  // 当前调用点被注释，属于「留着的实验代码」。
  void lightbar_points_corrector(Lightbar & lightbar, const cv::Mat & gray_img) const;

  // 重载的两个几何检查，一个管单根灯条，一个管配对后的装甲板
  bool check_geometry(const Lightbar & lightbar) const;
  bool check_geometry(const Armor & armor) const;
  // 名字/置信度过滤、尺寸与编号一致性过滤
  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  // 四个特征提取：颜色、图案 ROI、尺寸类型、归一化中心
  Color get_color(const cv::Mat & bgr_img, const std::vector<cv::Point> & contour) const;
  cv::Mat get_pattern(const cv::Mat & bgr_img, const Armor & armor) const;
  ArmorType get_type(const Armor & armor);
  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  // 难例保存与调试绘制
  void save(const Armor & armor) const;
  void show_result(
    const cv::Mat & binary_img, const cv::Mat & bgr_img, const std::list<Lightbar> & lightbars,
    const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__DETECTOR_HPP
