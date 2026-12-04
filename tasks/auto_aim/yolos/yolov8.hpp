// ============================================================================
// yolov8.hpp —— YOLOv8 装甲板检测器声明
//
// ★ 这是三个检测器里**最"混搭"**的一个，也是唯一一个还在用独立数字分类器的。
//
// 它只做两件事：找框、判颜色（class_num_ = 2）。
// 编号（1~5 号/哨兵/基地）靠 Classifier 那个 32×32 的小 CNN 认，
// 尺寸（大/小装甲板）靠 get_type() 按名字猜。
//
// 对比一下三代方案的演进，能看出为什么它会变成"遗留"：
//   YOLOv8：YOLO 判颜色 + CNN 认数字 + 名字猜尺寸   ← 三段拼起来
//   YOLOv5：YOLO 双头（颜色 4 类 + 编号 9 类）       ← 两段，颜色和编号都在网络里
//   YOLO11：YOLO 单头 38 类                          ← 一段，全在网络里
//
// 输入尺寸也不同：YOLOv8 是 416×416，另外两个都是 640×640。
// ============================================================================

#ifndef AUTO_AIM__YOLOV8_HPP
#define AUTO_AIM__YOLOV8_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/classifier.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

class YOLOV8 : public YOLOBase
{
public:
  YOLOV8(const std::string & config_path, bool debug);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  // ---- 两个"外挂"对象，是启动慢的主要原因 ----
  //
  // Classifier：32×32 灰度输入的小 CNN，认 1~5 号/哨兵/基地。
  //   注意它的构造函数里**同时**用 cv::dnn 和 OpenVINO 各加载一次模型
  //   （tiny_resnet.onnx + IR 版本），所以一个 Classifier 就占两份。
  Classifier classifier_;
  //
  // Detector：传统灯条法检测器。**在本类里从未被使用**（只有 YOLOV5 的
  //   use_traditional 分支会用到它），但这里照样构造了 —— 而 Detector 内部
  //   又持有一个 Classifier！于是又多了两份模型。
  //
  //   更要紧的是：detector_(config_path) 没有传第二个参数，
  //   而 Detector 的默认 debug = **true**。所以构造这个死成员会顺带打开调试模式。
  //
  //   结论：YOLOV8 构造时会加载 4 份模型文件（classifier_ 两份 + detector_ 里的两份），
  //   而其中一半完全用不上。这就是为什么 yolo11 那边把同样的成员删掉了。
  Detector detector_;

  std::string device_, model_path_;
  std::string save_path_, debug_path_;
  bool debug_, use_roi_;

  // ★ class_num_ = 2：只有两种类别。
  //   从 parse 里 colRange(4 + class_num_, 14) 可以反推列布局：
  //     [0..3] xywh  + [4..5] 2 类分数 + [6..13] 4 个关键点 × 2 = 14 列
  //   这两类几乎肯定是「红 / 蓝」，编号交给 Classifier。
  const int class_num_ = 2;
  const float nms_threshold_ = 0.3;
  // 同样是硬编码的粗筛阈值；真正生效的是 yaml 里的 min_confidence_（在 check_name 里）
  const float score_threshold_ = 0.7;
  double min_confidence_, binary_threshold_;

  ov::Core core_;
  ov::CompiledModel compiled_model_;

  cv::Rect roi_;
  cv::Point2f offset_;

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  // 注意这三个函数是本类**自己实现**的，不是复用 Detector 的：
  //   get_pattern —— 换成「用 4 个角点推算」，而不是 Detector 那个「用灯条 center+top2bottom」
  //   get_type    —— 纯按名字猜，没有 ratio 判断（因为不知道尺寸比例阈值）
  //   get_center_norm —— 和别的类一样
  cv::Mat get_pattern(const cv::Mat & bgr_img, const Armor & armor) const;
  ArmorType get_type(const Armor & armor);
  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);

  void save(const Armor & armor) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
  // 和 yolo11 里那份逐字相同，连缺陷都一样（倾斜 >45° 会排错）
  void sort_keypoints(std::vector<cv::Point2f> & keypoints);
};

}  // namespace auto_aim

#endif  // TOOLS__YOLOV8_HPP
