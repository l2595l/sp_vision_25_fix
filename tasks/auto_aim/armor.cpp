// =============================================================================
// armor.cpp —— 两种来源的装甲板构造：传统灯条法 / 神经网络关键点法
// =============================================================================
// 【文件里的 6 个构造函数，按用途分三组】
//   ① Lightbar(RotatedRect)          传统法的一根灯条
//   ② Armor(Lightbar, Lightbar)      传统法：两根灯条配对成一块装甲板
//   ③ Armor(class_id, ...)           NN 单头：一个 class_id 查 38 类表
//      Armor(class_id, ..., offset)  NN 单头 + ROI 偏移
//   ④ Armor(color_id, num_id, ...)   NN 双头：颜色和编号分别输出（yolov5）
//      Armor(color_id, num_id, ..., offset)  同上 + ROI 偏移
//
// 【共同契约】（读这个文件前必须先接受这一条）
//   Armor::points[0..3] 永远是：左上、右上、右下、左下。
//   下游的 solvePnP 依赖这个顺序，顺序错了解出来的姿态就是镜像的。
//   NN 路径靠 yoloXX.cpp 里的 sort_keypoints() 保证；传统路径靠这里
//   "left.top → right.top → right.bottom → left.bottom" 的取点顺序保证。
//
// 【重复代码提醒】
//   ③④ 两种构造里那段"算 center / max_width / max_length / ratio /
//   rectangular_error"的几何代码，一字不差地出现了 4 遍（带 offset 的版本还多一遍
//   坐标平移）。这是可以抽成一个私有辅助函数的——想重构的话从这里下手。
// =============================================================================

#include "armor.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/opencv.hpp>

namespace auto_aim
{
// ---- ① 由最小外接旋转矩形构造一根灯条 ----------------------------------------
// 输入：cv::RotatedRect（传统视觉用 minAreaRect 得到的旋转矩形）+ 编号
// 输出：填充 center / top / bottom / length / width / angle 等几何量
Lightbar::Lightbar(const cv::RotatedRect & rotated_rect, std::size_t id)
: id(id), rotated_rect(rotated_rect)
{
  // RotatedRect::points() 给出 4 个顶点，顺序不保证；先按 y 从小到大排序，
  // 这样前两个是"上面那条边"的两个点，后两个是"下面那条边"的两个点
  std::vector<cv::Point2f> corners(4);
  rotated_rect.points(&corners[0]);
  std::sort(corners.begin(), corners.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });

  // top / bottom 取上下两条边的中点，center 直接用矩形中心（两者很接近但不完全相等）
  center = rotated_rect.center;
  top = (corners[0] + corners[1]) / 2;
  bottom = (corners[2] + corners[3]) / 2;
  top2bottom = bottom - top;  // 上→下的方向向量，长度就是灯条长度

  points.emplace_back(top);
  points.emplace_back(bottom);

  // width 用"上边两个点的距离"近似灯条宽度（短边）
  width = cv::norm(corners[0] - corners[1]);
  // angle 是灯条的方向角：理想竖直的灯条，top2bottom 指向正下方，atan2 得到 π/2
  angle = std::atan2(top2bottom.y, top2bottom.x);
  // angle_error 衡量"歪了多少"：与竖直方向（π/2）的偏差
  angle_error = std::abs(angle - CV_PI / 2);
  length = cv::norm(top2bottom);
  ratio = length / width;  // 长宽比，用于过滤太胖/太细的候选
}

// ---- ② 传统法：两根灯条配对成一块装甲板 --------------------------------------
// 前提：调用方已经确认这两根灯条属于同一块装甲板（几何校验在 detector.cpp 里做）
// 注意 points 的取点顺序，正好凑成 左上→右上→右下→左下
//传统构造函数
Armor::Armor(const Lightbar & left, const Lightbar & right)
: left(left), right(right), duplicated(false)
{
  color = left.color;                              // 同一块装甲板两根灯条同色
  center = (left.center + right.center) / 2;       // 【注意】这里是两灯条中点平均，不是对角线交点
  points.emplace_back(left.top);
  points.emplace_back(right.top);
  points.emplace_back(right.bottom);
  points.emplace_back(left.bottom);

  // ratio：两灯条间距 / 较长的那根灯条长度
  // 【重要】这个含义和 NN 路径的 ratio（长边/短边）完全不同，别混用
  auto left2right = right.center - left.center;
  auto width = cv::norm(left2right);
  auto max_lightbar_length = std::max(left.length, right.length);
  auto min_lightbar_length = std::min(left.length, right.length);
  ratio = width / max_lightbar_length;
  side_ratio = max_lightbar_length / min_lightbar_length;  // 左右灯条长度比，判断透视变形程度

  // rectangular_error：两根灯条是否"垂直于"它们的连线
  // roll 是左右中点连线的方向角，理想情况下每根灯条的方向应与 roll 相差 90°
  auto roll = std::atan2(left2right.y, left2right.x);
  auto left_rectangular_error = std::abs(left.angle - roll - CV_PI / 2);
  auto right_rectangular_error = std::abs(right.angle - roll - CV_PI / 2);
  rectangular_error = std::max(left_rectangular_error, right_rectangular_error);
}

// ---- ③ 神经网络（单头）：一个 class_id 直接查 38 类表 -----------------------
// 输入：class_id（0~37）、置信度、检测框、4 个关键点（已排序为左上/右上/右下/左下）
// 说明：这条路径不需要灯条，几何量全部由 4 个角点反算
//神经网络构造函数
Armor::Armor(
  int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints)
: class_id(class_id), confidence(confidence), box(box), points(armor_keypoints)
{
  center = (armor_keypoints[0] + armor_keypoints[1] + armor_keypoints[2] + armor_keypoints[3]) / 4;
  // 左右两条竖边的长度，取较长者作为"装甲板高度"的度量
  auto left_width = cv::norm(armor_keypoints[0] - armor_keypoints[3]);
  auto right_width = cv::norm(armor_keypoints[1] - armor_keypoints[2]);
  auto max_width = std::max(left_width, right_width);
  // 上下两条横边的长度，取较长者作为"装甲板宽度"的度量
  auto top_length = cv::norm(armor_keypoints[0] - armor_keypoints[1]);
  auto bottom_length = cv::norm(armor_keypoints[3] - armor_keypoints[2]);
  auto max_length = std::max(top_length, bottom_length);
  // 左右两条边的中点，用来算"装甲板的 roll 角"
  auto left_center = (armor_keypoints[0] + armor_keypoints[3]) / 2;
  auto right_center = (armor_keypoints[1] + armor_keypoints[2]) / 2;
  auto left2right = right_center - left_center;
  auto roll = std::atan2(left2right.y, left2right.x);
  // 与上面传统路径同样的判断：竖边是否垂直于左右中点连线
  auto left_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[3] - armor_keypoints[0]).y, (armor_keypoints[3] - armor_keypoints[0]).x) -
    roll - CV_PI / 2);
  auto right_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[2] - armor_keypoints[1]).y, (armor_keypoints[2] - armor_keypoints[1]).x) -
    roll - CV_PI / 2);
  rectangular_error = std::max(left_rectangular_error, right_rectangular_error);

  ratio = max_length / max_width;  // 【注意】这里是 长边/短边，与传统路径含义不同
  // color = class_id == 0 ? Color::blue : Color::red;   // 旧方案：只有红蓝两类，已废弃

  // 查 38 类表：把网络输出的类别号翻译成 (颜色, 兵种, 大小)
  // 越界保护是必要的——模型换了但 class_num_ 没跟着改时会发生
  if (class_id >= 0 && class_id < armor_properties.size()) {
    auto [color, name, type] = armor_properties[class_id];
    this->color = color;
    this->name = name;
    this->type = type;
  } else {
    this->color = blue;      // Default
    this->name = not_armor;  // Default
    this->type = small;      // Default
  }
}

// ---- ③' 同上，但把角点从 ROI 坐标系平移回整图坐标系 -------------------------
// 开了 use_roi 时，网络看到的是裁剪后的子图，输出的坐标都在子图里；
// offset 就是 ROI 左上角在整图中的位置，加上它才能得到正确的整图坐标。
//神经网络ROI构造函数
Armor::Armor(
  int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints,
  cv::Point2f offset)
: class_id(class_id), confidence(confidence), box(box), points(armor_keypoints)
{
  // 注意这里对 armor_keypoints 和 points 各做了一次平移。
  // points 在初始化列表里已经是 armor_keypoints 的拷贝，所以是两份独立数据各加一次，
  // 结果一致；但写法上其实是重复的（改一份就行）。
  std::transform(
    armor_keypoints.begin(), armor_keypoints.end(), armor_keypoints.begin(),
    [&offset](const cv::Point2f & point) { return point + offset; });
  std::transform(
    points.begin(), points.end(), points.begin(),
    [&offset](const cv::Point2f & point) { return point + offset; });
  center = (armor_keypoints[0] + armor_keypoints[1] + armor_keypoints[2] + armor_keypoints[3]) / 4;
  auto left_width = cv::norm(armor_keypoints[0] - armor_keypoints[3]);
  auto right_width = cv::norm(armor_keypoints[1] - armor_keypoints[2]);
  auto max_width = std::max(left_width, right_width);
  auto top_length = cv::norm(armor_keypoints[0] - armor_keypoints[1]);
  auto bottom_length = cv::norm(armor_keypoints[3] - armor_keypoints[2]);
  auto max_length = std::max(top_length, bottom_length);
  auto left_center = (armor_keypoints[0] + armor_keypoints[3]) / 2;
  auto right_center = (armor_keypoints[1] + armor_keypoints[2]) / 2;
  auto left2right = right_center - left_center;
  auto roll = std::atan2(left2right.y, left2right.x);
  auto left_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[3] - armor_keypoints[0]).y, (armor_keypoints[3] - armor_keypoints[0]).x) -
    roll - CV_PI / 2);
  auto right_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[2] - armor_keypoints[1]).y, (armor_keypoints[2] - armor_keypoints[1]).x) -
    roll - CV_PI / 2);
  rectangular_error = std::max(left_rectangular_error, right_rectangular_error);

  ratio = max_length / max_width;
  // color = class_id == 0 ? Color::blue : Color::red;

  if (class_id >= 0 && class_id < armor_properties.size()) {
    auto [color, name, type] = armor_properties[class_id];
    this->color = color;
    this->name = name;
    this->type = type;
  } else {
    this->color = blue;      // Default
    this->name = not_armor;  // Default
    this->type = small;      // Default
  }
}

// ---- ④ 神经网络（双头）：颜色和编号分开输出（yolov5 的老方案）-----------------
// 与 ③ 的区别：没有 38 类表，而是网络直接给 color_id 和 num_id 两个整数，
// 这里用一套硬编码的映射规则翻译。现在被 38 类方案取代，但 yolov5 分支还在用。
// YOLOV5构造函数
Armor::Armor(
  int color_id, int num_id, float confidence, const cv::Rect & box,
  std::vector<cv::Point2f> armor_keypoints)
: confidence(confidence), box(box), points(armor_keypoints)
{
  center = (armor_keypoints[0] + armor_keypoints[1] + armor_keypoints[2] + armor_keypoints[3]) / 4;
  auto left_width = cv::norm(armor_keypoints[0] - armor_keypoints[3]);
  auto right_width = cv::norm(armor_keypoints[1] - armor_keypoints[2]);
  auto max_width = std::max(left_width, right_width);
  auto top_length = cv::norm(armor_keypoints[0] - armor_keypoints[1]);
  auto bottom_length = cv::norm(armor_keypoints[3] - armor_keypoints[2]);
  auto max_length = std::max(top_length, bottom_length);
  auto left_center = (armor_keypoints[0] + armor_keypoints[3]) / 2;
  auto right_center = (armor_keypoints[1] + armor_keypoints[2]) / 2;
  auto left2right = right_center - left_center;
  auto roll = std::atan2(left2right.y, left2right.x);
  auto left_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[3] - armor_keypoints[0]).y, (armor_keypoints[3] - armor_keypoints[0]).x) -
    roll - CV_PI / 2);
  auto right_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[2] - armor_keypoints[1]).y, (armor_keypoints[2] - armor_keypoints[1]).x) -
    roll - CV_PI / 2);
  rectangular_error = std::max(left_rectangular_error, right_rectangular_error);

  ratio = max_length / max_width;
  // 颜色：0=蓝，1=红，其它=熄灭
  color = color_id == 0 ? Color::blue : color_id == 1 ? Color::red : Color::extinguish;
  // 编号映射（注意这里 num_id 和 ArmorName 枚举的顺序是错开的）：
  //   num_id = 0        → sentry
  //   num_id = 1..5     → one..five   （枚举从 0 开始，所以减 1）
  //   num_id > 5        → outpost(6) / base(7)，两边恰好对齐，不用减
  // TODO: 考虑 Bb（平衡兵种的大装甲板编号）
  name = num_id == 0  ? ArmorName::sentry
         : num_id > 5 ? ArmorName(num_id)
                      : ArmorName(num_id - 1);  //TODO 考虑Bb
  // 大小：num_id=1（1 号，英雄）用大装甲板，其余小装甲板
  type = num_id == 1 ? ArmorType::big : ArmorType::small;
}

// ---- ④' 同上 + ROI 偏移（平移两遍，逻辑与 ③' 一致）-------------------------
// YOLOV5+ROI构造函数
Armor::Armor(
  int color_id, int num_id, float confidence, const cv::Rect & box,
  std::vector<cv::Point2f> armor_keypoints, cv::Point2f offset)
: confidence(confidence), box(box), points(armor_keypoints)
{
  std::transform(
    armor_keypoints.begin(), armor_keypoints.end(), armor_keypoints.begin(),
    [&offset](const cv::Point2f & point) { return point + offset; });
  std::transform(
    points.begin(), points.end(), points.begin(),
    [&offset](const cv::Point2f & point) { return point + offset; });
  center = (armor_keypoints[0] + armor_keypoints[1] + armor_keypoints[2] + armor_keypoints[3]) / 4;
  auto left_width = cv::norm(armor_keypoints[0] - armor_keypoints[3]);
  auto right_width = cv::norm(armor_keypoints[1] - armor_keypoints[2]);
  auto max_width = std::max(left_width, right_width);
  auto top_length = cv::norm(armor_keypoints[0] - armor_keypoints[1]);
  auto bottom_length = cv::norm(armor_keypoints[3] - armor_keypoints[2]);
  auto max_length = std::max(top_length, bottom_length);
  auto left_center = (armor_keypoints[0] + armor_keypoints[3]) / 2;
  auto right_center = (armor_keypoints[1] + armor_keypoints[2]) / 2;
  auto left2right = right_center - left_center;
  auto roll = std::atan2(left2right.y, left2right.x);
  auto left_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[3] - armor_keypoints[0]).y, (armor_keypoints[3] - armor_keypoints[0]).x) -
    roll - CV_PI / 2);
  auto right_rectangular_error = std::abs(
    std::atan2(
      (armor_keypoints[2] - armor_keypoints[1]).y, (armor_keypoints[2] - armor_keypoints[1]).x) -
    roll - CV_PI / 2);
  rectangular_error = std::max(left_rectangular_error, right_rectangular_error);

  ratio = max_length / max_width;
  color = color_id == 0 ? Color::blue : color_id == 1 ? Color::red : Color::extinguish;
  name = num_id == 0 ? ArmorName::sentry : num_id > 5 ? ArmorName(num_id) : ArmorName(num_id - 1);
  type = num_id == 1 ? ArmorType::big : ArmorType::small;
}

}  // namespace auto_aim
