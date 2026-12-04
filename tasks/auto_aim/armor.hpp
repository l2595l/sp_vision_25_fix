// =============================================================================
// armor.hpp —— 数据结构层：全项目通用的「灯条」和「装甲板」
// =============================================================================
// 【为什么先读这个文件】
//   Armor 是所有模块之间传递的唯一货币。检测器产出它，Solver 补上世界坐标，
//   Tracker 拿它喂 EKF，Aimer 用它的四角点算姿态。看懂这几个字段的来历，
//   后面每个模块的输入输出就没有歧义了。
//
// 【两条不同的产生路径】
//   传统法  ：RotatedRect（旋转矩形）→ Lightbar → 两灯条配对 → Armor
//   神经网络：4 个关键点 + 类别 id → 直接构造 Armor（不需要灯条）
//   两条路径产生的 Armor 字段含义有一处不同（ratio），见下方注释。
//
// 【全局契约：points 的顺序】
//   points[0..3] 必须依次是：左上、右上、右下、左下。
//   这个顺序是 solvePnP 的前提——顺序错了，解出来的姿态是镜像的，
//   表现为 yaw 突然翻 180° 或者距离翻倍。检测阶段的 sort_keypoints() 就是为这个存在的。
// =============================================================================

#ifndef AUTO_AIM__ARMOR_HPP
#define AUTO_AIM__ARMOR_HPP

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace auto_aim
{
// 敌方装甲板的颜色。
//   red / blue ：红蓝方，用 enemy_color 配置来筛敌方
//   extinguish ：灯条熄灭状态（被打掉或未上电），仍然是一个可识别的类别
//   purple     ：基地/前哨站上那种偏紫的灯条
enum Color
{
  red,
  blue,
  extinguish,
  purple
};
const std::vector<std::string> COLORS = {"red", "blue", "extinguish", "purple"};

// 装甲板的物理尺寸，直接决定 PnP 解出来的距离。
//   big   ：大装甲板，宽 230mm
//   small ：小装甲板，宽 135mm
// 两者在 solver.cpp 里对应两套不同的模型点，选错会导致距离系统性偏差。
enum ArmorType
{
  big,
  small
};
const std::vector<std::string> ARMOR_TYPES = {"big", "small"};

// 兵种编号。前哨站和基地单独列出来，因为它们的尺寸/转速特性和普通车不同。
enum ArmorName
{
  one,    // 1 号，英雄
  two,    // 2 号，工程
  three,  // 3 号，步兵
  four,   // 4 号，步兵
  five,   // 5 号，哨兵（旧编号习惯）
  sentry, // 哨兵
  outpost,// 前哨站
  base,   // 基地
  not_armor // 不是装甲板（用于过滤误检）
};
const std::vector<std::string> ARMOR_NAMES = {"one",    "two",     "three", "four",     "five",
                                              "sentry", "outpost", "base",  "not_armor"};

// 目标优先级，数字越小越优先（first = 1 最高）。
// 由检测到的装甲板编号决定，Tracker 里用它排序决定先打谁。
enum ArmorPriority
{
  first = 1,
  second,
  third,
  forth,
  fifth
};

// -----------------------------------------------------------------------------
// 38 类的类别表：class_id → (颜色, 编号, 尺寸)
// -----------------------------------------------------------------------------
// 【这张表就是训练时的类别定义，顺序绝对不能改】
//   class_id 是数组下标。一旦顺序变动，已经训练好的模型输出就会全部错位——
//   没有编译错误、没有运行时报错，只是所有目标都被识别成别的兵种。
//
// 排布规律（数一遍就能看出它是分组写的，每组内部颜色顺序固定为
//   blue → red → extinguish，注意蓝在前、红在后）：
//
//   索引  0 ~ 20 （21 类）：sentry, one, two, three, four, five, outpost
//                            每个兵种 3 类小装甲板（蓝/红/熄灭）= 7 × 3
//   索引 21 ~ 24 （ 4 类）：base 的大装甲板（蓝/红/熄灭/紫）
//   索引 25 ~ 28 （ 4 类）：base 的小装甲板（蓝/红/熄灭/紫）
//   索引 29 ~ 37 （ 9 类）：three / four / five 的大装甲板（蓝/红/熄灭）= 3 × 3
//                          ─────────────────────────────────────
//                          合计 21 + 4 + 4 + 9 = 38
//
// 注意大装甲板只覆盖了 3/4/5 号，one/two 没有大装甲板条目——这是数据本身如此，
// 不是漏写。表里没有的类别，模型就不可能输出。
//
// 与 yolo11.hpp 里的 class_num_ = 38 必须严格一致。
// clang-format off
const std::vector<std::tuple<Color, ArmorName, ArmorType>> armor_properties = {
  {blue, sentry, small},     {red, sentry, small},     {extinguish, sentry, small},
  {blue, one, small},        {red, one, small},        {extinguish, one, small},
  {blue, two, small},        {red, two, small},        {extinguish, two, small},
  {blue, three, small},      {red, three, small},      {extinguish, three, small},
  {blue, four, small},       {red, four, small},       {extinguish, four, small},
  {blue, five, small},       {red, five, small},       {extinguish, five, small},
  {blue, outpost, small},    {red, outpost, small},    {extinguish, outpost, small},
  {blue, base, big},         {red, base, big},         {extinguish, base, big},      {purple, base, big},
  {blue, base, small},       {red, base, small},       {extinguish, base, small},    {purple, base, small},
  {blue, three, big},        {red, three, big},        {extinguish, three, big},
  {blue, four, big},         {red, four, big},         {extinguish, four, big},
  {blue, five, big},         {red, five, big},         {extinguish, five, big}};
// clang-format on

// -----------------------------------------------------------------------------
// Lightbar：传统法里的一根灯条（神经网络路径不产生这个结构）
// -----------------------------------------------------------------------------
struct Lightbar
{
  std::size_t id;          // 在本帧所有灯条里的编号，调试用
  Color color;             // 红色 / 蓝色（由像素颜色统计得出）
  cv::Point2f center, top, bottom, top2bottom;  // 中心、上端点、下端点、上→下的向量
  std::vector<cv::Point2f> points;  // {top, bottom} 两个点
  double angle, angle_error, length, width, ratio;
  // angle   ：灯条方向角（atan2(top2bottom)），理想竖直时约为 π/2
  // angle_error：与竖直方向的偏差，用于过滤歪得太厉害的灯条
  // length  ：灯条长度；width：灯条宽度；ratio = length / width
  cv::RotatedRect rotated_rect;  // 原始的最小外接旋转矩形，保留备查

  Lightbar(const cv::RotatedRect & rotated_rect, std::size_t id);
  Lightbar() {};
};

// -----------------------------------------------------------------------------
// Armor：一块装甲板
// -----------------------------------------------------------------------------
struct Armor
{
  Color color;
  Lightbar left, right;     //used to be const
  // 【坑】传统路径下 center 是"两根灯条中点的平均"，不是四角点的对角线交点；
  //      神经网络路径下才是四角点平均。两者有细微差别，不要当成同一个几何量来用。
  cv::Point2f center;       // 不是对角线交点，不能作为实际中心！
  cv::Point2f center_norm;  // 归一化坐标（除以图像宽高），用于打分/优先级
  std::vector<cv::Point2f> points;  // 四个角点，顺序见文件头（左上/右上/右下/左下）

  // 下面三个量只在传统法或几何校验里用，神经网络路径也会算但一般不参与判断
  double ratio;              // 传统法：两灯条间距 / 灯条长度；NN 路径：长边 / 短边（含义不同！）
  double side_ratio;         // 长灯条与短灯条的长度之比
  double rectangular_error;  // 灯条和中点连线所成夹角与π/2的差值

  ArmorType type;
  ArmorName name;
  ArmorPriority priority;
  int class_id;      // 神经网络输出原始类别号（传统法路径下无意义）
  cv::Rect box;      // 检测框，画图和 NMS 用
  cv::Mat pattern;   // 装甲板图案的小图，传统法里给分类器用
  double confidence; // 置信度
  bool duplicated;   // 是否被判为重复检测

  // 【重要】下面这五个量在**构造时不会被初始化**，是未定义的垃圾值。
  //   它们由 Solver::solve() 填充。所以 detector.detect() 返回的 Armor
  //   只有像素坐标，没有世界坐标——这是有意的性能取舍（见代码导读）。
  Eigen::Vector3d xyz_in_gimbal;  // 单位：m，云台系
  Eigen::Vector3d xyz_in_world;   // 单位：m，世界系
  Eigen::Vector3d ypr_in_gimbal;  // 单位：rad，云台系下的 yaw/pitch/roll
  Eigen::Vector3d ypr_in_world;   // 单位：rad，世界系
  Eigen::Vector3d ypd_in_world;   // 球坐标系 (yaw, pitch, distance)，EKF 的观测量

  double yaw_raw;  // rad，optimize_yaw() 之前 PnP 给出的原始 yaw，用于对比

  // 传统法：两根灯条配对
  Armor(const Lightbar & left, const Lightbar & right);
  // 神经网络：单 class_id 查表（38 类），yolo11/yolov8 用
  Armor(
    int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints);
  Armor(
    int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints,
    cv::Point2f offset);
  // 神经网络：颜色 id + 编号 id 双头输出，yolov5 用
  Armor(
    int color_id, int num_id, float confidence, const cv::Rect & box,
    std::vector<cv::Point2f> armor_keypoints);
  Armor(
    int color_id, int num_id, float confidence, const cv::Rect & box,
    std::vector<cv::Point2f> armor_keypoints, cv::Point2f offset);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__ARMOR_HPP
