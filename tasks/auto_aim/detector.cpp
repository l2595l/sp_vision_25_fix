// ============================================================================
// detector.cpp —— 传统灯条法检测器
//
// 这个类有**两个完全不同的用途**，看函数重载就知道：
//
//   detect(img, frame_count)  —— 全图检测。灰度 → 二值化 → 找轮廓 → 配灯条 → 配装甲板。
//                                纯传统方法，不需要神经网络。
//                                用于：detector_test / 无人机 / 早期版本。
//
//   detect(armor, img)        —— 局部精修。**这是 YOLO 路径实际调用的那个**。
//                                输入是网络已经给出的 4 个角点，在角点附近
//                                重新找灯条，把角点修正到亚像素精度。
//                                由 yolov5.cpp 里 use_traditional 分支调用。
//
// 读这份代码之前先明确：如果你关心的是比赛主链路（YOLO + 精修），
// 只需要看第二个 detect()。第一个是全图传统法，现在基本不用了。
// ============================================================================

#include "detector.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
// ---------------------------------------------------------------------------
// 构造：读一堆几何阈值
//
// 注意单位：只有两个参数需要从「度」转成「弧度」（除以 57.3），
// 其余都是比值或像素，不需要转。改配置时最容易错的就是这两个。
// ---------------------------------------------------------------------------
Detector::Detector(const std::string & config_path, bool debug)
: classifier_(config_path), debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  // 二值化阈值（灰度值 0~255）。太低会把背景当灯条，太高会把暗的灯条漏掉。
  threshold_ = yaml["threshold"].as<double>();
  // 灯条倾角容差，配置里是度，这里转弧度
  max_angle_error_ = yaml["max_angle_error"].as<double>() / 57.3;  // degree to rad
  // 灯条的长宽比范围（细长条，所以 ratio 应该比较大）
  min_lightbar_ratio_ = yaml["min_lightbar_ratio"].as<double>();
  max_lightbar_ratio_ = yaml["max_lightbar_ratio"].as<double>();
  // 灯条最短长度（像素）。用它排除远处的小噪点。
  min_lightbar_length_ = yaml["min_lightbar_length"].as<double>();
  // 装甲板的长宽比范围（两灯条间距 / 灯条长度）
  min_armor_ratio_ = yaml["min_armor_ratio"].as<double>();
  max_armor_ratio_ = yaml["max_armor_ratio"].as<double>();
  // 两侧长度差的比例，用来排除「透视畸变过大」的假装甲板
  max_side_ratio_ = yaml["max_side_ratio"].as<double>();
  min_confidence_ = yaml["min_confidence"].as<double>();
  // 矩形的直角偏差容差，配置里是度，这里转弧度
  max_rectangular_error_ = yaml["max_rectangular_error"].as<double>() / 57.3;  // degree to rad

  // 难例落盘目录。注意：本类的 save() 是**启用**的（不像 yolov5.cpp 里被注释掉），
  // 所以只要跑传统的全图检测，就会不断往 patterns/ 里写图片。
  // 长时间跑会占满硬盘，调试完记得清理。
  save_path_ = "patterns";
  std::filesystem::create_directory(save_path_);
}

// ---------------------------------------------------------------------------
// detect（全图版）：纯传统方法的完整流程
//
// ⚠️ 注意第 42 行有个**无条件的 cv::imshow**，见下面说明。
// ---------------------------------------------------------------------------
std::list<Armor> Detector::detect(const cv::Mat & bgr_img, int frame_count)
{
  // 彩色图转灰度图
  cv::Mat gray_img;
  cv::cvtColor(bgr_img, gray_img, cv::COLOR_BGR2GRAY);

  // 进行二值化
  // 只用固定阈值，没有自适应。这在光照稳定（比赛场地有统一补光）时可以，
  // 但场馆灯光一变就要重调——这也是后来全面转向神经网络的原因之一。
  cv::Mat binary_img;
  cv::threshold(gray_img, binary_img, threshold_, 255, cv::THRESH_BINARY);
  // ★ 这里没有 debug_ 判断，是**无条件**弹窗。
  // 后果：即使 debug_ = false，也会创建窗口并显示全分辨率二值图。
  // cv::imshow 本身不阻塞（要配合 waitKey 才阻塞），但每次调用的开销
  // （格式转换 + 跨进程拷贝到窗口系统）在 130fps 下非常可观，
  // 而且没有显示器（SSH / 无头服务器）时会直接抛异常。
  // 这个重载目前只在离线测试里用，所以还没暴雷；一旦有人把它接到主循环就会出事。
  cv::imshow("binary_img", binary_img);

  // 获取轮廓点
  // RETR_EXTERNAL：只取最外层轮廓。因为灯条是亮块，内部不会有空洞，
  // 所以不需要层级信息。
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

  // 获取灯条
  std::size_t lightbar_id = 0;
  std::list<Lightbar> lightbars;
  for (const auto & contour : contours) {
    // minAreaRect 给的是「最小外接旋转矩形」，比 boundingRect 更贴合倾斜的灯条
    auto rotated_rect = cv::minAreaRect(contour);
    auto lightbar = Lightbar(rotated_rect, lightbar_id);

    // 三道几何筛：倾角、长宽比、长度
    if (!check_geometry(lightbar)) continue;

    lightbar.color = get_color(bgr_img, contour);
    lightbars.emplace_back(lightbar);
    // 注意 id 只在「通过筛选」后才自增，所以 id 是连续编号，不是轮廓索引。
    // 后面判断「共用灯条」时靠这个 id 比较，所以必须唯一。
    lightbar_id += 1;
  }

  // 将灯条从左到右排序
  // 这是配对的前提：装甲板 = 左灯条 + 右灯条，排序后只需向右找。
  // 注意 std::list::sort 是**稳定排序**，相同 x 的相对顺序保持不变。
  lightbars.sort([](const Lightbar & a, const Lightbar & b) { return a.center.x < b.center.x; });

  // 获取装甲板
  // 双循环配对，O(n²)。n 是灯条数，通常 < 20，所以够用。
  std::list<Armor> armors;
  for (auto left = lightbars.begin(); left != lightbars.end(); left++) {
    for (auto right = std::next(left); right != lightbars.end(); right++) {
      // 颜色必须一致（红蓝不能配对）
      if (left->color != right->color) continue;

      // Armor 的「两灯条」构造函数：内部会算 center / ratio / side_ratio / rectangular_error
      auto armor = Armor(*left, *right);
      // 再做一遍几何检查，这次是装甲板级别的
      if (!check_geometry(armor)) continue;

      // 抠出装甲板中间的图案，交给分类器认数字
      armor.pattern = get_pattern(bgr_img, armor);
      // 注意 classifier_ 会**原地修改** armor 的 name / confidence
      classifier_.classify(armor);
      if (!check_name(armor)) continue;

      // 用长宽比（必要时用名字）判定大/小装甲板
      armor.type = get_type(armor);
      if (!check_type(armor)) continue;

      armor.center_norm = get_center_norm(bgr_img, armor.center);
      armors.emplace_back(armor);
    }
  }

  // 检查装甲板是否存在共用灯条的情况
  // 为什么要这一步：一块亮斑可能同时和左右两个邻居配成装甲板，
  // 产生「同一个灯条出现在两个装甲板里」的重复。
  for (auto armor1 = armors.begin(); armor1 != armors.end(); armor1++) {
    for (auto armor2 = std::next(armor1); armor2 != armors.end(); armor2++) {
      // 四对 id 全不相等 → 没有共用灯条，跳过
      if (
        armor1->left.id != armor2->left.id && armor1->left.id != armor2->right.id &&
        armor1->right.id != armor2->left.id && armor1->right.id != armor2->right.id) {
        continue;
      }

      // 装甲板重叠, 保留roi小的
      // 「同左」或「同右」= 两个装甲板共享一侧灯条，说明是同一块板被配了两次。
      // 保留图案区域更小的那个——直觉上是「更紧凑、更可能是真的」。
      // （但其实更合理的判据是比较置信度，见下一个分支）
      if (armor1->left.id == armor2->left.id || armor1->right.id == armor2->right.id) {
        auto area1 = armor1->pattern.cols * armor1->pattern.rows;
        auto area2 = armor2->pattern.cols * armor2->pattern.rows;
        if (area1 < area2)
          armor2->duplicated = true;
        else
          armor1->duplicated = true;
      }

      // 装甲板相连，保留置信度大的
      // 「1 的右灯条 == 2 的左灯条」= 三个连续亮斑被配成了两块板（中间的灯条被复用）。
      // 这种情况保留分类置信度高的。
      if (armor1->left.id == armor2->right.id || armor1->right.id == armor2->left.id) {
        if (armor1->confidence < armor2->confidence)
          armor1->duplicated = true;
        else
          armor2->duplicated = true;
      }
    }
  }

  armors.remove_if([&](const Armor & a) { return a.duplicated; });

  if (debug_) show_result(binary_img, bgr_img, lightbars, armors, frame_count);

  return armors;
}

// ---------------------------------------------------------------------------
// ★ detect（局部精修版）：YOLO 路径实际调用的那个
//
// 目标：网络回归的 4 个角点误差在 2~3 像素，传统法能到亚像素，
// 而 PnP 对 2~3 像素的角点误差很敏感（解出的 yaw 会抖）。
// 所以「网络出框 + 传统精修」是这两年的主流做法。
//
// 具体做法分三步：
//   1) 把网络给的矩形**向外扩张**（上下各扩一个灯条长，左右各扩 0.75 倍宽），
//      因为网络给的框往往略微偏小，灯条端点可能落在框外。
//   2) 在这个扩张后的 ROI 里重新二值化、找轮廓、筛灯条。
//   3) 找「离原 tl/bl 最近的灯条」作为左灯条，「离 tr/br 最近的」作为右灯条，
//      用它们的真实端点替换角点。
//
// 只有「两个灯条都找到」且「总距离 < 15 像素」时才接受修正，否则返回 false
// （调用方 yolov5.cpp 会保留网络的原角点）。
// ---------------------------------------------------------------------------
bool Detector::detect(Armor & armor, const cv::Mat & bgr_img)
{
  // 取得四个角点
  // 约定（和 armor.hpp 一致）：0=左上 1=右上 2=右下 3=左下，顺时针
  auto tl = armor.points[0];
  auto tr = armor.points[1];
  auto br = armor.points[2];
  auto bl = armor.points[3];

  // 计算向量和调整后的点
  // ---- 步骤 1：向外扩张矩形 ----
  //
  // lt2b = bl - tl          左灯条从顶到底的向量，长度 = 灯条长
  // tl1  = 左灯条中点 - lt2b   向上延长一个灯条长
  // bl1  = 左灯条中点 + lt2b   向下延长一个灯条长
  // → 左侧边从 [tl, bl] 变成 [tl1, bl1]，长度变成 3 倍
  auto lt2b = bl - tl;
  auto rt2b = br - tr;
  auto tl1 = (tl + bl) / 2 - lt2b;
  auto bl1 = (tl + bl) / 2 + lt2b;
  auto br1 = (tr + br) / 2 + rt2b;
  auto tr1 = (tr + br) / 2 - rt2b;
  // tl2tr 是扩张后的上边向量
  auto tl2tr = tr1 - tl1;
  auto bl2br = br1 - bl1;
  // 再横向扩张 0.75 倍：取「扩张后左上」和「原右上」的中点，
  // 再往左右各推 0.75 个宽度。合计宽度约 2.5 倍。
  auto tl2 = (tl1 + tr) / 2 - 0.75 * tl2tr;
  auto tr2 = (tl1 + tr) / 2 + 0.75 * tl2tr;
  auto bl2 = (bl1 + br) / 2 - 0.75 * bl2br;
  auto br2 = (bl1 + br) / 2 + 0.75 * bl2br;
  // 构造新的四个角点
  std::vector<cv::Point> points = {tl2, tr2, br2, bl2};
  // 用 minAreaRect 求这 4 点的最小外接矩形，再取轴对齐包围盒当 ROI。
  // 注意这一步会引入旋转矩形的外接盒，所以 ROI 比 4 点本身更大一些。
  auto armor_rotaterect = cv::minAreaRect(points);
  cv::Rect boundingBox = armor_rotaterect.boundingRect();
  // 检查boundingBox是否超出图像边界
  // 严格来说超界应该「裁剪到边界内」而不是直接放弃，
  // 但目标贴在画面边缘时本来也打不准，放弃更简单。
  if (
    boundingBox.x < 0 || boundingBox.y < 0 || boundingBox.x + boundingBox.width > bgr_img.cols ||
    boundingBox.y + boundingBox.height > bgr_img.rows) {
    return false;
  }

  // 在图像上裁剪出这个矩形区域（ROI）
  // 注意是浅拷贝，共享像素内存，零开销。
  cv::Mat armor_roi = bgr_img(boundingBox);
  if (armor_roi.empty()) {
    return false;
  }

  // 彩色图转灰度图
  cv::Mat gray_img;
  cv::cvtColor(armor_roi, gray_img, cv::COLOR_BGR2GRAY);
  // 进行二值化
  cv::Mat binary_img;
  cv::threshold(gray_img, binary_img, threshold_, 255, cv::THRESH_BINARY);
  // cv::imshow("binary_img", binary_img);
  // ↑ 这里被注释掉了（对比全图版本里是无条件调用的），因为这是每帧每块板都调的
  //   热路径，弹窗会直接拖垮帧率。
  // 获取轮廓点
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  // 获取灯条
  std::size_t lightbar_id = 0;
  std::list<Lightbar> lightbars;
  for (const auto & contour : contours) {
    auto rotated_rect = cv::minAreaRect(contour);
    auto lightbar = Lightbar(rotated_rect, lightbar_id);

    if (!check_geometry(lightbar)) continue;

    // ⚠️ 这里有个坐标错位：contour 的坐标是 **armor_roi 局部坐标**，
    // 但 get_color 传的是 bgr_img（整图）。在 ROI 里采样整图，采到的是
    // 画面左上角那一块的像素，跟这块灯条毫无关系。
    //
    // 之所以没出问题：下面根本没用 lightbar.color（配对时不需要颜色，
    // 因为 ROI 里只有同一块装甲板的灯条）。所以这是个「无害的 bug」，
    // 但如果哪天有人用这个 color 做判断，就会踩坑。
    lightbar.color = get_color(bgr_img, contour);
    // lightbar_points_corrector(lightbar, gray_img); //关闭PCA
    // ↑ PCA 精修灯条端点，目前是关闭状态。见文件末尾的实现说明。
    lightbars.emplace_back(lightbar);
    lightbar_id += 1;
  }

  // 至少要有两根灯条才能配对
  if (lightbars.size() < 2) return false;

  // 将灯条从左到右排序
  lightbars.sort([](const Lightbar & a, const Lightbar & b) { return a.center.x < b.center.x; });

  // 计算与 tl_roi, bl_roi 和 br_roi, tr_roi 距离最近的灯条
  //
  // 思路：网络给的 tl/bl 大致就是左灯条的上下端点，所以「离这两个点最近的那根灯条」
  // 就是左灯条。右边同理。这里用「到两个端点的距离之和」作为匹配度，
  // 比只用中心点更稳（能区分开左右两根灯条）。
  //
  // 注意所有 lightbar 的点是 ROI 局部坐标，而 tl/bl/tr/br 是整图坐标，
  // 所以比较时要给灯条点加上 boundingBox 的偏移。代码里写成了
  //   lightbar.top + cv::Point2f(boundingBox.x, boundingBox.y)
  // 每次循环都构造一次 Point2f，24 次/板，可以但没必要。
  Lightbar * closest_left_lightbar = nullptr;
  Lightbar * closest_right_lightbar = nullptr;
  float min_distance_tl_bl = std::numeric_limits<float>::max();
  float min_distance_br_tr = std::numeric_limits<float>::max();
  for (auto & lightbar : lightbars) {
    float distance_tl_bl =
      cv::norm(tl - (lightbar.top + cv::Point2f(boundingBox.x, boundingBox.y))) +
      cv::norm(bl - (lightbar.bottom + cv::Point2f(boundingBox.x, boundingBox.y)));
    if (distance_tl_bl < min_distance_tl_bl) {
      min_distance_tl_bl = distance_tl_bl;
      closest_left_lightbar = &lightbar;
    }
    // 注意右边是 br 对 bottom、tr 对 top，和左边正好相反。
    // 这不是笔误：因为角点顺序是 左上→右上→右下→左下，
    // 右灯条的 top 对应 tr，bottom 对应 br。
    float distance_br_tr =
      cv::norm(br - (lightbar.bottom + cv::Point2f(boundingBox.x, boundingBox.y))) +
      cv::norm(tr - (lightbar.top + cv::Point2f(boundingBox.x, boundingBox.y)));
    if (distance_br_tr < min_distance_br_tr) {
      min_distance_br_tr = distance_br_tr;
      closest_right_lightbar = &lightbar;
    }
  }

  // 下面这段是调试用的可视化代码，全被注释了。
  // 想看「匹配到的两根灯条对不对」，打开即可——这是排查精修精度问题时最有用的画面。
  // tools::logger()->debug(
  // "min_distance_br_tr + min_distance_tl_bl is {}", min_distance_br_tr + min_distance_tl_bl);
  // std::vector<cv::Point2f> points2f{
  //   closest_left_lightbar->top, closest_left_lightbar->bottom, closest_right_lightbar->bottom,
  //   closest_right_lightbar->top};
  // tools::draw_points(armor_roi, points2f, {0, 0, 255}, 2);
  // cv::imshow("armor_roi", armor_roi);

  // 接受条件：两个灯条都找到，且「总距离 < 15 像素」。
  //
  // 15 这个阈值是经验值：正常情况总距离应该是几个像素，
  // 超过 15 说明网络给的框和实际灯条位置差得太多，这时候「修正」反而会把
  // 角点拉到错误的灯条上（比如拉到隔壁装甲板的灯条），所以宁可不修。
  // 这个值是硬编码的，不同分辨率下应该不一样——1920×1080 下 15 像素
  // 和 640×480 下 15 像素不是一个概念。
  if (
    closest_left_lightbar && closest_right_lightbar &&
    min_distance_br_tr + min_distance_tl_bl < 15) {
    // 将四个点从armor_roi坐标系转换到原始图像坐标系
    // 注意顺序：0=左上（左灯条顶）、1=右上（右灯条顶）、
    //           2=右下（右灯条底）、3=左下（左灯条底）
    // 和 armor.points 的顺时针约定一致。
    armor.points[0] = closest_left_lightbar->top + cv::Point2f(boundingBox.x, boundingBox.y);
    armor.points[1] = closest_right_lightbar->top + cv::Point2f(boundingBox.x, boundingBox.y);
    armor.points[2] = closest_right_lightbar->bottom + cv::Point2f(boundingBox.x, boundingBox.y);
    armor.points[3] = closest_left_lightbar->bottom + cv::Point2f(boundingBox.x, boundingBox.y);
    return true;
  }

  // 没修成，调用方会保留网络的原角点（不做任何处理）
  return false;
}

// ---------------------------------------------------------------------------
// check_geometry(Lightbar)：单根灯条的三道几何筛
//
//   角度：灯条应该接近竖直（相对竖直方向偏差 < max_angle_error_）
//   长宽比：灯条是细长条
//   长度：排除远处的小噪点
//
// 注意这三个条件都是「必要条件」而非「充分条件」，后面还要靠配对和分类去筛。
// ---------------------------------------------------------------------------
bool Detector::check_geometry(const Lightbar & lightbar) const
{
  auto angle_ok = lightbar.angle_error < max_angle_error_;
  auto ratio_ok = lightbar.ratio > min_lightbar_ratio_ && lightbar.ratio < max_lightbar_ratio_;
  auto length_ok = lightbar.length > min_lightbar_length_;
  return angle_ok && ratio_ok && length_ok;
}

// ---------------------------------------------------------------------------
// check_geometry(Armor)：配对后的装甲板几何检查
//
//   ratio        = 两灯条间距 / 灯条长度。真实装甲板这个值在 2~4 左右
//   side_ratio   = 左右灯条长度差 / 较长者。太大说明透视畸变严重
//   rectangular_error = 四边形的直角偏差。太歪说明配错了（比如配到相邻两块板）
// ---------------------------------------------------------------------------
bool Detector::check_geometry(const Armor & armor) const
{
  auto ratio_ok = armor.ratio > min_armor_ratio_ && armor.ratio < max_armor_ratio_;
  auto side_ratio_ok = armor.side_ratio < max_side_ratio_;
  auto rectangular_error_ok = armor.rectangular_error < max_rectangular_error_;
  return ratio_ok && side_ratio_ok && rectangular_error_ok;
}

// ---------------------------------------------------------------------------
// check_name：名字有效 + 置信度达标
//
// 注意这里的 save() 是**启用**的（yolov5.cpp 里同名逻辑被注释了）。
// 所以跑传统全图检测时，每个「认出名字但置信度不够」的图案都会写进 patterns/，
// 正好可以用来扩充分类器的训练集。这是个有用的设计，但要注意磁盘。
// ---------------------------------------------------------------------------
bool Detector::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于分类器的迭代
  if (name_ok && !confidence_ok) save(armor);

  // 出现 5号 则显示 debug 信息。但不过滤。
  // 为什么单独提 5 号：5 号（工程机器人）的装甲板图案和其他编号比较像，
  // 容易认错，作者在这加了个观测点。
  if (armor.name == ArmorName::five) tools::logger()->debug("See pattern 5");

  return name_ok && confidence_ok;
}

// ---------------------------------------------------------------------------
// check_type：尺寸与编号的一致性检查
//
// ⚠️ 注意这里的逻辑和 yolov5.cpp 的 check_type **不一样**，两者不等价：
//
//   yolov5.cpp : small → 名字不能是 one/base
//                big   → 名字不能是 two/sentry/outpost
//   detector.cpp: small → 名字不能是 one/base
//                 big   → 名字**必须**是 one 或 base
//
// 也就是传统版要求「大装甲板必须是英雄或基地」（理由：3/4/5 号也有大装甲板，
// 但那属于特殊情况，传统方法不处理），比神经网络版严格得多。
// 两处逻辑不一致，调参时容易困惑——同一个目标在两条路径上可能一个通过一个被丢。
// ---------------------------------------------------------------------------
bool Detector::check_type(const Armor & armor) const
{
  auto name_ok = armor.type == ArmorType::small
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name == ArmorName::one || armor.name == ArmorName::base);

  // 保存异常的图案，用于分类器的迭代
  if (!name_ok) {
    tools::logger()->debug(
      "see strange armor: {} {}", ARMOR_TYPES[armor.type], ARMOR_NAMES[armor.name]);
    save(armor);
  }

  return name_ok;
}

// ---------------------------------------------------------------------------
// get_color：判断灯条是红还是蓝
//
// 做法：把这个轮廓上所有点的 B 和 R 通道分别累加，谁的和大就是谁。
//
// 为什么累加而不是取平均：两者比较的是同一个像素集合，除以相同的个数不改变大小关系，
// 所以累加等价且更快。但要注意它**忽略 G 通道**——如果灯条偏紫（红+蓝都高），
// 就会判成两者中稍高的那个，可能误判。
//
// 另一个隐患：累加用的是 int，一个轮廓可能有上万个点，每个点 B 值最大 255，
// 上万点就是 255 万，int 完全够（21 亿上限），不会溢出。
//
// 注意 bgr_img.at<cv::Vec3b>(point)[2] 是 R（OpenCV 是 BGR 顺序），[0] 是 B。
// 这个索引顺序是 OpenCV 的基础，但写反了也编译通过、只是红蓝互换。
// ---------------------------------------------------------------------------
Color Detector::get_color(const cv::Mat & bgr_img, const std::vector<cv::Point> & contour) const
{
  int red_sum = 0, blue_sum = 0;

  for (const auto & point : contour) {
    red_sum += bgr_img.at<cv::Vec3b>(point)[2];
    blue_sum += bgr_img.at<cv::Vec3b>(point)[0];
  }

  return blue_sum > red_sum ? Color::blue : Color::red;
}

// ---------------------------------------------------------------------------
// get_pattern：抠出装甲板中间的「图案区」，给分类器认数字
//
// 关键在那个 1.125 的系数：
//   装甲板整体高度 126mm，但灯条只覆盖中间 56mm。
//   所以要让 ROI 覆盖整个装甲板，得把灯条向上/下各延长 (126-56)/2 = 35mm，
//   也就是 35/56 ≈ 0.625 个灯条长度？——不，这里的算法是
//   「从中点沿灯条方向偏移 1.125 倍灯条长度」，即总高度 2.25 倍灯条长。
//   而 0.5 × 126/56 = 1.125，正好对应「半板高 / 灯条长」。
//
// 注意这个系数是按**标准装甲板尺寸**硬编码的。如果尺寸变了（比如小装甲板
// 比例不同），这里就要改，否则抠出来的图案会包含多余背景或裁掉数字边缘。
// ---------------------------------------------------------------------------
cv::Mat Detector::get_pattern(const cv::Mat & bgr_img, const Armor & armor) const
{
  // 延长灯条获得装甲板角点
  // 1.125 = 0.5 * armor_height / lightbar_length = 0.5 * 126mm / 56mm
  auto tl = armor.left.center - armor.left.top2bottom * 1.125;
  auto bl = armor.left.center + armor.left.top2bottom * 1.125;
  auto tr = armor.right.center - armor.right.top2bottom * 1.125;
  auto br = armor.right.center + armor.right.top2bottom * 1.125;

  // 四个点可能超出画面，所以每个坐标都要夹到 [0, 宽/高]。
  // 注意写法是 max(min(...), 0) 和 min(max(...), cols)——先夹下界再夹上界，
  // 如果先夹上界可能会被下界的 max 覆盖，顺序不能换。
  auto roi_left = std::max<int>(std::min(tl.x, bl.x), 0);
  auto roi_top = std::max<int>(std::min(tl.y, tr.y), 0);
  auto roi_right = std::min<int>(std::max(tr.x, br.x), bgr_img.cols);
  auto roi_bottom = std::min<int>(std::max(bl.y, br.y), bgr_img.rows);
  auto roi_tl = cv::Point(roi_left, roi_top);
  auto roi_br = cv::Point(roi_right, roi_bottom);
  auto roi = cv::Rect(roi_tl, roi_br);

  // 返回的是**浅拷贝**（ROI 视图），不是新图。
  // 调用方如果只读就没问题；一旦有人对它做原地修改，会改到原图上。
  return bgr_img(roi);
}

// ---------------------------------------------------------------------------
// get_type：判断大装甲板还是小装甲板
//
// 判据的优先级：
//   1) ratio > 3.0  → big     （长宽比大到一定程度，一定是大板）
//   2) ratio < 2.5  → small
//   3) 2.5 ~ 3.0 之间 → 用名字猜（英雄/基地必然是大板，其余是小板）
//
// 为什么中间要留一个「死区」：长宽比在这个区间时，投影误差可能让它跨过阈值，
// 直接判会抖动。所以退化成用名字判断，稳定得多。
//
// TODO 注释里作者自己提了两个问题：
//   - 25 赛季是否还需要按比例判断大小？—— 因为 YOLO 的 38 类已经直接给出尺寸了
//   - 能否根据图案直接判断？—— 数字的字体大小可能本身就暗示了尺寸
// 这两个想法都指向同一个结论：这条路（传统法）正在被淘汰。
// ---------------------------------------------------------------------------
ArmorType Detector::get_type(const Armor & armor)
{
  /// 优先根据当前armor.ratio判断
  /// TODO: 25赛季是否还需要根据比例判断大小装甲？能否根据图案直接判断？

  if (armor.ratio > 3.0) {
    // tools::logger()->debug(
    //   "[Detector] get armor type by ratio: BIG {} {:.2f}", ARMOR_NAMES[armor.name], armor.ratio);
    return ArmorType::big;
  }

  if (armor.ratio < 2.5) {
    // tools::logger()->debug(
    //   "[Detector] get armor type by ratio: SMALL {} {:.2f}", ARMOR_NAMES[armor.name], armor.ratio);
    return ArmorType::small;
  }

  // tools::logger()->debug("[Detector] get armor type by name: {}", ARMOR_NAMES[armor.name]);

  // 英雄、基地只能是大装甲板
  if (armor.name == ArmorName::one || armor.name == ArmorName::base) {
    return ArmorType::big;
  }

  // 其他所有（工程、哨兵、前哨站、步兵）都是小装甲板
  /// TODO: 基地顶装甲是小装甲板
  return ArmorType::small;
}

// ---------------------------------------------------------------------------
// get_center_norm：归一化中心点，和 yolov5.cpp 里的同名函数完全一样
//
// 注意这里传的 bgr_img 在 YOLO 精修路径下是**整图**（yolov5.cpp 传的是 raw_img），
// 所以归一化基准是整幅画面，和 Tracker 的判断口径一致。
// ---------------------------------------------------------------------------
cv::Point2f Detector::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

// ---------------------------------------------------------------------------
// save：把图案区写成 jpg
//
// 和 yolov5.cpp 的 save() 的区别：那边存整帧（tmp_img_），这边只存抠出来的
// 装甲板图案。显然这边更合适做训练集——图小、已对齐、直接能标注。
// 文件名格式是「类别_时间戳.jpg」，按类别排序就能批量检查。
// ---------------------------------------------------------------------------
void Detector::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, armor.pattern);
}

// ---------------------------------------------------------------------------
// show_result：调试可视化
//
// 画两种东西，颜色区分：
//   黄色 = 灯条（带角度误差/长宽比/长度/颜色）
//   绿色 = 装甲板（带 ratio/side_ratio/矩形误差/置信度/名字/尺寸）
// 这个信息密度很适合调传统法阈值——出问题时一眼能看出是哪一步筛掉了。
// ---------------------------------------------------------------------------
void Detector::show_result(
  const cv::Mat & binary_img, const cv::Mat & bgr_img, const std::list<Lightbar> & lightbars,
  const std::list<Armor> & armors, int frame_count) const
{
  auto detection = bgr_img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});

  for (const auto & lightbar : lightbars) {
    auto info = fmt::format(
      "{:.1f} {:.1f} {:.1f} {}", lightbar.angle_error * 57.3, lightbar.ratio, lightbar.length,
      COLORS[lightbar.color]);
    tools::draw_text(detection, info, lightbar.top, {0, 255, 255});
    tools::draw_points(detection, lightbar.points, {0, 255, 255}, 3);
  }

  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {:.2f} {:.1f} {:.2f} {} {}", armor.ratio, armor.side_ratio,
      armor.rectangular_error * 57.3, armor.confidence, ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.left.bottom, {0, 255, 0});
  }

  // 二值图也缩一半，但最后没有显示（那行 imshow 被注释了）。
  // 所以 binary_img2 算出来是死代码——不过开销很小，留着方便随时打开。
  cv::Mat binary_img2;
  cv::resize(binary_img, binary_img2, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::resize(detection, detection, {}, 0.5, 0.5);     // 显示时缩小图片尺寸

  // cv::imshow("threshold", binary_img2);
  // 窗口名和 yolov5.cpp 一样都是 "detection"，所以两者不能同时开
  cv::imshow("detection", detection);
}

// ---------------------------------------------------------------------------
// lightbar_points_corrector：用 PCA + 亮度跳变精修灯条端点
//
// ⚠️ 当前是**关闭**状态（调用点被注释在 detect(armor, img) 的 179 行）。
//    保留它是因为思路有价值：minAreaRect 给的端点受二值化边界影响，
//    误差 1~2 像素；这里用「亮度梯度最大处」定位真实端点，能到亚像素。
//
// 实现思路：
//   1) 把灯条 ROI 外扩 7%，归一化亮度（减少曝光差异的影响）
//   2) 对 ROI 求质心（亮度加权）
//   3) 用 PCA 求亮度分布的主轴方向 → 灯条的真实朝向
//   4) 从质心沿主轴向上/向下搜索「亮度突变点」（从中跳到暗的位置）
//   5) 横向采样多条线，取候选点的均值，抗噪
//
// 几个可疑之处（如果要启用，先检查这几条）：
//   - 横向偏移 i_offset 只加在 x 上，没有按「垂直于主轴」的方向偏移。
//     主轴倾斜时，这个平行采样线其实是错的，采到的是斜线。
//   - 亮度差用的是灰度图的 at<uchar> 直接取整像素，没有真正做到双线性插值
//     （注释里写了「使用双线性插值提升精度」，但代码只是取整点）。
//   - 如果某条采样线没找到跳变，就不贡献候选；如果全部失败，返回 (-1,-1)。
//     调用方没有检查这个哨兵值——不过现在没人调用，所以还没暴雷。
// ---------------------------------------------------------------------------
void Detector::lightbar_points_corrector(Lightbar & lightbar, const cv::Mat & gray_img) const
{
  // 配置参数
  constexpr float MAX_BRIGHTNESS = 25;  // 归一化最大亮度值
  constexpr float ROI_SCALE = 0.07;     // ROI扩展比例
  constexpr float SEARCH_START = 0.4;   // 搜索起始位置比例（原0.8/2）
  constexpr float SEARCH_END = 0.6;     // 搜索结束位置比例（原1.2/2）

  // 扩展并裁剪ROI
  cv::Rect roi_box = lightbar.rotated_rect.boundingRect();
  roi_box.x -= roi_box.width * ROI_SCALE;
  roi_box.y -= roi_box.height * ROI_SCALE;
  roi_box.width += 2 * roi_box.width * ROI_SCALE;
  roi_box.height += 2 * roi_box.height * ROI_SCALE;

  // 边界约束
  // 用 &= 和图像矩形求交集，自动处理越界（结果会被裁到图像内）
  roi_box &= cv::Rect(0, 0, gray_img.cols, gray_img.rows);

  // 归一化ROI
  cv::Mat roi = gray_img(roi_box);
  const float mean_val = cv::mean(roi)[0];
  // 注意 roi 是 gray_img 的视图，convertTo 会**新建**一个 Mat 赋给 roi，
  // 所以这一步之后 roi 不再指向 gray_img（gray_img 本身没被改动，正确）。
  roi.convertTo(roi, CV_32F);
  cv::normalize(roi, roi, 0, MAX_BRIGHTNESS, cv::NORM_MINMAX);

  // 计算质心
  // 注意 cv::moments 的 m00 是「所有像素值之和」（对浮点图就是亮度和），
  // 所以这实际上是**亮度加权质心**，比几何中心更贴合灯条真实中心。
  const cv::Moments moments = cv::moments(roi);
  const cv::Point2f centroid(
    moments.m10 / moments.m00 + roi_box.x, moments.m01 / moments.m00 + roi_box.y);

  // 生成稀疏点云（优化性能）
  // 注意这里没有做「稀疏化」，是把所有非零像素都放进去了。
  // 注释说「稀疏」指的是「权重为 0 的点不参与」，实际点数可能上万。
  std::vector<cv::Point2f> points;
  for (int i = 0; i < roi.rows; ++i) {
    for (int j = 0; j < roi.cols; ++j) {
      const float weight = roi.at<float>(i, j);
      if (weight > 1e-3) {          // 忽略极小值提升性能
        points.emplace_back(j, i);  // 坐标相对于ROI区域
      }
    }
  }

  // PCA计算对称轴方向
  // DATA_AS_ROW：每行是一个样本点（N×2 的矩阵）。
  // eigenvectors 的第 0 行就是最大方差方向，即灯条的长轴方向。
  cv::PCA pca(cv::Mat(points).reshape(1), cv::Mat(), cv::PCA::DATA_AS_ROW);
  cv::Point2f axis(pca.eigenvectors.at<float>(0, 0), pca.eigenvectors.at<float>(0, 1));
  axis /= cv::norm(axis);
  if (axis.y > 0) axis = -axis;  // 统一方向
  // ↑ 统一成「向上」（y 为负），这样下面 find_corner(1) 是向上找、
  //   find_corner(-1) 是向下找，语义固定。

  const auto find_corner = [&](int direction) -> cv::Point2f {
    const float dx = axis.x * direction;
    const float dy = axis.y * direction;
    const float search_length = lightbar.length * (SEARCH_END - SEARCH_START);

    std::vector<cv::Point2f> candidates;

    // 横向采样多个候选线
    // ⚠️ 前面提到的可疑点：i_offset 只加到 x 上，
    // 没有沿「垂直于 axis」的方向偏移。灯条竖直时（axis ≈ (0,-1)）恰好等价，
    // 倾斜时就会有偏差。
    const int half_width = (lightbar.width - 2) / 2;
    for (int i_offset = -half_width; i_offset <= half_width; ++i_offset) {
      // 计算搜索起点
      cv::Point2f start_point(
        centroid.x + lightbar.length * SEARCH_START * dx + i_offset,
        centroid.y + lightbar.length * SEARCH_START * dy);

      // 沿轴搜索亮度跳变点
      cv::Point2f corner = start_point;
      float max_diff = 0;
      bool found = false;

      for (float step = 0; step < search_length; ++step) {
        const cv::Point2f cur_point(start_point.x + dx * step, start_point.y + dy * step);

        // 边界检查
        if (
          cur_point.x < 0 || cur_point.x >= gray_img.cols || cur_point.y < 0 ||
          cur_point.y >= gray_img.rows) {
          break;
        }

        // 计算亮度差（使用双线性插值提升精度）
        // 注释说双线性插值，实际是 Point2i 强转成整像素——名不符实。
        const auto prev_val = gray_img.at<uchar>(cv::Point2i(cur_point - cv::Point2f(dx, dy)));
        const auto cur_val = gray_img.at<uchar>(cv::Point2i(cur_point));
        // 注意是 prev - cur（正的跳变），即「从亮到暗」才是灯条端点。
        // 如果反过来（从暗到亮），diff 为负，不会被选中。
        const float diff = prev_val - cur_val;

        // prev_val > mean_val 这个条件保证「起跳点确实够亮」，
        // 排除背景里的小梯度（比如地面的纹理）。
        if (diff > max_diff && prev_val > mean_val) {
          max_diff = diff;
          corner = cur_point - cv::Point2f(dx, dy);  // 跳变发生在上一位置
          found = true;
        }
      }

      if (found) {
        candidates.push_back(corner);
      }
    }

    // 返回候选点均值
    // 用均值而不是中位数，对离群点敏感。更好的做法是取中位数或去掉最大最小。
    return candidates.empty()
             ? cv::Point2f(-1, -1)
             : std::accumulate(candidates.begin(), candidates.end(), cv::Point2f(0, 0)) /
                 static_cast<float>(candidates.size());
  };

  // 并行检测顶部和底部
  // （注释写「并行」，实际是顺序调用，没有并行）
  lightbar.top = find_corner(1);
  lightbar.bottom = find_corner(-1);
}

}  // namespace auto_aim
