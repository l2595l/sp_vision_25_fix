// ============================================================================
// yolov8.cpp —— YOLOv8 实现
//
// 和前两代最大的不同：**推理结果只给了颜色，编号还得再过一次 CNN**。
// 所以 parse() 里多了一段「抠图案 → classify → get_type」的流程，
// 而 yolov5 / yolo11 都是网络直接给完整语义。
//
// 另外输入尺寸是 416×416（不是 640），所以所有坐标换算的常量都不同。
// ============================================================================

#include "yolov8.hpp"

#include <fmt/chrono.h>
#include <omp.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <filesystem>
#include <random>

#include "tasks/auto_aim/classifier.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
// ---------------------------------------------------------------------------
// 构造
//
// ★ 初始化列表里有三个对象，其中两个是"外挂"：
//   classifier_  —— 认数字的小 CNN，真正会用
//   detector_    —— 传统检测器，**本类从不使用**，但构造一份要额外加载两份模型
//                   （Detector 内部还有自己的 Classifier）。而且没传 debug 参数，
//                   所以它默认 debug = true。
//
// 这里还 include 了 <omp.h> 和 <random>，但文件里没有用到任何 OpenMP 指令和随机数
// ——是从别处复制过来的残留。
// ---------------------------------------------------------------------------
YOLOV8::YOLOV8(const std::string & config_path, bool debug)
: classifier_(config_path), detector_(config_path), debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  model_path_ = yaml["yolov8_model_path"].as<std::string>();
  device_ = yaml["device"].as<std::string>();
  binary_threshold_ = yaml["threshold"].as<double>();
  min_confidence_ = yaml["min_confidence"].as<double>();
  int x = 0, y = 0, width = 0, height = 0;
  x = yaml["roi"]["x"].as<int>();
  y = yaml["roi"]["y"].as<int>();
  width = yaml["roi"]["width"].as<int>();
  height = yaml["roi"]["height"].as<int>();
  use_roi_ = yaml["use_roi"].as<bool>();
  roi_ = cv::Rect(x, y, width, height);
  offset_ = cv::Point2f(x, y);

  save_path_ = "imgs";
  std::filesystem::create_directory(save_path_);

  auto model = core_.read_model(model_path_);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  // ★ 注意 416×416，不是 640。这是 YOLOv8n 在小目标场景下的常用折中：
  //   面积只有 640 的 42%，推理快约 2.4 倍，但远距离小装甲板更容易漏。
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 416, 416, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  // TODO: ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
}

// ---------------------------------------------------------------------------
// detect：结构和其他两代一样，只有尺寸常量和推理请求的处理不同
//
// 注意这里仍然是**每帧新建 InferRequest**（yolo11 已经改成成员复用了，
// 这个文件没同步改）。因为 YOLOv8 已经不在主用配置里，作者应该是懒得改了。
// ---------------------------------------------------------------------------
std::list<Armor> YOLOV8::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return std::list<Armor>();
  }

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) {  // -1 表示该维度不裁切
      roi_.width = raw_img.cols;
    }
    if (roi_.height == -1) {  // -1 表示该维度不裁切
      roi_.height = raw_img.rows;
    }
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  // 416 而不是 640。这个值在**三个地方**各写了一遍（这里、Mat 构造、Tensor 形状），
  // 改尺寸时必须三处同步。
  auto x_scale = static_cast<double>(416) / bgr_img.rows;
  auto y_scale = static_cast<double>(416) / bgr_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(bgr_img.rows * scale);
  auto w = static_cast<int>(bgr_img.cols * scale);

  // preproces
  // 同样是贴左上角的 letterbox（黑边在右下），所以坐标还原只除 scale。
  auto input = cv::Mat(416, 416, CV_8UC3, cv::Scalar(0, 0, 0));
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(bgr_img, input(roi), {w, h});
  ov::Tensor input_tensor(ov::element::u8, {1, 416, 416, 3}, input.data);

  /// infer
  auto infer_request = compiled_model_.create_infer_request();
  infer_request.set_input_tensor(input_tensor);
  infer_request.infer();

  // postprocess
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  // 输出是 [1, 14, 8400]（列优先），所以构造出 14 行 8400 列的 Mat，parse 里 transpose。
  // 14 = 4 xywh + 2 类 + 8 关键点
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());

  return parse(scale, output, raw_img, frame_count);
}

// ---------------------------------------------------------------------------
// parse：解码 + 补上"网络没给的那部分语义"
//
// 和前两代的结构差异就在最后那个循环里——多了三步：
//   get_pattern（抠图）→ classifier_.classify（认数字）→ get_type（猜尺寸）
// ===========================================================================
std::list<Armor> YOLOV8::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  // for each row: xywh + classess
  // [14, 8400] → [8400, 14]，同样是每帧一次的内存搬运
  cv::transpose(output, output);

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;
  for (int r = 0; r < output.rows; r++) {
    // 按 class_num_ = 2 切分：
    //   [0..3]   xywh
    //   [4..5]   2 个颜色类分数
    //   [6..13]  4 个关键点 × 2
    auto xywh = output.row(r).colRange(0, 4);
    auto scores = output.row(r).colRange(4, 4 + class_num_);
    auto one_key_points = output.row(r).colRange(4 + class_num_, 14);

    std::vector<cv::Point2f> armor_key_points;

    double score;
    cv::Point max_point;
    // 取两类里分数高的那个。因为只有颜色两类，argmax 得到的 max_point.x
    // 就是「红 or 蓝」的索引——但注意这个索引是**给 Armor 构造函数当 color_id 用的**，
    // 而 Armor 的 color_id 构造路径期望的顺序必须和训练时的类别顺序一致。
    cv::minMaxLoc(scores, nullptr, &score, nullptr, &max_point);

    if (score < score_threshold_) continue;

    auto x = xywh.at<float>(0);
    auto y = xywh.at<float>(1);
    auto w = xywh.at<float>(2);
    auto h = xywh.at<float>(3);
    auto left = static_cast<int>((x - 0.5 * w) / scale);
    auto top = static_cast<int>((y - 0.5 * h) / scale);
    auto width = static_cast<int>(w / scale);
    auto height = static_cast<int>(h / scale);

    // 4 个关键点，顺序不可靠，下面统一排序
    for (int i = 0; i < 4; i++) {
      float x = one_key_points.at<float>(0, i * 2 + 0) / scale;
      float y = one_key_points.at<float>(0, i * 2 + 1) / scale;
      cv::Point2f kp = {x, y};
      armor_key_points.push_back(kp);
    }
    ids.emplace_back(max_point.x);
    confidences.emplace_back(score);
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(armor_key_points);
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    // 必须先排序再构造，因为构造函数要根据角点算 center/ratio
    sort_keypoints(armors_key_points[i]);
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  // ★ 本类独有的三段：抠图 → 认数字 → 猜尺寸
  for (auto it = armors.begin(); it != armors.end();) {
    // 用 4 个角点外扩出装甲板矩形，抠出图案。
    // 注意 get_pattern 可能返回**空 Mat**（ROI 越界时），下面的 classifier_
    // 收到空图会怎样取决于它的实现——大概率是 resize 报错或者得到一个全黑输入。
    // 这是本类比其他两代更容易在生产环境崩的一处。
    it->pattern = get_pattern(bgr_img, *it);
    // classify 会原地填 name 和 confidence（编号 + 置信度）
    classifier_.classify(*it);

    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

    // 注意顺序和别的类不同：**先 get_type 再 check_type**。
    // 因为 type 不是网络给的，得先猜出来（靠名字），才能做一致性检查。
    it->type = get_type(*it);
    if (!check_type(*it)) {
      it = armors.erase(it);
      continue;
    }

    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

// ---------------------------------------------------------------------------
// check_name / check_type：和另外两代逐字相同
// ---------------------------------------------------------------------------
bool YOLOV8::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于分类器的迭代
  // if (name_ok && !confidence_ok) save(armor);

  return name_ok && confidence_ok;
}

bool YOLOV8::check_type(const Armor & armor) const
{
  auto name_ok = (armor.type == ArmorType::small)
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
                      armor.name != ArmorName::outpost);

  // 保存异常的图案，用于分类器的迭代
  // if (!name_ok) save(armor);

  return name_ok;
}

// ---------------------------------------------------------------------------
// get_type：纯按名字猜尺寸
//
// 和 detector.cpp 的 get_type 相比，这里**没有 ratio 判断**——
// 因为 Armor 的这个构造路径不计算 ratio（它没有灯条信息），
// 所以只能靠先验知识：英雄/基地是大板，工程/哨兵/前哨站是小板，
// 3/4/5 号默认按小板处理。
//
// 这个假设的代价：3/4/5 号的大装甲板会被判成 small，
// 然后 check_type 会因为「small + three」不矛盾而放行——结果就是用小板尺寸
// 去解算大板，PnP 解出的距离会偏。
// 这也是为什么后来的 YOLOv5（双头）和 YOLO11（38 类）都让网络直接给出尺寸。
// ---------------------------------------------------------------------------
ArmorType YOLOV8::get_type(const Armor & armor)
{
  // 英雄、基地只能是大装甲板
  if (armor.name == ArmorName::one || armor.name == ArmorName::base) {
    return ArmorType::big;
  }

  // 工程、哨兵、前哨站只能是小装甲板
  if (
    armor.name == ArmorName::two || armor.name == ArmorName::sentry ||
    armor.name == ArmorName::outpost) {
    return ArmorType::small;
  }

  // 步兵假设为小装甲板
  // ↑ 注意"步兵"包含 3/4/5 号，而它们其实也有大装甲板版本。
  return ArmorType::small;
}

cv::Point2f YOLOV8::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

// ---------------------------------------------------------------------------
// get_pattern：用 4 个角点推算图案区
//
// 算法和 detector.cpp 里那个「从灯条 center 延长 1.125 倍」的思路一样，
// 但这里没有灯条，所以改成「以左边的两个角点（0=左上, 3=左下）为基准」：
//
//   (p0 + p3) / 2    左边中点
//   (p3 - p0)        左边向量（从上到下）
//   中点 ∓ 1.125 × 左边向量   → 向上/下各延长，得到覆盖整个装甲板的高度
//
// 右边同理，用 p1（右上）和 p2（右下）。
//
// 注意 1.125 的来历：0.5 × 126mm(装甲板高) / 56mm(灯条高)。
// 但这里算的是「角点到图案边的距离」，而 p0/p3 已经是装甲板的外角点了，
// 再延长 1.125 倍其实会**超出**装甲板本身。也就是说这个 ROI 偏大，
// 会带上一圈背景——对 32×32 的分类器来说，这等于引入了干扰信息。
// （对比 detector.cpp 版本：它是从灯条中心出发的，所以 1.125 是对的。
//   同一套系数被搬到不同起点上，就变成了过扩。这是复制代码时的典型问题。）
//
// 比 detector.cpp 版本好的一点：这里有**完整的 ROI 有效性检查**，
// 越界时返回空 Mat，而不是让 cv::Rect 自己去抛异常。
// ---------------------------------------------------------------------------
cv::Mat YOLOV8::get_pattern(const cv::Mat & bgr_img, const Armor & armor) const
{
  // 延长灯条获得装甲板角点
  // 1.125 = 0.5 * armor_height / lightbar_length = 0.5 * 126mm / 56mm
  auto tl = (armor.points[0] + armor.points[3]) / 2 - (armor.points[3] - armor.points[0]) * 1.125;
  auto bl = (armor.points[0] + armor.points[3]) / 2 + (armor.points[3] - armor.points[0]) * 1.125;
  auto tr = (armor.points[2] + armor.points[1]) / 2 - (armor.points[2] - armor.points[1]) * 1.125;
  auto br = (armor.points[2] + armor.points[1]) / 2 + (armor.points[2] - armor.points[1]) * 1.125;

  // 四个方向的极值（已经夹到图像内）
  auto roi_left = std::max<int>(std::min(tl.x, bl.x), 0);
  auto roi_top = std::max<int>(std::min(tl.y, tr.y), 0);
  auto roi_right = std::min<int>(std::max(tr.x, br.x), bgr_img.cols);
  auto roi_bottom = std::min<int>(std::max(bl.y, br.y), bgr_img.rows);
  auto roi_tl = cv::Point(roi_left, roi_top);
  auto roi_br = cv::Point(roi_right, roi_bottom);
  auto roi = cv::Rect(roi_tl, roi_br);

  // 检查ROI是否有效
  // 因为上面已经夹到 [0, cols]，所以 roi_left < 0 和 roi_right > cols 这两种情况
  // **不可能发生**，这两个检查是冗余的。
  // 真正有意义的是 roi_right <= roi_left（宽度为 0 或负）——
  // 当装甲板整个在画面外时会出现。
  if (roi_left < 0 || roi_top < 0 || roi_right <= roi_left || roi_bottom <= roi_top) {
    // std::cerr << "Invalid ROI: " << roi << std::endl;
    return cv::Mat();  // 返回一个空的Mat对象
  }

  // 检查ROI是否超出图像边界
  // 同上，夹取之后不可能越界。这两段检查是「防御性但无效」的——
  // 说明作者意识到越界会崩，但没意识到前面已经夹过了。
  if (roi_right > bgr_img.cols || roi_bottom > bgr_img.rows) {
    // std::cerr << "ROI out of image bounds: " << roi << " Image size: " << bgr_img.size()
    //           << std::endl;
    return cv::Mat();  // 返回一个空的Mat对象
  }

  // 返回浅拷贝（ROI 视图），不是新图
  return bgr_img(roi);
}

// ---------------------------------------------------------------------------
// save：和 detector.cpp 的一样，存 armor.pattern（不是整帧）
// ---------------------------------------------------------------------------
void YOLOV8::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, armor.pattern);
}

// ---------------------------------------------------------------------------
// draw_detections：注意这一行和别的类不同——没有 COLORS[armor.color]！
//   yolov5 / yolo11 都打印「置信度 颜色 编号 尺寸」，
//   yolov8 只打印「置信度 编号 尺寸」。
// 因为它的 color 是从 2 类 argmax 直接来的，可能作者觉得没必要显示。
// ---------------------------------------------------------------------------
void YOLOV8::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {}", armor.confidence, ARMOR_NAMES[armor.name], ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }

  if (use_roi_) {
    cv::Scalar green(0, 255, 0);
    cv::rectangle(detection, roi_, green, 2);
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::imshow("detection", detection);
}

// ---------------------------------------------------------------------------
// sort_keypoints：和 yolo11.cpp 里那份**逐字相同**，缺陷也一样——
// 按 y 排序分上下两组，隐含假设倾斜角 < 45°。倾斜更大时会排成循环移位，
// 导致 PnP 解出错误姿态（详见 yolo11.cpp 里那段长注释）。
//
// 三份完全相同的实现（yolov8 / yolo11 / 无），抽到 YOLOBase 里的成本很低，
// 但显然作者没做——这也是"三套检测器各自演化"留下的典型重复。
// ---------------------------------------------------------------------------
void YOLOV8::sort_keypoints(std::vector<cv::Point2f> & keypoints)
{
  if (keypoints.size() != 4) {
    std::cout << "beyond 4!!" << std::endl;
    return;
  }

  std::sort(keypoints.begin(), keypoints.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });

  std::vector<cv::Point2f> top_points = {keypoints[0], keypoints[1]};
  std::vector<cv::Point2f> bottom_points = {keypoints[2], keypoints[3]};

  std::sort(top_points.begin(), top_points.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.x < b.x;
  });

  std::sort(
    bottom_points.begin(), bottom_points.end(),
    [](const cv::Point2f & a, const cv::Point2f & b) { return a.x < b.x; });

  keypoints[0] = top_points[0];     // top-left
  keypoints[1] = top_points[1];     // top-right
  keypoints[2] = bottom_points[1];  // bottom-right
  keypoints[3] = bottom_points[0];  // bottom-left
}

std::list<Armor> YOLOV8::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
