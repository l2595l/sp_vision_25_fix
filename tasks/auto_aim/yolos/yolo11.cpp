// ============================================================================
// yolo11.cpp —— YOLO11 实现
//
// 本文件已过本地优化（见 yolo11.hpp 里带【优化】标记的两处）：
//   1) 复用 InferRequest，不再每帧 create
//   2) 移除从未使用的 Detector 成员
//
// 读这个文件最需要注意的是**输出张量的布局**，它是三个检测器里最反直觉的。
// ============================================================================

#include "yolo11.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
// ---------------------------------------------------------------------------
// 构造：和 yolov5 几乎一样，只有两处差别
//
//  1) 不再构造 detector_（已移除，见 .hpp）
//  2) 多了一句 infer_request_ = compiled_model_.create_infer_request();
//     把推理请求提前创建好，之后每帧复用——这是本文件的优化点。
//
// 关于"为什么成员初始化列表里只有 debug_"，因为其余成员都是赋值而不是构造，
// 而 cv::Rect / cv::Point2f 这类默认构造后就等着被赋值，所以没有性能损失。
// ---------------------------------------------------------------------------
YOLO11::YOLO11(const std::string & config_path, bool debug) : debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  // 同样是「按名字拼路径」：yolo11_model_path。注意这里**写死**了 "yolo11" 前缀，
  // 而 mt_detector 那边是用 yaml["yolo_name"] 动态拼的。
  // 所以如果配置里 yolo_name 写的是别的，本类仍然读 yolo11 的路径——
  // 两种拼接方式并存，是不一致的地方。
  model_path_ = yaml["yolo11_model_path"].as<std::string>();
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

  // 输入侧声明 u8 / NHWC / BGR，模型期望 NCHW，预处理里做 u8→f32、BGR→RGB、除以 255。
  // 这套配置和 yolov5.cpp 完全一致，所以两个模型对输入图像的要求相同。
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})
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

  // 只创建一次推理请求，后续每帧复用
  // 【优化】这一行是关键：InferRequest 内部持有输入/输出 tensor 和 plugin 的
  // 执行上下文。每帧新建 = 每帧重新分配这些资源 + 重新绑定，百微秒级开销。
  // 130fps 下大约占单帧预算（7.7ms）的 1~3%，不算大但完全是白给的。
  infer_request_ = compiled_model_.create_infer_request();
}

// ---------------------------------------------------------------------------
// detect：和 yolov5 的 detect 结构完全一样，唯一差别是推理那三行用了成员请求
// ---------------------------------------------------------------------------
std::list<Armor> YOLO11::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return std::list<Armor>();
  }

  cv::Mat bgr_img;
  // 注意 tmp_img_ 存的是**原图**（不是 ROI、不是缩放图），
  // 因为 save() 要存整帧。和 yolov5.cpp 不一样：那边是 parse() 里才赋值 tmp_img_，
  // 而且存的是传进 parse 的 bgr_img（也就是 raw_img）。
  tmp_img_ = raw_img;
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

  // 等比缩放到 640，取较小缩放比保证不变形
  auto x_scale = static_cast<double>(640) / bgr_img.rows;
  auto y_scale = static_cast<double>(640) / bgr_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(bgr_img.rows * scale);
  auto w = static_cast<int>(bgr_img.cols * scale);

  // preproces
  // 黑底 640×640 + 缩放图贴左上角。黑边在下和右，所以坐标还原只除 scale。
  auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(bgr_img, input(roi), {w, h});
  ov::Tensor input_tensor(ov::element::u8, {1, 640, 640, 3}, input.data);

  /// infer
  // 复用成员之间的推理请求，不再每帧新建
  // 注意这里仍然是**同步**推理（infer 而非 start_async），
  // 所以 input_tensor 指向的 input 在本函数内一直有效，不存在 mt_detector 那个 UAF。
  infer_request_.set_input_tensor(input_tensor);
  infer_request_.infer();

  // postprocess
  auto output_tensor = infer_request_.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  // ★ 关键：这里的 output_shape 是 [1, 50, 8400]，所以构造的 cv::Mat 是 50 行 8400 列。
  //   也就是说「行 = 属性，列 = 候选框」——和直觉相反。
  //   parse() 的第一件事就是 transpose 把它掰正。
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());

  return parse(scale, output, raw_img, frame_count);
}

// ---------------------------------------------------------------------------
// parse：解码 [50, 8400] → Armor 列表
//
// 转置后每行是一个候选框，50 列的含义：
//   [0..3]   cx, cy, w, h        （中心点 + 宽高，单位是 640 坐标系）
//   [4..41]  38 个类别分数        （注意：导出时通常已过 sigmoid，不需要再激活）
//   [42..49] 4 个关键点 × (x, y)  （640 坐标系）
//
// 这个布局和 yolov8 的 [8400, 14] 不同（那边是 4 框 + 2 类 + 8 点）。
// ---------------------------------------------------------------------------
std::list<Armor> YOLO11::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{  // for each row: xywh + classess
  // ★ 原地转置：[50, 8400] → [8400, 50]
  //
  // 这是每帧都要付的一笔开销：8400 × 50 × 4 字节 = 1.68 MB 的内存搬运。
  // 在笔记本上约 0.3ms，在 Jetson 上可能 1ms 以上——占单帧预算的 10~15%。
  //
  // 能不能省掉？可以：不改数据，而是按「列优先」的方式遍历（把 row 改成 col），
  // 或者直接在 openvino 的 PrePostProcessor 里声明输出布局让它顺手转。
  // 最简单的是前者：把下面的 output.row(r) 换成按列索引。
  cv::transpose(output, output);

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;
  for (int r = 0; r < output.rows; r++) {
    // 三段切分，边界全靠 class_num_：
    //   xywh   = [0, 4)
    //   scores = [4, 4+38) = [4, 42)
    //   关键点 = [42, 50)
    auto xywh = output.row(r).colRange(0, 4);
    auto scores = output.row(r).colRange(4, 4 + class_num_);
    auto one_key_points = output.row(r).colRange(4 + class_num_, 50);

    std::vector<cv::Point2f> armor_key_points;

    // 取 38 类里分数最高的那个。注意只取 max，没有做「多类同时成立」的检查——
    // 而装甲板的颜色和编号本来就应该唯一，所以 argmax 是合理的。
    // 但代价是：如果网络对「红 3 号」和「蓝 3 号」都给了 0.4，argmax 会硬选一个，
    // 没有任何「模型不确定」的信号传出来。
    double score;
    cv::Point max_point;
    cv::minMaxLoc(scores, nullptr, &score, nullptr, &max_point);

    // 注意这里用的是硬编码的 score_threshold_(0.7)，而 yaml 里还有 min_confidence_(0.8)，
    // 在 check_name() 里才用。两道阈值，分工和 yolov5 一样。
    if (score < score_threshold_) continue;

    // xywh（中心点 + 宽高）→ 左上角 + 宽高，同时除以 scale 还原到原图坐标。
    // 注意这里**没有减 padding 偏移**，因为 letterbox 是贴左上角的，
    // 黑边在右下侧，所以只需要缩放。
    auto x = xywh.at<float>(0);
    auto y = xywh.at<float>(1);
    auto w = xywh.at<float>(2);
    auto h = xywh.at<float>(3);
    auto left = static_cast<int>((x - 0.5 * w) / scale);
    auto top = static_cast<int>((y - 0.5 * h) / scale);
    auto width = static_cast<int>(w / scale);
    auto height = static_cast<int>(h / scale);

    // 4 个关键点，每个 2 个坐标。注意这里**没有排序**，
    // 网络给的顺序是不可靠的，排序在下面 sort_keypoints() 里做。
    for (int i = 0; i < 4; i++) {
      float x = one_key_points.at<float>(0, i * 2 + 0) / scale;
      float y = one_key_points.at<float>(0, i * 2 + 1) / scale;
      cv::Point2f kp = {x, y};
      armor_key_points.push_back(kp);
    }
    // ids 就是 0~37 的类别索引，直接传给 Armor 的单头构造函数，
    // 由 armor.cpp 里的查表逻辑解码成颜色/编号/尺寸。
    ids.emplace_back(max_point.x);
    confidences.emplace_back(score);
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(armor_key_points);
  }

  // NMS 去重。和 yolov5 一样，阈值传的是 score_threshold_ 而不是 min_confidence_。
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    // ★ 排序在这里发生，注意是在构造 Armor **之前**，
    // 因为 Armor 的构造函数会立刻根据角点算 center / ratio / 几何量，
    // 顺序错了这些量就全错。
    sort_keypoints(armors_key_points[i]);
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  // 业务过滤，和 yolov5 一模一样的两个检查
  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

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
// check_name / check_type：和 yolov5.cpp 里的实现**逐字相同**
//
// （两处三份重复代码：yolov5 / yolov8 / yolo11 各一份。抽到 YOLOBase 里
//   只要改一次，但那样就得把这几个函数变成 protected 并且共享成员变量。）
// ---------------------------------------------------------------------------
bool YOLO11::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于神经网络的迭代
  // if (name_ok && !confidence_ok) save(armor);

  return name_ok && confidence_ok;
}

bool YOLO11::check_type(const Armor & armor) const
{
  auto name_ok = (armor.type == ArmorType::small)
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
                      armor.name != ArmorName::outpost);

  // 保存异常的图案，用于神经网络的迭代
  // if (!name_ok) save(armor);

  return name_ok;
}

cv::Point2f YOLO11::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

// ---------------------------------------------------------------------------
// ★ sort_keypoints：把 4 个无序角点排成 [左上, 右上, 右下, 左下]
//
// 这是我认为**最该修**的一处（P0），因为它错得很隐蔽：
//
// 做法：
//   1) 按 y 升序排序，取前两个当「上边两个点」，后两个当「下边两个点」
//   2) 上边两个按 x 升序 → 左上、右上
//   3) 下边两个按 x 升序 → 左下、右下
//
// 为什么会在什么情况下错：
//   这个分法隐含假设「上边的点的 y 一定比下边的点小」，也就是
//   **装甲板的倾斜角（roll）必须小于 45°**。一旦超过：
//     - 车侧对画面时（yaw ≈ 90°）投影出一个很窄的四边形，容易翻
//     - 近距离仰视时（pitch 大）角点位置会剧烈变形
//     - 目标在画面边缘时镜头畸变会放大变形
//   「左上」被分到下半组、「左下」被分到上半组，于是排出来的顺序变成
//   [左下, 左上, 右上, 右下] —— 一个循环移位。
//
// 后果不是崩溃，而是 PnP 解出一个**绕视线轴转了 90° 的姿态**，
// 或者四个 3D-2D 对应关系错位导致解出的距离/角度完全错误。
// 症状是「偶发打偏，而且偏得很离谱」，从现象上很难联想到角点排序。
//
// 正确做法（按可靠性排序）：
//   a) 用「中心点 + 角度」排序：算 4 点质心，按 atan2 排序，天然鲁棒
//   b) 先找「距离最远的两个点」当对角线，再分两侧——利用装甲板是矩形的先验
//   c) 用叉积判断哪些点在「同一条边」上
//
// 顺带一个问题：size != 4 时用 std::cout 打印 "beyond 4!!" 然后 return，
// 但**没有修正 keypoints**，调用方拿到的是一个顺序未知的 4 点数组，
// 照样会传进 Armor 构造函数。这里应该抛异常或者让调用方跳过这个目标。
// 另外用 std::cout 而不是 logger，在实机上根本看不到（stdout 被重定向时）。
// ---------------------------------------------------------------------------
void YOLO11::sort_keypoints(std::vector<cv::Point2f> & keypoints)
{
  if (keypoints.size() != 4) {
    std::cout << "beyond 4!!" << std::endl;
    return;
  }

  // 第一步：按 y 排序，前两个视为上边
  std::sort(keypoints.begin(), keypoints.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });

  std::vector<cv::Point2f> top_points = {keypoints[0], keypoints[1]};
  std::vector<cv::Point2f> bottom_points = {keypoints[2], keypoints[3]};

  // 第二步：上下两组各自按 x 排序
  std::sort(top_points.begin(), top_points.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.x < b.x;
  });

  std::sort(
    bottom_points.begin(), bottom_points.end(),
    [](const cv::Point2f & a, const cv::Point2f & b) { return a.x < b.x; });

  // 第三步：按顺时针写回。注意 bottom_points[1] 在前、[0] 在后，
  // 因为右边那个点的 x 更大。
  keypoints[0] = top_points[0];     // top-left
  keypoints[1] = top_points[1];     // top-right
  keypoints[2] = bottom_points[1];  // bottom-right
  keypoints[3] = bottom_points[0];  // bottom-left
}

// ---------------------------------------------------------------------------
// draw_detections / save / postprocess：和 yolov5.cpp 里的同名函数几乎逐字相同
// ---------------------------------------------------------------------------
void YOLO11::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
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

void YOLO11::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, tmp_img_);
}

std::list<Armor> YOLO11::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
