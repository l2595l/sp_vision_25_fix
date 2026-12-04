// ============================================================================
// yolov5.cpp —— YOLOv5 装甲板检测器（当前配置实际在用的那一个）
//
// 与 yolo11.cpp 的核心区别在**输出格式**：
//   YOLOv5 : [1, 25200, 22]  已转置好，每行一个候选框，22 列
//            0-1 xy 点A   2-3 xy 点B   4-5 xy 点C   6-7 xy 点D
//            8 置信度(objectness)  9-12 颜色 4 类独热  13-21 编号 9 类独热
//   YOLO11 : [1, 50, 8400]   列优先，需要先 transpose，且有 38 类单头
//
// 也就是说 YOLOv5 用的是**双头**（颜色和编号各一个 softmax 头），
// 所以一共 4 + 9 = 13 类，而不是 YOLO11 的 38 类。
// 这也是 armor.cpp 里有两个不同构造函数的根本原因。
// ============================================================================

#include "yolov5.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
// ---------------------------------------------------------------------------
// 构造：读配置 + 建 OpenVINO 预处理管线 + 编译模型
//
// 注意初始化列表里的 detector_(config_path, false)：
// Detector 是**传统灯条检测器**，本身不含神经网络，构造很轻。
// 它的作用见下面 use_traditional_ 分支——用来二次矫正角点。
// 这一点和 YOLO11 不同：YOLO11 里的 detector_ 是纯浪费（从未被调用）。
// ---------------------------------------------------------------------------
YOLOV5::YOLOV5(const std::string & config_path, bool debug)
: debug_(debug), detector_(config_path, false)
{
  auto yaml = YAML::LoadFile(config_path);

  // 模型路径与推理设备。device 的取值是 OpenVINO 的插件名：
  //   "CPU" / "GPU"（Intel 核显）/ "GPU.0" / "AUTO" / "MULTI:CPU,GPU"
  // 注意 "GPU" 指的是 Intel GPU 插件，不是 NVIDIA 的 CUDA。
  // 没有 Intel 核显的机器（比如纯 NVIDIA 台式机）必须改成 "CPU"，否则
  // compile_model 抛异常，而且错误信息会指向模型内部，很容易误判成模型损坏。
  model_path_ = yaml["yolov5_model_path"].as<std::string>();
  device_ = yaml["device"].as<std::string>();
  binary_threshold_ = yaml["threshold"].as<double>();
  min_confidence_ = yaml["min_confidence"].as<double>();
  // ROI（感兴趣区域）：只在画面的一块矩形里检测。
  // 作用是砍掉无关区域、降低误检，同时缩小送进网络的图（如果同时改小 resize 尺寸）。
  // -1 表示该维度不裁切，在 detect() 里才被替换成实际宽高。
  int x = 0, y = 0, width = 0, height = 0;
  x = yaml["roi"]["x"].as<int>();
  y = yaml["roi"]["y"].as<int>();
  width = yaml["roi"]["width"].as<int>();
  height = yaml["roi"]["height"].as<int>();
  use_roi_ = yaml["use_roi"].as<bool>();
  // use_traditional: 神经网络出框之后，再用传统灯条法在框内重新找角点。
  // 开了会更准（亚像素级），但每帧多一次传统检测的耗时。
  use_traditional_ = yaml["use_traditional"].as<bool>();
  roi_ = cv::Rect(x, y, width, height);
  // offset_ 记录 ROI 的原点。解析出的角点是 ROI 局部坐标，必须加回这个偏移
  // 才能变回整图坐标——否则一旦开了 ROI，所有点都会整体偏移，PnP 直接解错。
  offset_ = cv::Point2f(x, y);

  save_path_ = "imgs";
  std::filesystem::create_directory(save_path_);

  auto model = core_.read_model(model_path_);

  // ---- OpenVINO 预处理管线 ----
  // 这里把「格式转换 + 归一化」交给 OpenVINO 自己做（在 CPU/GPU 上执行），
  // 好处是省掉一次 cv::Mat 的 float 转换和一次 cvtColor，坏处是行为不透明、不好调。
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  // 声明**输入张量**的格式：u8、NHWC、BGR、尺寸 1x640x640x3。
  // 也就是说我们喂进去的是原始 8 位 BGR 图（cv::Mat 的默认格式），不用自己转。
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  // 声明**模型期望**的格式：NCHW。
  // OpenVINO 会自动插入 transpose，把 HWC 排成 CHW。
  input.model().set_layout("NCHW");

  // 预处理动作，按顺序执行：
  //   1) u8 → f32
  //   2) BGR → RGB（网络训练时用的是 RGB）
  //   3) 除以 255，把 0~255 映射到 0~1
  // 注意顺序：先转类型再除，如果先除会得到 f32 结果同样正确，但 OpenVINO 会多一次转换。
  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  // TODO: ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
  // 这行注释是作者留的：上面已经设了 LATENCY 模式（见下面 compile_model），
  // 但预处理管线本身也可以传 hint，作者不确定是否需要，留了个 TODO。
  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
  // LATENCY 模式告诉 OpenVINO「我只关心单次推理延迟，不在乎吞吐」，
  // 它会倾向于少开线程、少做流水。对逐帧实时处理是对的；
  // 如果要离线批量跑视频，改成 THROUGHPUT 会快好几倍。
}

// ---------------------------------------------------------------------------
// detect：一帧图 → 装甲板列表
//
// 流程：ROI 裁切 → 等比缩放贴到 640×640 左上角 → 推理 → 解析 → NMS → 业务过滤
// ---------------------------------------------------------------------------
std::list<Armor> YOLOV5::detect(const cv::Mat & raw_img, int frame_count)
{
  // 空图直接返回。相机掉线、USB 断流时 read() 会给出空 Mat。
  // 这里只 warn 不抛异常，让上层主循环继续转——这是对的，
  // 单帧丢失不该让整个程序退出。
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
    // 注意：cv::Mat 的 ROI 是**浅拷贝**，共享同一块像素内存，不复制数据。
    // 所以这一步几乎零开销。但也意味着后面如果原地修改 bgr_img，
    // 会改到 raw_img（这里没有原地修改，所以安全）。
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  // ---- 等比缩放（letterbox 的第一步）----
  // 取两个方向缩放比的较小值，保证整幅图都能塞进 640×640 且不变形。
  // 例：1920×1080 → scale = 640/1920 = 0.333 → 640×360
  //     1080×1920 → scale = 640/1920 = 0.333 → 360×640
  auto x_scale = static_cast<double>(640) / bgr_img.rows;
  auto y_scale = static_cast<double>(640) / bgr_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(bgr_img.rows * scale);
  auto w = static_cast<int>(bgr_img.cols * scale);

  // preproces
  // 建一张 640×640 的全黑底图，再把缩放后的图贴在**左上角**（Rect(0,0,w,h)）。
  // 这就是 letterbox 的第二步：黑边全部在右侧和下侧。
  //
  // 关键点：因为是贴左上角，而不是居中，所以角点坐标还原时**只需要除以 scale**，
  // 不需要减去任何 padding 偏移。一旦有人把它改成居中（为了和训练脚本一致），
  // 就必须在 parse() 里同步减去 (640-w)/2 和 (640-h)/2，否则所有框整体偏移。
  // 这是最容易被改错、又最难察觉的一处。
  auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(bgr_img, input(roi), {w, h});
  // 注意：ov::Tensor 只是**包装** input.data 这块外部内存，并不持有。
  // 这里安全，因为 infer() 是同步的，函数返回前一直活着。
  // 但在异步版本（mt_detector）里这么写就会变成悬垂指针——那边必须把图一起入队。
  ov::Tensor input_tensor(ov::element::u8, {1, 640, 640, 3}, input.data);

  // infer
  // 每帧新建一个 InferRequest。OpenVINO 的 InferRequest 可以复用，
  // create 的开销在百微秒量级，130fps 下累计起来不小。
  // （yolo11.cpp 里已经改成成员变量复用，这里还是老写法）
  auto infer_request = compiled_model_.create_infer_request();
  infer_request.set_input_tensor(input_tensor);
  infer_request.infer();

  // postprocess
  // 输出形状 [1, 25200, 22]，直接按 (25200, 22) 的 CV_32F 矩阵来读。
  // 和 YOLO11 不同：**这里不需要 transpose**，YOLOv5 的导出格式已经是行优先。
  // 25200 = 80×80×3 + 40×40×3 + 20×20×3（三个尺度 × 每个格子 3 个锚框）
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());

  return parse(scale, output, raw_img, frame_count);
}

// ---------------------------------------------------------------------------
// parse：把网络输出解码成 Armor 列表
//
// 参数说明：
//   scale     —— 缩放比，用来把 640 坐标系下的角点还原回原图
//   output    —— [25200, 22] 的原始输出
//   bgr_img   —— **原图**（不是 ROI 也不是缩放图），用于 debug 绘制和归一化中心点
//   frame_count —— 帧号，仅用于界面上显示
// ---------------------------------------------------------------------------
std::list<Armor> YOLOV5::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  // for each row: xywh + classess
  // （作者原注释写的是 xywh，其实这里没有用宽高，只用到了 4 个角点）
  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  // ---- 第一遍：逐行粗筛 ----
  // 25200 行，每行是一次候选。绝大多数行的置信度极低，
  // 所以先用硬编码的 score_threshold_(0.7) 快速砍掉，减少后面 NMS 的负担。
  for (int r = 0; r < output.rows; r++) {
    // 第 8 列是 objectness，YOLOv5 默认输出的是 logit，要过 sigmoid 才变成概率。
    double score = output.at<float>(r, 8);
    score = sigmoid(score);

    if (score < score_threshold_) continue;

    std::vector<cv::Point2f> armor_key_points;

    //颜色和类别独热向量
    // 9-12 列：颜色 4 类（顺序由训练时的 class 定义决定，通常 blue / red / grey / purple）
    // 13-21 列：编号 9 类（sentry / 1 / 2 / 3 / 4 / 5 / outpost / base / not_armor 之类）
    cv::Mat color_scores = output.row(r).colRange(9, 13);     //color
    cv::Mat classes_scores = output.row(r).colRange(13, 22);  //num
    cv::Point class_id, color_id;
    int _class_id, _color_id;
    double score_color, score_num;
    // minMaxLoc 同时对每行调一次，25200 行就是 50400 次函数调用。
    // 这两个分数取出来之后**没有被使用**（只是取 argmax），
    // 所以完全可以换成手写循环甚至向量化，能省下相当一部分后处理时间。
    cv::minMaxLoc(classes_scores, NULL, &score_num, NULL, &class_id);
    cv::minMaxLoc(color_scores, NULL, &score_color, NULL, &color_id);
    _class_id = class_id.x;
    _color_id = color_id.x;

    // ---- 角点还原 + 重排 ----
    // 网络给出 4 个点，存储顺序是「0,1 | 2,3 | 4,5 | 6,7」= p0, p1, p2, p3。
    // 这里按 0, 3, 2, 1 的顺序取，即把 p0,p3,p2,p1 排成新的 0,1,2,3。
    //
    // 为什么这样排：训练标注的 p0..p3 是逆时针（左上→左下→右下→右上），
    // 而 armor.hpp 要求的契约是顺时针（左上→右上→右下→左下）。
    // 逆序取一遍正好完成翻转。
    //
    // 这个顺序**必须和 armor.cpp 里 points[0..3] 的约定一致**，
    // 也要和 Solver 里 PnP 用的 3D 点顺序一致。任何一处改了都会导致位姿翻转。
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 0) / scale, output.at<float>(r, 1) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 6) / scale, output.at<float>(r, 7) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 4) / scale, output.at<float>(r, 5) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 2) / scale, output.at<float>(r, 3) / scale));

    // ---- 由 4 个角点算外接矩形 ----
    // NMS 需要矩形框，而网络只给角点，所以这里现算一个轴对齐的包围盒。
    // 注意：armor 是倾斜的时候，这个包围盒会明显大于真实装甲板，
    // NMS 的 IoU 会因此偏低——两块相邻装甲板可能都保留下来。
    // 这是用角点回归代替框回归的固有代价，靠后面的 Tracker 去筛。
    float min_x = armor_key_points[0].x;
    float max_x = armor_key_points[0].x;
    float min_y = armor_key_points[0].y;
    float max_y = armor_key_points[0].y;

    for (int i = 1; i < armor_key_points.size(); i++) {
      if (armor_key_points[i].x < min_x) min_x = armor_key_points[i].x;
      if (armor_key_points[i].x > max_x) max_x = armor_key_points[i].x;
      if (armor_key_points[i].y < min_y) min_y = armor_key_points[i].y;
      if (armor_key_points[i].y > max_y) max_y = armor_key_points[i].y;
    }

    cv::Rect rect(min_x, min_y, max_x - min_x, max_y - min_y);

    color_ids.emplace_back(_color_id);
    num_ids.emplace_back(_class_id);
    boxes.emplace_back(rect);
    confidences.emplace_back(score);
    armors_key_points.emplace_back(armor_key_points);
  }

  // ---- NMS 去重 ----
  // 注意第一个阈值参数传的还是 score_threshold_(0.7)，而不是 min_confidence_(0.8)。
  // 两个阈值分工不同：
  //   score_threshold_  = 0.7  硬编码在头文件里，NMS 之前粗筛，只为了快
  //   min_confidence_   = 0.8  从 yaml 读，在 check_name() 里精筛，只为了准
  // 调参时如果只改 yaml 里的 min_confidence，NMS 的门槛不会跟着变。
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    // 开了 ROI 就传 offset_（把 ROI 局部坐标还原成整图坐标），否则不传。
    // Armor 的构造函数内部会给每个点加上 offset。
    if (use_roi_) {
      armors.emplace_back(
        color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  // ---- 第二遍：业务过滤 + 角点精修 ----
  tmp_img_ = bgr_img;
  for (auto it = armors.begin(); it != armors.end();) {
    // 过滤 1：名字不是 not_armor，且置信度 > min_confidence_
    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

    // 过滤 2：尺寸和编号要自洽。小装甲板不可能是 1 号/基地，大装甲板不可能是
    // 2 号/哨兵/前哨站。这是用先验知识剔除「网络认错编号」的情况。
    if (!check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    // 使用传统方法二次矫正角点
    // Detector::detect(armor, img) 的签名是「原地修改」：它会在网络给出的框内
    // 找灯条，用几何规则反推出更精确的 4 个角点，直接写回 armor.points。
    // 神经网络回归的角点误差在 2~3 像素，传统法能到亚像素，
    // 对 PnP 解算的 yaw 精度有明显好处。
    if (use_traditional_) detector_.detect(*it, bgr_img);

    // 归一化中心点（0~1），给 Tracker 做「优先选靠近画面中心的目标」用。
    // 注意这里传的是**原图**，所以归一化是对整幅画面而言。
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  // debug 模式会弹窗、画框、打印文字。实机上必须关（debug_ = false），
  // 因为 cv::imshow 是阻塞的，而且会拖慢主循环。
  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

// ---------------------------------------------------------------------------
// check_name：置信度与有效性过滤
// ---------------------------------------------------------------------------
bool YOLOV5::check_name(const Armor & armor) const
{
  // not_armor 是一类专门的「背景类」，网络用它来表态「这不是装甲板」。
  // 有些队伍的训练集里没有这个类，那么这一行恒为 true。
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于神经网络的迭代
  // if (name_ok && !confidence_ok) save(armor);

  return name_ok && confidence_ok;
}

// ---------------------------------------------------------------------------
// check_type：尺寸与编号的一致性检查
//
// 先验知识表（RM 规则）：
//   小装甲板（small）：哨兵、1/2/3/4/5 号、前哨站  —— 但 1 号和基地只有大板
//   大装甲板（big）  ：3/4/5 号、基地
// 所以：
//   判成 small 但名字是 one 或 base  →  矛盾，丢弃
//   判成 big   但名字是 two/sentry/outpost → 矛盾，丢弃
// ---------------------------------------------------------------------------
bool YOLOV5::check_type(const Armor & armor) const
{
  auto name_ok = (armor.type == ArmorType::small)
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
                      armor.name != ArmorName::outpost);

  // 保存异常的图案，用于神经网络的迭代
  // if (!name_ok) save(armor);

  return name_ok;
}

// ---------------------------------------------------------------------------
// get_center_norm：把像素坐标转成 0~1 的归一化坐标
//
// 用归一化而不是像素坐标，是为了让「靠近画面中心」这个判断不依赖分辨率。
// （不过 Tracker 里还有一处写死了 1440×1080，那边才是真正的隐患）
// ---------------------------------------------------------------------------
cv::Point2f YOLOV5::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

// ---------------------------------------------------------------------------
// draw_detections：调试可视化
//
// 只在 debug_ = true 时调用。会：
//   1) 左上角画帧号
//   2) 每个装甲板画 4 个角点 + 一行文字「置信度 颜色 编号 尺寸」
//   3) 开 ROI 时把 ROI 矩形框出来
//   4) 缩小一半后 imshow
// ---------------------------------------------------------------------------
void YOLOV5::draw_detections(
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
  // 窗口名固定为 "detection"。detector_video_test 靠这个名字，改这里会一起失效。
  cv::imshow("detection", detection);
}

// ---------------------------------------------------------------------------
// save：把当前帧存成 jpg（用于收集难例、迭代数据集）
//
// 现在调用点全被注释掉了（见 check_name / check_type 里）。
// 一旦打开，每遇到一个「名字对但置信度低」的样本就写一张图，
// 文件名带时间戳和类别名，正好可以直接拿去标注。
// 这是自建数据集的低成本做法，缺点是只在 debug 时该开，否则会写爆硬盘。
// ---------------------------------------------------------------------------
void YOLOV5::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, tmp_img_);
}

// ---------------------------------------------------------------------------
// sigmoid：数值稳定版实现
//
// 直接写 1/(1+exp(-x)) 在 x 很负时 exp(-x) 会溢出成 inf，结果变成 0（虽然数值上对，
// 但会触发浮点异常标志）。这里按符号分支，保证 exp 的参数永远 ≤ 0。
// 这是 sigmoid 的标准写法，值得记住。
// ---------------------------------------------------------------------------
double YOLOV5::sigmoid(double x)
{
  if (x > 0)
    return 1.0 / (1.0 + exp(-x));
  else
    return exp(x) / (1.0 + exp(x));
}

// ---------------------------------------------------------------------------
// postprocess：parse 的别名，给 MultiThreadDetector 用
//
// 多线程版本把「预处理 + 推理」放在生产者线程，「解码 + NMS」放在消费者线程，
// 所以需要把 parse 单独暴露出来。逻辑完全一样，只是多一层入口。
// ---------------------------------------------------------------------------
std::list<Armor> YOLOV5::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
