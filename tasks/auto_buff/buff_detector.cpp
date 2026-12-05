// ============================================================================
// buff_detector.cpp —— 能量机关检测实现
//
// 完整链路：YOLO 出扇叶关键点 → 由关键点反推圆心 → 组装成 5 槽位圆盘
//
// 最值得看的是 get_r_center()：它没有用「拟合圆」这种正规做法，
// 而是「先用关键点方向猜一个位置，再用二值图轮廓去修正」。
// 理解这个思路，才能明白为什么代码里有那么多魔法系数（1.4、0.8、/3）。
// ============================================================================

#include "buff_detector.hpp"

#include "tools/logger.hpp"

namespace auto_buff
{
Buff_Detector::Buff_Detector(const std::string & config) : status_(LOSE), lose_(0), MODE_(config) {}

// ---------------------------------------------------------------------------
// handle_img：二值化 + 膨胀
//
// 这套参数（阈值 100、5×5 矩形核）是针对「能量机关发光条」调的：
// 灯条是全场最亮的东西，固定阈值 100 就能分离；膨胀是为了把断开的
// 灯条连成一片，方便 findContours 拿到完整轮廓。
//
// 注意阈值写死，没有走配置。换场地/换曝光就要重调，这也是打符容易翻车的原因之一。
// ---------------------------------------------------------------------------
void Buff_Detector::handle_img(const cv::Mat & bgr_img, cv::Mat & dilated_img)
{
  // 彩色图转灰度图
  cv::Mat gray_img;
  cv::cvtColor(bgr_img, gray_img, cv::COLOR_BGR2GRAY);  // 彩色图转灰度图
  // cv::imshow("gray", gray_img);  // 调试用

  // 进行二值化           :把高于100变成255，低于100变成0
  cv::Mat binary_img;
  cv::threshold(gray_img, binary_img, 100, 255, cv::THRESH_BINARY);
  // cv::imshow("binary", binary_img);  // 调试用

  // 膨胀
  // 单次迭代（最后一个参数 1），核 5×5，膨胀后每个亮区向外扩 2 像素。
  // 扩太多会让相邻扇叶粘在一起，扩太少会让灯条断开——5 是折中值。
  cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));  // 使用矩形核
  cv::dilate(binary_img, dilated_img, kernel, cv::Point(-1, -1), 1);
  // cv::imshow("Dilated Image", dilated_img);  // 调试用
}

// ---------------------------------------------------------------------------
// ★ get_r_center：由扇叶反推旋转中心（两段式）
//
// 第一段：用关键点的方向「猜」一个大概位置
//   points[4] 和 points[5] 是扇叶的内/外侧参考点，(5 - 4) 这个向量
//   指向圆盘外侧。把它乘 1.4 再加回 point5，就沿这个方向往外推了一段，
//   大概落在圆心附近。多个扇叶各自猜一次，取平均。
//
//   1.4 这个系数是手调的（旁边就写着 TODO）。它的物理意义大概对应
//   「扇叶半径 / 扇叶自身长度」，但显然没有精确测量。
//
// 第二段：用二值图的轮廓去修正
//   以猜出来的点为中心画一个圆 mask（半径 = 扇叶中心到 point2 距离 × 0.8），
//   在这个范围内找轮廓，用「长宽比 + 离猜测点的距离」综合打分，取最优的那个。
//   打分公式是：ratio = 长宽比 + 距离/(半径/3)，越小越好。
//   直觉上是「又方又靠近猜测点」的轮廓最可能是圆盘中心的结构。
//
// 这是本文件里最不"算法"、最靠经验的函数。它没有拟合圆、没有最小二乘，
// 全靠「猜 + 就近找」。好处是快、对噪声鲁棒；坏处是换场地/换视角就可能崩。
// ---------------------------------------------------------------------------
cv::Point2f Buff_Detector::get_r_center(std::vector<FanBlade> & fanblades, cv::Mat & bgr_img)
{
  /// error

  if (fanblades.empty()) {
    tools::logger()->debug("[Buff_Detector] 无法计算r_center!");
    return {0, 0};
  }

  /// 算出大概位置

  cv::Point2f r_center_t = {0, 0};
  for (auto & fanblade : fanblades) {
    // point5 是扇叶内侧点，point6 是外侧点（注意索引从 0 开始，
    // 所以 points[4] 对应注释里说的 point5，points[5] 对应 point6）
    auto point5 = fanblade.points[4];  // point5是扇叶的中心
    auto point6 = fanblade.points[5];
    // 沿「内侧 → 外侧」方向外推 1.4 倍：point5 + (point6-point5)*1.4
    // 也就是从内侧点出发，越过外侧点再走 0.4 倍，落在圆心附近。
    r_center_t += (point6 - point5) * 1.4 + point5;  // TODO
    // r_center_t += 4.7 * point - (4.7 - 1) * fanblade.center;
    // ↑ 注释掉的旧版本：用 4.7 倍的权重。系数从 4.7 改到 1.4，
    //   说明这组参数反复调过，且没有理论依据。
  }
  r_center_t /= float(fanblades.size());

  /// 处理图片,mask选出大概范围

  cv::Mat dilated_img;
  handle_img(bgr_img, dilated_img);
  // 半径用「扇叶中心到 points[2] 的距离 × 0.8」。
  // points[2] 是四角的第三个（右下），所以这个距离大致是扇叶半宽，
  // 乘 0.8 是为了让 mask 略小于扇叶，避免把扇叶本身算进中心结构。
  double radius = cv::norm(fanblades[0].points[2] - fanblades[0].center) * 0.8;
  cv::Mat mask = cv::Mat::zeros(dilated_img.size(), CV_8U);  // mask
  circle(mask, r_center_t, radius, cv::Scalar(255), -1);
  bitwise_and(dilated_img, mask, dilated_img);               // 将遮罩应用于二值化图像
  // 注意这行是**无条件执行**的调试绘制：即使在比赛配置下，
  // 也会在每帧上画一个青色点（半径 5）。开销很小（一次画圆），
  // 但它修改了传入的 bgr_img——如果调用方之后还要用这张图做别的，
  // 会看到一个多余的点。属于「调试代码忘了加 #if」这一类。
  tools::draw_point(bgr_img, r_center_t, {255, 255, 0}, 5);  // 调试用
  // cv::imshow("Dilated Image", dilated_img);                // 调试用

  /// 获取轮廓点,矩阵框筛选  TODO

  std::vector<std::vector<cv::Point>> contours;
  auto r_center = r_center_t;
  cv::findContours(
    dilated_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);  // external找外部区域
  double ratio_1 = INF;
  for (auto & it : contours) {
    auto rotated_rect = cv::minAreaRect(it);
    // 长宽比：始终 ≥ 1（大的除以小的）。
    // 圆盘的轮廓接近正方形（比≈1），扇叶的轮廓是细长的（比>>1）。
    // 所以「比越小越可能是圆盘中心的结构」。
    double ratio = rotated_rect.size.height > rotated_rect.size.width
                     ? rotated_rect.size.height / rotated_rect.size.width
                     : rotated_rect.size.width / rotated_rect.size.height;
    // 再加上「离猜测点越远扣越多分」。
    // 除以 radius/3 是把距离归一化到「半径的三分之一」这个尺度上。
    // 这样长宽比（量级 1~10）和距离项（量级 0~3）大致在同一量级，
    // 不会让某一项完全主导——是个粗糙但有效的加权。
    ratio += cv::norm(rotated_rect.center - r_center_t) / (radius / 3);
    if (ratio < ratio_1) {
      ratio_1 = ratio;
      r_center = rotated_rect.center;
    }
  }
  // 如果一个轮廓都没找到（mask 区域内全黑），就返回第一段的猜测值。
  // 这也解释了为什么第一段必须有——它同时充当兜底。
  return r_center;
};

// ---------------------------------------------------------------------------
// handle_lose：丢失计数与状态迁移
//
// ★★★ 这里有一个逻辑错误：LOSE 状态永远不可达 ★★★
//
//   lose_++;
//   if (lose_ >= LOSE_MAX) {
//     status_ = LOSE;
//     last_powerrune_ = std::nullopt;
//   }
//   status_ = TEM_LOSE;        // ← 无条件执行，把上面的 LOSE 覆盖掉了
//
// 应该是 else 分支：
//   if (lose_ >= LOSE_MAX) { status_ = LOSE; last_powerrune_ = nullopt; }
//   else { status_ = TEM_LOSE; }
//
// 影响：status_ 永远是 TEM_LOSE，从来没有 LOSE。
// 但 last_powerrune_ 确实被清空了（那行在覆盖之前执行），
// 所以「彻底丢失后重新捕获」的行为是对的——只是状态字段本身没意义。
// 目前 status_ 也没被任何人读（grep 只有赋值），所以这个 bug 目前**无害**。
// 但如果哪天有人靠 status_ 做决策（比如 LOSE 时清空预测器），就会踩坑。
// ---------------------------------------------------------------------------
void Buff_Detector::handle_lose()
{
  lose_++;
  // 【已修复】原来是两句顺序执行，`status_ = TEM_LOSE` 无条件覆盖了 LOSE，
  // 导致 LOSE 状态永远不可达（status_ 目前没人读，所以之前无害，
  // 但一旦有人按 status_ 做决策就会踩坑）。改成互斥分支。
  if (lose_ >= LOSE_MAX) {
    status_ = LOSE;
    last_powerrune_ = std::nullopt;
  } else {
    status_ = TEM_LOSE;
  }
}

// ---------------------------------------------------------------------------
// detect_24：多候选版（小符）
//
// 和下面的 detect() 相比，唯一的差别是第一行用的检测函数：
//   detect_24  →  get_multicandidateboxes()，返回多个扇叶
//   detect     →  get_onecandidatebox()，只返回 1 个
// 其余 30 行**逐字相同**。
//
// 这是明显的复制粘贴：两个函数完全可以合并成一个
// （传一个 bool 决定用哪个检测函数），或者让 detect() 直接调 detect_24()
// 再截取第一个。
// ---------------------------------------------------------------------------
std::optional<PowerRune> Buff_Detector::detect_24(cv::Mat & bgr_img)
{
  /// onnx 模型检测

  std::vector<YOLO11_BUFF::Object> results = MODE_.get_multicandidateboxes(bgr_img);

  /// 处理未获得的情况

  if (results.empty()) {
    handle_lose();
    return std::nullopt;
  }

  /// results转扇叶FanBlade

  // 注意这里传的 center 是 result.kpt[4] —— 也就是「内侧参考点」当成扇叶中心。
  // 这不是真正的几何中心，而是网络输出的第 5 个关键点。
  // 好在后续算 angle 用的是 keypoints_center，所以只要前后一致就行。
  std::vector<FanBlade> fanblades;
  for (auto & result : results) fanblades.emplace_back(FanBlade(result.kpt, result.kpt[4], _light));

  /// 生成PowerRune
  // 注意这里**传的是引用**，PowerRune 构造会就地修改 fanblades 的顺序。
  // 之后代码没有再用 fanblades，所以安全。
  auto r_center = get_r_center(fanblades, bgr_img);
  PowerRune powerrune(fanblades, r_center, last_powerrune_);

  /// handle error
  if (powerrune.is_unsolve()) {
    handle_lose();
    return std::nullopt;
  }

  // 成功：重置计数、记录本帧、返回
  status_ = TRACK;
  lose_ = 0;
  // 这里绕了一圈：先造一个空 optional，再 emplace，再赋给 last_powerrune_，再返回。
  // 可以直接写成 `last_powerrune_ = powerrune; return last_powerrune_;`
  // 或者 `return last_powerrune_ = powerrune;`。现在的写法多了一次拷贝。
  std::optional<PowerRune> P;
  P.emplace(powerrune);
  last_powerrune_ = P;
  return P;
}

// ---------------------------------------------------------------------------
// detect：单候选版（大符）
//
// 见 detect_24 的说明：和它唯一的差别是第一行。
// 注意 results[0] 之后直接取第一个，没有比较置信度——依赖
// get_onecandidatebox() 内部已经排好序（取置信度最高的）。
// ---------------------------------------------------------------------------
std::optional<PowerRune> Buff_Detector::detect(cv::Mat & bgr_img)
{
  /// onnx 模型检测

  std::vector<YOLO11_BUFF::Object> results = MODE_.get_onecandidatebox(bgr_img);

  /// 处理未获得的情况

  if (results.empty()) {
    handle_lose();
    return std::nullopt;
  }

  /// results转扇叶FanBlade

  std::vector<FanBlade> fanblades;
  auto result = results[0];
  fanblades.emplace_back(FanBlade(result.kpt, result.kpt[4], _light));

  /// 生成PowerRune
  auto r_center = get_r_center(fanblades, bgr_img);
  PowerRune powerrune(fanblades, r_center, last_powerrune_);

  /// handle error
  if (powerrune.is_unsolve()) {
    handle_lose();
    return std::nullopt;
  }

  status_ = TRACK;
  lose_ = 0;
  std::optional<PowerRune> P;
  P.emplace(powerrune);
  last_powerrune_ = P;
  return P;
}

// ---------------------------------------------------------------------------
// detect_debug：调试专用
//
// 三个特点和正式版不同：
//   1) 不更新任何状态（status_/lose_/last_powerrune_ 都不碰），可以反复调
//   2) 传 last_powerrune 为 nullopt —— 意味着 target 判定只能走「只有一个扇叶」
//      那条分支，多扇叶时会直接 unsolvable
//   3) 用 v 做筛选：只保留「(扇叶中心 - 圆心) 的方向与 v 接近」的那一个
//
// 第 3 点的判据 `cv::norm((center - r_center) - v) < 10` 有点绕：
// 它比较的不是「方向」，而是「向量差的模」——即两个向量的差小于 10 像素。
// 这要求 v 的**长度也接近** (center - r_center) 的长度，否则即使方向一致
// 也会因为长度差太大而被淘汰。所以 v 大概是从别处算出来的同尺度向量
// （比如上一帧的这个差向量）。
// ---------------------------------------------------------------------------
std::optional<PowerRune> Buff_Detector::detect_debug(cv::Mat & bgr_img, cv::Point2f v)
{
  /// onnx 模型检测

  std::vector<YOLO11_BUFF::Object> results = MODE_.get_multicandidateboxes(bgr_img);

  /// 处理未获得的情况

  if (results.empty()) return std::nullopt;

  /// results转扇叶FanBlade

  std::vector<FanBlade> fanblades_t;
  for (auto & result : results)
    fanblades_t.emplace_back(FanBlade(result.kpt, result.kpt[4], _light));

  /// 计算r_center,筛选fanblade
  auto r_center = get_r_center(fanblades_t, bgr_img);
  std::vector<FanBlade> fanblades;
  for (auto & fanblade : fanblades_t) {
    // 只收第一个满足条件的（break），所以即使有多个匹配也只会有一个扇叶
    if (cv::norm((fanblade.center - r_center) - v) < 10 || results.size() == 1) {
      fanblades.emplace_back(fanblade);
      break;
    }
  }
  if (fanblades.empty()) return std::nullopt;
  // 注意 last_powerrune 传的是 nullopt：不参与跨帧的 target 判定。
  // 所以单扇叶情况会走「只有一个就是 target」那条最简分支。
  PowerRune powerrune(fanblades, r_center, std::nullopt);

  std::optional<PowerRune> P;
  P.emplace(powerrune);
  return P;
}

}  // namespace auto_buff
