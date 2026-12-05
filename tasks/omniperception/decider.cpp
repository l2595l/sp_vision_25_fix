// ============================================================================
// decider.cpp —— 哨兵的全向感知决策器
//
// 哨兵和步兵最大的区别：它有 3~4 路相机（主相机朝前、后相机朝后、两侧 USB 广角），
// 而云台只有一套。所以需要一个「这一帧该看哪路、看到目标后该转到哪」的决策层。
//
// 这个类的职责就是这件事，它有三个入口，对应三种运行形态：
//
//   decide(yolo, gimbal_pos, usbcam1, usbcam2, back_camera)   三路轮询（sentry.cpp）
//   decide(yolo, gimbal_pos, back_camera)                     只用后相机（sentry_bp.cpp）
//   decide(detection_queue)                                   外部已并行检测完（perceptron 版）
//
// ★ 它输出的不是「目标的世界坐标」，而是**「云台还需要转多少度」**（delta_angle）。
//   这是哨兵特有的设计：感知层只负责「告诉我往哪转能看到敌人」，跟踪和弹道
//   仍然交给主链路（Tracker + Aimer）。所以 Decider 和 Tracker 是并列的两条路，
//   不是串行的两段。
// ============================================================================

#include "decider.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <algorithm>
#include <opencv2/opencv.hpp>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace omniperception
{
// ---------------------------------------------------------------------------
// 构造：读相机参数与敌人颜色
//
// 注意这里读了 image_width/image_height/fov_h/fov_v 和 new_fov_h/new_fov_v
// 两套 FOV。前两个大概是原始相机的视场，后两个是「裁剪后」的等效视场
// （因为检测时可能开了 ROI）。实际计算里用的是 new_ 那套。
// ---------------------------------------------------------------------------
Decider::Decider(const std::string & config_path) : detector_(config_path), count_(0)
{
  auto yaml = YAML::LoadFile(config_path);
  img_width_ = yaml["image_width"].as<double>();
  img_height_ = yaml["image_height"].as<double>();
  fov_h_ = yaml["fov_h"].as<double>();
  fov_v_ = yaml["fov_v"].as<double>();
  new_fov_h_ = yaml["new_fov_h"].as<double>();
  new_fov_v_ = yaml["new_fov_v"].as<double>();
  // enemy_color 只可能是 red/blue 两种，其他值一律当 blue。
  // 这个兜底有点危险：如果配置写错（比如 "Red" 大写），会静默变成 blue，
  // 表现为「只锁定队友」。改这个参数时务必确认大小写。
  enemy_color_ =
    (yaml["enemy_color"].as<std::string>() == "red") ? auto_aim::Color::red : auto_aim::Color::blue;
  mode_ = yaml["mode"].as<double>();
}

// ---------------------------------------------------------------------------
// decide（五参数版）：三路相机轮询
//
// count_ 是一个 0/1/2 的轮转游标，每帧 +1：
//   0 → usbcam1（左侧）
//   1 → usbcam2（右侧）
//   2 → back_camera（后方，主相机配置）
//
// 为什么轮询而不是并行：这一版（sentry.cpp）是单线程的，一路一路看就行。
// 代价是「每路 3 帧才轮到一次」，实际每路只有 ~43fps；如果要并行看，
// 用 sentry_multithread.cpp + perceptron 那条路。
//
// 注意 `cams[count_]` 在 count_==2 时会越界（数组只有两个元素），
// 但上面的 if 分支已经把它导到 back_camera，所以实际安全。
// 这种「靠调用顺序保证安全」的写法很脆弱——如果有人改了 count_ 的取值范围
// 而忘了同步改这里的 if，就会读到栈上的野指针。
// ---------------------------------------------------------------------------
io::Command Decider::decide(
  auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & usbcam1,
  io::USBCamera & usbcam2, io::Camera & back_camera)
{
  Eigen::Vector2d delta_angle;
  io::USBCamera * cams[] = {&usbcam1, &usbcam2};

  cv::Mat usb_img;
  std::chrono::steady_clock::time_point timestamp;
  // 范围检查：count_ 只能是 0/1/2。抛出而不是钳制，说明作者认为
  // 「越界说明逻辑已经错了，不该继续跑」——这个态度是对的。
  if (count_ < 0 || count_ > 2) {
    throw std::runtime_error("count_ out of valid range [0,2]");
  }
  if (count_ == 2) {
    back_camera.read(usb_img, timestamp);
  } else {
    cams[count_]->read(usb_img, timestamp);
  }
  // 注意每路都用同一个 yolo 对象。YOLO 内部有一个 InferRequest（yolo11 优化过），
  // 单线程轮询所以不会冲突；如果改成多线程，必须每线程一个 YOLO 实例。
  auto armors = yolo.detect(usb_img);
  // armor_filter 返回的是「过滤后是否为空」，命名有点反直觉（叫 empty 但返回 bool）。
  auto empty = armor_filter(armors);

  if (!empty) {
    if (count_ == 2) {
      delta_angle = this->delta_angle(armors, "back");
    } else {
      // 用 device_name 当键，靠字符串匹配 "left"/"right" 选公式。
      // 也就是说相机设备名里必须含这两个词，否则会落到 else 分支（当成 back 处理）。
      delta_angle = this->delta_angle(armors, cams[count_]->device_name);
    }

    tools::logger()->debug(
      "[{} camera] delta yaw:{:.2f},target pitch:{:.2f},armor number:{},armor name:{}",
      (count_ == 2 ? "back" : cams[count_]->device_name), delta_angle[0], delta_angle[1],
      armors.size(), auto_aim::ARMOR_NAMES[armors.front().name]);

    // 游标推进，三路轮转
    count_ = (count_ + 1) % 3;

    // ★ 输出的 yaw 是「云台当前 yaw + delta」，不是绝对值。
    //   注意 delta_angle 是**角度制**，所以除以 57.3 转弧度再相加。
    //   pitch 则是「纯 delta」——因为哨兵的 pitch 基准由后相机安装位置决定，
    //   不能直接加到当前 pitch 上（那会越转越高）。
    //   这个不对称是刻意的，但很容易看漏。
    return io::Command{
      true, false, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3),
      tools::limit_rad(delta_angle[1] / 57.3)};
  }

  count_ = (count_ + 1) % 3;
  // 如果没有找到目标，返回默认命令
  // control=false 会让下位机保持当前行为，不会因为「这一帧没看到」就丢控制权。
  return io::Command{false, false, 0, 0};
}

// ---------------------------------------------------------------------------
// decide（四参数版）：只用后相机（sentry_bp.cpp 用的那个）
//
// 逻辑和上面完全一样，只是没有轮询、没有 USB 相机。
// 注意参数名拼成了 back_cammera（多一个 m），是小笔误。
// ---------------------------------------------------------------------------
io::Command Decider::decide(
  auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::Camera & back_cammera)
{
  cv::Mat img;
  std::chrono::steady_clock::time_point timestamp;
  back_cammera.read(img, timestamp);
  auto armors = yolo.detect(img);
  auto empty = armor_filter(armors);

  if (!empty) {
    auto delta_angle = this->delta_angle(armors, "back");
    tools::logger()->debug(
      "[back camera] delta yaw:{:.2f},target pitch:{:.2f},armor number:{},armor name:{}",
      delta_angle[0], delta_angle[1], armors.size(), auto_aim::ARMOR_NAMES[armors.front().name]);

    return io::Command{
      true, false, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3),
      tools::limit_rad(delta_angle[1] / 57.3)};
  }

  return io::Command{false, false, 0, 0};
}

// ---------------------------------------------------------------------------
// decide（检测结果队列版）：给 perceptron（并行感知）用
//
// 这一版不再自己抓图、不调用 yolo，而是接收「别人已经检测好的结果列表」。
// 列表已经被 Decider::sort() 排过序，所以 front() 就是优先级最高的那一路。
// ---------------------------------------------------------------------------
io::Command Decider::decide(const std::vector<DetectionResult> & detection_queue)
{
  if (detection_queue.empty()) {
    return io::Command{false, false, 0, 0};
  }

  DetectionResult dr = detection_queue.front();
  if (dr.armors.empty()) return io::Command{false, false, 0, 0};
  tools::logger()->info(
    "omniperceptron find {},delta yaw is {:.4f}", auto_aim::ARMOR_NAMES[dr.armors.front().name],
    dr.delta_yaw * 57.3);

  // 注意这里**直接**返回 dr.delta_yaw（已经是弧度），没有再加 gimbal_pos[0]。
  // 和前两个重载不一样——因为 perceptron 那边算 delta 时已经把云台角算进去了。
  // 三个重载的语义不完全统一，改的时候要逐个确认。
  return io::Command{true, false, dr.delta_yaw, dr.delta_pitch};
};

// ---------------------------------------------------------------------------
// delta_angle：像素坐标 → 「云台还需要转多少度」
//
// 输入是检测到的装甲板（取 front()，即最优先那个），按相机名选公式：
//
//   "left"  ：62 + fov/2 - norm.x * fov
//             62 是左侧 USB 相机**相对车体正方向的安装角**（左前 62°）
//             norm.x ∈ [0,1]，从左到右；所以图像最左侧对应 62+fov/2 度，
//             最右侧对应 62-fov/2 度。合理。
//   "right" ：-62 + ...，镜像
//   其他    ：170 + 54.2/2 - norm.x * 54.2，即「后方偏 170°，视场 54.2°」
//
// ⚠️ 三处硬伤：
//   1) 62、170、54.2、44.5 全是**字面量**，没有走配置。换车、换相机支架就要改代码。
//      而配置里明明有 new_fov_h_/new_fov_v_，back 分支却不用它们——
//      说明后相机的视场是单独量的，和 USB 相机不同。
//   2) pitch 的符号：norm.y 从上到下增大，算出来是 `norm.y*fov - fov/2`，
//      图像上方 → 负值。也就是「目标在画面上方 → 云台需要低头（负 pitch）」。
//      这个方向和云台的 pitch 轴定义强相关，换云台要重新验证。
//   3) 完全没有考虑**滚转角**（roll）。哨兵底盘在转，相机随车体倾斜时，
//      纯用 norm.x/norm.y 的线性映射会有 cos(roll) 量级的误差。
//      这也是为什么这个方案只做「粗指引」，精瞄还是靠主链路的 PnP。
// ---------------------------------------------------------------------------
Eigen::Vector2d Decider::delta_angle(
  const std::list<auto_aim::Armor> & armors, const std::string & camera)
{
  Eigen::Vector2d delta_angle;
  if (camera == "left") {
    // 62 后面没有度数符号，但根据除以 57.3 的用法可以确定这里是**角度制**
    delta_angle[0] = 62 + (new_fov_h_ / 2) - armors.front().center_norm.x * new_fov_h_;
    delta_angle[1] = armors.front().center_norm.y * new_fov_v_ - new_fov_v_ / 2;
    return delta_angle;
  }

  else if (camera == "right") {
    delta_angle[0] = -62 + (new_fov_h_ / 2) - armors.front().center_norm.x * new_fov_h_;
    delta_angle[1] = armors.front().center_norm.y * new_fov_v_ - new_fov_v_ / 2;
    return delta_angle;
  }

  else {
    // 后相机：170° 安装角，视场 54.2°×44.5°（硬编码，不走配置）
    delta_angle[0] = 170 + (54.2 / 2) - armors.front().center_norm.x * 54.2;
    delta_angle[1] = armors.front().center_norm.y * 44.5 - 44.5 / 2;
    return delta_angle;
  }
}

// ---------------------------------------------------------------------------
// armor_filter：去掉「不该打」的装甲板
//
// 返回**是否为空**（不是「是否通过」），所以调用方写 `if (!empty)` 才是「有目标」。
// 命名容易读反。
//
// 四道过滤：
//   1) 颜色不是敌方 → 丢（这是最关键的一条，配错 enemy_color 就只锁队友）
//   2) 5 号 → 丢（25 赛季规则取消了这个兵种）
//   3) 工程（two）→ 注释掉了，说明现在会打工程
//   4) 前哨站（outpost）→ 丢
//   5) 刚复活的无敌装甲板 → 丢（名单由 get_invincible_armor 从裁判系统同步）
// ---------------------------------------------------------------------------
bool Decider::armor_filter(std::list<auto_aim::Armor> & armors)
{
  if (armors.empty()) return true;
  // 过滤非敌方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });

  // 25赛季没有5号装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::five; });
  // 不打工程
  // armors.remove_if([&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::two; });
  // 不打前哨站
  armors.remove_if(
    [&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::outpost; });

  // 过滤掉刚复活无敌的装甲板
  armors.remove_if([&](const auto_aim::Armor & a) {
    return std::find(invincible_armor_.begin(), invincible_armor_.end(), a.name) !=
           invincible_armor_.end();
  });

  return armors.empty();
}

// ---------------------------------------------------------------------------
// set_priority：按模式给每个装甲板打优先级
//
// 两张表（mode1/mode2，见 decider.hpp）各自**完整覆盖了全部 9 个 ArmorName**，
// 所以 `at()` 不会抛 out_of_range——这点我确认过，不是隐患。
// 用 at() 而不是 operator[] 仍然是对的：万一以后枚举加了新成员而表没同步，
// 会立刻抛异常暴露问题，而不是静默给一个 0 优先级。
//
// mode1 / mode2 的差别是「优先打谁」：
//   mode1：3/4 号步兵最优先，工程（two）排第四
//   mode2：工程（two）最优先，其余步兵并列第二
// 对应「先清步兵」和「先打工程」两种战术。
// ---------------------------------------------------------------------------
void Decider::set_priority(std::list<auto_aim::Armor> & armors)
{
  if (armors.empty()) return;

  const PriorityMap & priority_map = (mode_ == MODE_ONE) ? mode1 : mode2;

  if (!armors.empty()) {
    for (auto & armor : armors) {
      armor.priority = priority_map.at(armor.name);
    }
  }
}

// ---------------------------------------------------------------------------
// sort：给「多路检测结果」排序
//
// 两级排序：
//   1) 每个 DetectionResult 内部，按装甲板优先级排 → 决定「这路看谁」
//   2) 结果之间，按各自 front() 的优先级排 → 决定「先看哪一路」
//
// ★★ 这里有一个**真实的崩溃点** ★★
//
//   第一级 for 循环里，armor_filter(dr.armors) 可能把某一路的 armors **清空**
//   （比如那一路只看到了队友）。
//   然后第二级 std::sort 的比较函数直接访问 `a.armors.front().priority`——
//   对空 list 调 front() 是**未定义行为**，实际表现是读到野指针或直接段错误。
//
//   代码在 for 循环里没有检查 dr.armors.empty()，在比较函数里也没有。
//   只要有一路什么都没看到，这里就有概率崩。
//
//   修法：排序前先 `erase-remove` 掉 armors 为空的 DetectionResult，或者
//   在比较函数里先判空（返回 false）。前者更干净。
// ---------------------------------------------------------------------------
void Decider::sort(std::vector<DetectionResult> & detection_queue)
{
  if (detection_queue.empty()) return;

  // 对每个 DetectionResult 调用 armor_filter 和 set_priority
  for (auto & dr : detection_queue) {
    armor_filter(dr.armors);
    set_priority(dr.armors);

    // 对每个 DetectionResult 中的 armors 进行排序
    // list::sort 是稳定排序，相同优先级保持原顺序（即检测输出的顺序）
    dr.armors.sort(
      [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });
  }

  // 根据优先级对 DetectionResult 进行排序
  // 【已修复】原来直接 std::sort，比较函数里访问 a.armors.front().priority。
  // 而上面 armor_filter 可能把某一路清空（那一路只看到队友/什么都没看到），
  // 对空 list 调 front() 是未定义行为 —— 四路相机里有一路对着墙是常态，
  // 所以这是真实存在的崩溃点。
  // 修法：排序前先剔除空的那几路（同时它们本来也没有任何决策价值）。
  detection_queue.erase(
    std::remove_if(
      detection_queue.begin(), detection_queue.end(),
      [](const DetectionResult & dr) { return dr.armors.empty(); }),
    detection_queue.end());

  std::sort(
    detection_queue.begin(), detection_queue.end(),
    [](const DetectionResult & a, const DetectionResult & b) {
      return a.armors.front().priority < b.armors.front().priority;
    });
}

// ---------------------------------------------------------------------------
// get_target_info：给导航/通信用的目标信息包
//
// 返回 [x, y, 1, name+1]：
//   x,y    —— *在云台坐标系下*的装甲板位置（不是世界坐标！）
//   1      —— 大概是「有效标志」占位
//   name+1 —— 装甲板编号，+1 是为了避免 0（0 在协议里表示「无目标」）
//
// 用 xyz_in_gimbal 而不是 xyz_in_world，因为下游（导航）只关心「相对车体在哪」。
// ---------------------------------------------------------------------------
Eigen::Vector4d Decider::get_target_info(
  const std::list<auto_aim::Armor> & armors, const std::list<auto_aim::Target> & targets)
{
  if (armors.empty() || targets.empty()) return Eigen::Vector4d::Zero();

  auto target = targets.front();

  for (const auto & armor : armors) {
    if (armor.name == target.name) {
      return Eigen::Vector4d{
        armor.xyz_in_gimbal[0], armor.xyz_in_gimbal[1], 1,
        static_cast<double>(armor.name) + 1};  //避免歧义+1(详见通信协议)
    }
  }

  // 没匹配上（Tracker 的目标和当前帧的检测对不上）返回全零
  return Eigen::Vector4d::Zero();
}

// ---------------------------------------------------------------------------
// get_invincible_armor：同步「无敌装甲板」名单
//
// 裁判系统会告诉视觉「哪几个敌人刚复活处于无敌」，数据通过 ROS2 传进来。
// 注意传入的是 int8_t，协议里编号从 1 开始，所以这里减 1。
//
// ⚠️ 没有范围检查：如果 id 是 0 或 10，`ArmorName(id-1)` 会得到 -1 或 9，
//    超出枚举范围——强转成枚举不报错，但后续用作数组下标（ARMOR_NAMES[...]）
//    就会越界。get_auto_aim_target 那边做了检查，这里没做，两者不一致。
// ---------------------------------------------------------------------------
void Decider::get_invincible_armor(const std::vector<int8_t> & invincible_enemy_ids)
{
  invincible_armor_.clear();

  if (invincible_enemy_ids.empty()) return;

  for (const auto & id : invincible_enemy_ids) {
    tools::logger()->info("invincible armor id: {}", id);
    invincible_armor_.push_back(auto_aim::ArmorName(id - 1));
  }
}

// ---------------------------------------------------------------------------
// get_auto_aim_target：导航指定「打谁」
//
// 这是反过来的控制流：导航（或操作手）通过 ROS2 指定一个目标编号，
// 视觉就只保留这个编号的装甲板。
//
// 和上面的 get_invincible_armor 相比，这里做了完整的范围检查（<=0 或 >size 就跳过），
// 是个正面例子。两处风格不一致，说明是两个时期写的。
// ---------------------------------------------------------------------------
void Decider::get_auto_aim_target(
  std::list<auto_aim::Armor> & armors, const std::vector<int8_t> & auto_aim_target)
{
  if (auto_aim_target.empty()) return;

  std::vector<auto_aim::ArmorName> auto_aim_targets;

  for (const auto & target : auto_aim_target) {
    if (target <= 0 || static_cast<size_t>(target) > auto_aim::ARMOR_NAMES.size()) {
      tools::logger()->warn("Received invalid auto_aim target value: {}", int(target));
      continue;
    }
    auto_aim_targets.push_back(static_cast<auto_aim::ArmorName>(target - 1));
    tools::logger()->info("nav send auto_aim target is {}", auto_aim::ARMOR_NAMES[target - 1]);
  }

  if (auto_aim_targets.empty()) return;

  // 只保留名单里的，其余全删
  armors.remove_if([&](const auto_aim::Armor & a) {
    return std::find(auto_aim_targets.begin(), auto_aim_targets.end(), a.name) ==
           auto_aim_targets.end();
  });
}

}  // namespace omniperception
