// ============================================================================
// buff_type.cpp —— 能量机关「组装」逻辑
//
// 这个文件只做一件事，但这件事是整个打符模块的核心：
//   「把这一帧检测到的 1~5 个扇叶，组织成一个结构完整的 5 槽位圆盘」
//
// 三个步骤（都在 PowerRune 构造函数里）：
//   1) 确定哪个扇叶是 target（三种情况分别处理）
//   2) 算每个扇叶相对 target 的角度
//   3) 把扇叶按角度排进 5 个固定槽位（0°, 72°, 144°, 216°, 288°），空槽补 _unlight
//
// 完成之后，下游（buff_predict）才有东西可算：
// 它需要知道「5 个位置里哪些亮着、target 在哪、旋转相位是多少」。
// ============================================================================

#include "buff_type.hpp"

#include <algorithm>

#include "tools/logger.hpp"
namespace auto_buff
{
// 从关键点构造扇叶。注意只设了 center 和 type，points 是整份拷贝。
// angle/width/height 保持未初始化——它们由 PowerRune 构造函数统一计算，
// 在那之前读它们就是读垃圾值。
FanBlade::FanBlade(
  const std::vector<cv::Point2f> & kpt, cv::Point2f keypoints_center, FanBlade_type t)
: center(keypoints_center), type(t)
{
  points.insert(points.end(), kpt.begin(), kpt.end());
}

// 「空槽位」构造：理论上只应该传 _unlight。
//
// ⚠️ 传别的类型会**直接 exit(-1)** 杀掉进程。
//    用 exit 而不是 throw，意味着这个错误无法被捕获、无法打日志栈，
//    现场表现就是「程序突然消失，退出码 255」。
//    这是本模块唯一一处这么粗暴的错误处理（全项目另一处是 Gimbal 打开串口失败）。
//
//    实际调用点只有 PowerRune 里造占位槽那一处，传的确实是 _unlight，
//    所以不会触发。但这个设计本身很危险——它把一个「编译期就应该挡住」的
//    错误（用错了枚举值）留到了运行期，而且惩罚是终止进程。
FanBlade::FanBlade(FanBlade_type t) : type(t)
{
  if (t != _unlight) exit(-1);
}

// ---------------------------------------------------------------------------
// PowerRune 构造：三步走
//
// 参数 ts 是检测到的扇叶（1~5 个），center 是算出来的旋转中心，
// last_powerrune 是上一帧的结果（第一帧时为 nullopt）。
// ---------------------------------------------------------------------------
PowerRune::PowerRune(
  std::vector<FanBlade> & ts, const cv::Point2f center, std::optional<PowerRune> last_powerrune)
: r_center(center), light_num(ts.size())
{
  /// 找出target

  // 情况 1：只有一个扇叶，就为target
  // 这是最干净的情况，也是最常见的——大符通常只有 1 个亮着。
  if (light_num == 1) ts[0].type = _target;
  // 情况 2：没有新亮起来的fanblade
  // 也就是「这一帧看到的数量和上一帧一样」。那 target 应该还是上次那一片，
  // 做法是找「离上次 target 中心最近」的那个扇叶。
  //
  // 为什么要这样：扇叶在转，位置变了，但相对圆盘的位置没变。
  // 用「最近」做匹配，隐含假设两帧之间转过的角度小于半个扇叶间距（36°）。
  // 转速过快或丢帧多时，这个假设会失效 → 匹配到隔壁扇叶 → 后续全错。
  else if (last_powerrune.has_value() && ts.size() == last_powerrune.value().light_num) {
    auto last_target_center = last_powerrune.value().fanblades[0].center;
    auto target_fanblade_it = ts.begin();  // 初始化为 fanblades 的第一个元素
    float min_distance = norm(ts[0].center - last_target_center);
    for (auto it = ts.begin(); it != ts.end(); ++it) {
      float distance = norm(it->center - last_target_center);
      if (distance < min_distance) {
        min_distance = distance;
        target_fanblade_it = it;  // 更新最近的 fanblade 的迭代器
      }
    }
    target_fanblade_it->type = _target;  // 设置最近的 fanblade 的 type
    // 把 target 换到首位，这样后面 target() 直接取 fanblades[0] 就行
    std::iter_swap(ts.begin(), target_fanblade_it);
  }
  // 情况 3：有新亮起来的fanblade
  // 数量比上一帧多 1，说明有一片「刚亮起」——那片就是新的 target。
  //
  // 怎么找「新亮的那片」：对每个当前扇叶，算它到上一帧所有非空扇叶的**最小距离**；
  // 谁的「最小距离」最大，谁就是新来的（因为它离上一帧的所有扇叶都远）。
  // 这个思路是对的，但依赖「上一帧的扇叶位置都还在」——同样是转速相关的假设。
  else if (last_powerrune.has_value() && light_num == last_powerrune.value().light_num + 1) {
    auto last_fanblades = last_powerrune.value().fanblades;
    float max_min_distance = -1.0f;        // 初始化最大最小距离为-1
    auto target_fanblade_it = ts.begin();  // 用于存储目标 fanblade 的迭代器
    for (auto it = ts.begin(); it != ts.end(); ++it) {
      float min_distance = std::numeric_limits<float>::max();  // 初始化最小距离为最大浮点数
      // 计算当前 fanblade 到 last_fanblades 中每个 fanblade 的最小距离
      for (const auto & last_fanblade : last_fanblades) {
        // _unlight 是占位槽，没有真实 center，必须跳过（否则会用 (0,0) 参与计算）
        if (last_fanblade.type == _unlight) continue;
        float distance = norm(it->center - last_fanblade.center);
        if (distance < min_distance) {
          min_distance = distance;
        }
      }
      if (min_distance > max_min_distance) {
        max_min_distance = min_distance;
        target_fanblade_it = it;
      }
    }
    target_fanblade_it->type = _target;
    std::iter_swap(ts.begin(), target_fanblade_it);
  }
  // error
  // 剩下两种可能：
  //   - 第一帧就看到了多个扇叶（没有 last_powerrune 可参考）→ 无法判断谁是 target
  //   - 数量比上一帧少了（扇叶灭了）→ 也无法判断
  // 都归为 unsolvable，由调用方丢弃这一帧。
  else {
    tools::logger()->debug("[PowerRune] 识别出错!");
    unsolvable_ = true;
    return;
  }

  /// 填充FanBlade.angle

  // 以 target 为 0°，算其余扇叶的相对角度。
  // 先减后归一化：先算有符号差（可能为负），再加 2π 变正。
  // 用 -1e-3 而不是 0 作阈值，是给浮点误差留余量（差一点点负就当成 0）。
  double angle = atan_angle(ts[0].center);
  for (auto & t : ts) {
    t.angle = atan_angle(t.center) - angle;
    if (t.angle < -1e-3) t.angle += CV_2PI;
  }

  /// fanblades调整顺序

  // 按相对角度排序，然后往 5 个理论槽位（0°, 72°, 144°, 216°, 288°）里填。
  //
  // 这里是本文件最巧妙的一段：它不是「有几个就用几个」，
  // 而是**强制生成 5 个槽位**，把缺失的位置用 _unlight 补上。
  //
  // 判定规则：某个扇叶的角度如果落在理论槽位 ±36° 以内（CV_PI/5 = 36°），
  // 就认为它属于这个槽位；否则这个槽位是空的。
  // 36° 正好是半个槽间距，所以每个扇叶只能落进一个槽位。
  std::sort(ts.begin(), ts.end(), [](const FanBlade & a, const FanBlade & b) {
    return a.angle < b.angle;
  });  // 按照 t.angle 从小到大排序 ts
  const std::vector<double> target_angles = {
    0, 2.0 * CV_PI / 5.0, 4.0 * CV_PI / 5.0, 6.0 * CV_PI / 5.0, 8.0 * CV_PI / 5.0};
  // 注意这个双循环的写法：i 是槽位索引（0~4），j 是扇叶索引。
  // 只有「扇叶落进当前槽位」时 j 才前进，否则就插一个空槽。
  // 也就是说：如果一个扇叶的角度不匹配任何槽位（识别偏差太大），
  // 它会被**静默丢弃**（j 不前进，但 i 会走完 5 个槽位）。
  for (int i = 0, j = 0; i < 5 && j < ts.size(); i++) {
    if (std::fabs(ts[j].angle - target_angles[i]) < CV_PI / 5.0)
      fanblades.emplace_back(ts[j++]);
    else
      fanblades.emplace_back(FanBlade(_unlight));
  }
  // ⚠️ 循环条件是 `i < 5 && j < ts.size()`，所以如果前面插了空槽导致
  //    i 提前走完 5 次，剩下的扇叶（j 还没到 end）就不会被加入。
  //    结果：fanblades 的 size **可能小于 5**，也可能因为 j 用完而提前结束
  //    （比如 ts.size()==1 且角度匹配槽位 0，循环第一次就 j=1 然后 j<1 为假 → 只有 1 个元素）。
  //
  //    下游（buff_predict）默认按 5 个槽位取值，所以这里如果元素不足 5 个，
  //    后续访问 fanblades[i] 就可能是越界。实际因为 target 通常在槽位 0、
  //    且小符会同时亮多个，多数情况能凑满；但这是个隐含契约，没有断言保护。
};

// 点相对旋转中心的角度，归一化到 [0, 2π)。
// 注意用的是 atan2 后手动加 2π，而不是 fmod —— 因为 atan2 的值域是 (-π, π]，
// 只需处理负值这一种情况。
double PowerRune::atan_angle(cv::Point2f point) const
{
  auto v = point - r_center;
  auto angle = std::atan2(v.y, v.x);
  return angle >= 0 ? angle : angle + CV_2PI;
}
}  // namespace auto_buff
