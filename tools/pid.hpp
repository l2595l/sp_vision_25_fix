// ============================================================================
// pid.hpp —— 位置式 PID
//
// 注意：**视觉端几乎不用它**。全项目只有 planner 相关的实验代码可能调它，
// 真正跑在电机上的 PID 在下位机（电控那边）。所以这个类更像是「留在这里的
// 通用件」，或者是当初做闭环实验时写的。
//
// 但它值得看，因为实现里有一个正确的选择和一个缺失的功能，都是常考点。
// ============================================================================

#ifndef TOOLS__PID_HPP
#define TOOLS__PID_HPP

namespace tools
{
class PID
{
public:
  // dt: 控制周期, 单位: s
  // kp: P项系数
  // ki: I项系数
  // kd: D项系数
  // max_out: PID最大输出值
  // max_iout I项最大输出值
  //
  // angular：角度模式。为 true 时误差用 limit_rad 折回 (-π, π]，
  //          用来处理「目标 179°、当前 -179°，实际只差 2°」这种回绕。
  //          打云台必须开；控制直线位移则必须关。
  PID(float dt, float kp, float ki, float kd, float max_out, float max_iout, bool angular = false);

  // 三个分项的输出，public 且实时更新，专门给调试看。
  // 调参时最有用的信息：看出「是 P 不够还是 I 在饱和」全靠这三个值。
  float pout = 0.0f;  // P项输出, 用于调试
  float iout = 0.0f;  // I项输出, 用于调试
  float dout = 0.0f;  // D项输出, 用于调试

  // 计算PID输出值
  // set: 目标值
  // fdb: 反馈值(feedback)
  float calc(float set, float fdb);

private:
  // 五个参数都是 const —— 构造后不能改。
  // 想换参数只能重建对象。对调参很不友好（比赛现场改 kp 要重新编译或重启），
  // 这是个实际的设计缺陷：应该提供 set_gains()。
  const float dt_;
  const float kp_, ki_, kd_;
  const float max_out_, max_iout_;
  const bool angular_;

  // 只存「上次反馈值」，不存「上次误差」——见 .cpp 里微分项的实现，
  // 这是「微分先行」，是个好设计。
  float last_fdb_ = 0.0f;  // 上次反馈值
};

}  // namespace tools

#endif  // TOOLS__PID_HPP
