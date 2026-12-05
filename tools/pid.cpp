// ============================================================================
// pid.cpp —— 位置式 PID 实现
//
// 二十几行，但里面有一个**值得学的选择**（微分先行）和一个**常见的缺失**（无 reset）。
// ============================================================================

#include "pid.hpp"

#include "math_tools.hpp"

// ⚠️ 这个 clip 定义在**全局命名空间**，不在 namespace tools 里。
//    后果：任何 include 了 pid.hpp（进而间接 include 到 pid.cpp？不，.cpp 不传播）
//    ——其实定义在 .cpp 里就不会传播出去，所以只是这一个翻译单元内部的名字污染。
//    但如果有别的 .cpp 也定义了全局 clip（比如 ebimu 驱动里常见），
//    链接时就会报 multiple definition。规范做法是放进 tools 命名空间或匿名命名空间。
float clip(float value, float min, float max) { return std::max(min, std::min(max, value)); }

namespace tools
{
PID::PID(float dt, float kp, float ki, float kd, float max_out, float max_iout, bool angular)
: dt_(dt), kp_(kp), ki_(ki), kd_(kd), max_out_(max_out), max_iout_(max_iout), angular_(angular)
{
  // 构造体是空的：iout 由成员初始化器的 = 0.0f 处理，last_fdb_ 也是。
  // 注意**没有检查 dt_ == 0**——如果传 0，下面 de/dt 会除零得到 inf。
  // 调用方必须自己保证 dt > 0。
}

float PID::calc(float set, float fdb)
{
  // 误差。角度模式用 limit_rad 折回，避免 ±π 回绕导致巨大误差。
  float e = angular_ ? limit_rad(set - fdb) : (set - fdb);
  // ★★ 微分项用的是「**反馈**的变化」，不是「误差的变化」★★
  //
  //   常见写法是 de = e - last_e，也就是 d(目标-反馈)/dt。
  //   那种写法有个著名问题：**目标突变时微分项会瞬间爆炸**（derivative kick）。
  //   比如云台的目标从 0° 跳到 90°，de 立刻变成 90，D 项输出 90*kd，
  //   电机会被猛推一下。
  //
  //   这里用 de = last_fdb - fdb，即 -d(反馈)/dt，完全忽略目标的变化。
  //   效果是「只对**测量值的抖动**做阻尼，不对目标阶跃做反应」。
  //   这就是「微分先行」（derivative on measurement），是工业 PID 的标准做法。
  //
  //   代价：如果目标是平滑的斜坡，微分先行的阻尼会比标准 D 弱一半
  //   （因为 d(set)/dt 没被算进去）。对这个项目的用途（视觉给云台目标）
  //   无所谓，因为目标本来就是突变的，不想要微分冲击。
  float de = angular_ ? limit_rad(last_fdb_ - fdb) : (last_fdb_ - fdb);
  last_fdb_ = fdb;

  this->pout = e * kp_;
  // 积分项：**累加式**（iout 本身就是积分状态），并且单独限幅。
  // 单独限幅（max_iout_）是防积分饱和的关键——但**只做了限幅，没做抗饱和**。
  // 详见下面的说明。
  this->iout = clip(this->iout + e * dt_ * ki_, -max_iout_, max_iout_);
  this->dout = de / dt_ * kd_;

  return clip(this->pout + this->iout + this->dout, -max_out_, max_out_);
}

// ---------------------------------------------------------------------------
// ⚠️ 这个实现缺了一个东西：**没有 Reset / clear 接口**。
//
//   后果：切换目标（比如打符时换扇叶、自瞄时换车）时，iout 里还留着
//   上一个目标积累的积分，会立刻带着旧误差往新目标冲。
//   表现是「切换瞬间云台猛甩一下，然后才稳定」。
//
//   正确做法：提供一个 reset() 把 iout 和 last_fdb_ 清零，
//   由上层在「目标切换」时调用。现在没有任何办法重置，
//   只能靠重建 PID 对象（而参数是 const，也没法重建同参数的）。
//
//   另外还有两个常见的缺失（不算错，但要知道）：
//     - 没有抗积分饱和（anti-windup）：输出被 max_out_ 限住时，
//       积分仍在继续累加，等目标回落会出现长时间滞后。
//       标准做法是「输出饱和时停止积分」或「反向计算 back-calculation」。
//     - 没有积分分离：误差很大时不应该积分（会加速饱和），
//       通常是 |e| > 阈值时把 ki 置 0。
//
//   所以这个 PID 适合「误差小、目标稳定」的场景，
//   不适合「目标频繁跳变」的场景——正好和视觉下发指令的特点相反。
//   这大概也是它没被实际使用的原因之一。
// ---------------------------------------------------------------------------
}  // namespace tools
