# sp_vision_25 代码导读

> 配套：`sp_vision_25_架构分析.md`（架构与瓶颈）、`优化修复文件.md`（问题清单与修复）、
> 本文（结构与函数）
> 版本：bd9f5e7

---

## 一、已加详细注释的文件

**147 / 147** 个源文件全部已加中文注释（`src` 13 + `tasks` 40 + `io` 20 + `tools` 20 +
`calibration` 5 + `tests` 21 + `tinympc` 第三方 10 + 其余头文件）。

- 核心链路（自瞄/打符/哨兵决策/通信/工具）是**逐函数**注释：讲清"为什么这么写、输入输出、坑在哪"
- `tinympc/*` 是第三方（CMU TinyMPC），只加文件头：来源、用途、本项目怎么调用、`codegen` 分支从未启用
- `tests/*` 只加文件头：这个程序验证什么、怎么用、有什么前提
- 全部只增注释：每轮都用"剥离注释与 BOM 后逐行 diff"校验，代码零改动

其中 21 处**已确认为 bug 并修复**（不再是纯注释），清单见 `优化修复文件.md`。

### 1.1 组装层与主程序

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `src/standard.cpp` | 139（原 82） | 主循环的十步、每个模块构造顺序的原因、`t - 1ms` 的来历 |
| `src/mt_standard.cpp` | 251（原 142） | **三条流水线怎么分工**、`debug_pop` 多拿一个 img 的无用性、打符分支与采集线程抢相机队列的竞态、`outpost` 模式漏了分支 |

### 1.2 数据结构与检测

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `tasks/auto_aim/armor.hpp` | 195（原 125） | 38 类表的排布规律与索引区间、字段语义、未初始化的 Eigen 字段 |
| `tasks/auto_aim/armor.cpp` | 285（原 221） | 6 个构造函数的三种来源、points 顺序契约、`ratio` 的两套含义 |
| `tasks/auto_aim/yolo.hpp` | 70（原 35） | YOLOBase 与 YOLO 包装器的区别、默认 `debug=true` 的隐患、`postprocess` 为什么收非 const 引用 |
| `tasks/auto_aim/yolo.cpp` | 69（原 43） | 工厂模式、字符串匹配严格性、同步/异步两条调用路径 |
| `tasks/auto_aim/yolos/yolov5.cpp` | 459（原 267） | **当前在用的检测器**：双头 13 类、角点 0/3/2/1 重排、两道阈值分工、`ratio` 语义、颜色链路两次转换抵消 |
| `tasks/auto_aim/yolos/yolov5.hpp` | 106（原 58） | `class_num_` 是死成员、`binary_threshold_` 读了不用、`friend MultiThreadDetector` 的由来 |
| `tasks/auto_aim/yolos/yolov8.cpp` | 453（原 330） | 416 输入、2 类只判颜色、外挂 CNN 认数字、`get_pattern` 过扩与冗余越界检查 |
| `tasks/auto_aim/yolos/yolov8.hpp` | 105（原 63） | 三代方案的演进对比、`detector_` 死成员导致 4 份模型加载 |
| `tasks/auto_aim/yolos/yolo11.cpp` | 401（原 273） | `[50,8400]` 列优先布局、transpose 的代价、**`sort_keypoints` 倾斜 >45° 会排错**（最该修的一处） |
| `tasks/auto_aim/yolos/yolo11.hpp` | 89（原 65） | 38 类与列边界的关系、两处优化（复用 InferRequest、删 Detector） |
| `tasks/auto_aim/detector.cpp` | 785（原 491） | 两个 detect 的分工、外扩矩形的几何推导、`get_color` 采样坐标错位、`check_type` 与 YOLO 版逻辑不一致、PCA 精修的三个可疑点 |
| `tasks/auto_aim/detector.hpp` | 94（原 62） | 唯一默认 `debug=true` 的类、`friend YOLOV8` |
| `tasks/auto_aim/classifier.hpp` | 51（原 29） | 传统法专用、双后端同时加载的浪费 |
| `tasks/auto_aim/classifier.cpp` | 145（原 114） | 32×32 预处理契约、9 类强转的隐式假设、手写 softmax |

### 1.3 解算 / 跟踪 / 瞄准

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `tasks/auto_aim/solver.cpp` | 387（原 292） | 三个坐标系、IPPE 为什么够用、yaw 重投影搜索的完整动机 |
| `tasks/auto_aim/target.cpp` | 459（原 321） | 11 维状态逐项含义、Q/R 的调参语义、装甲板 id 匹配 |
| `tasks/auto_aim/tracker.cpp` | 371（原 294） | 五状态机、两次排序的真实意图、三重丢弃条件 |
| `tasks/auto_aim/aimer.cpp` | 311（原 210） | 飞行时间迭代的循环依赖、两种选板策略、pitch 的负号 |
| `tasks/auto_aim/shooter.hpp` | 53（原 29） | 只被 mt_standard 调用、`last_command_` 的真实语义 |
| `tasks/auto_aim/shooter.cpp` | 71（原 42） | 三个开火条件的含义、与上一帧指令比较的设计取舍 |

### 1.4 多线程流水线

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `tasks/auto_aim/multithread/mt_detector.cpp` | 186（原 108） | 线程边界画在哪、`THROUGHPUT` vs `LATENCY`、UAF 修复的完整机制、`输入图入场` 的必要性 |
| `tasks/auto_aim/multithread/mt_detector.hpp` | 84（原 51） | 队列深度 3 的来历、两份 compiled_model_ 的浪费 |
| `tasks/auto_aim/multithread/commandgener.cpp` | 166（原 74） | 为什么「最新覆盖」而不是队列、0.2s 新鲜度兜底、同一目标被重复解算 4 次、Shooter 的唯一调用点 |
| `tasks/auto_aim/multithread/commandgener.hpp` | 91（原 58） | 条件是成员却从未 wait、`stop_` 非 atomic |

### 1.5 IO 与工具

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `io/cboard.cpp` | 294（原 120） | **时间戳的起源**、slerp 滑动窗口、CAN 帧的大端定点编码与 ±3.27m 溢出、守护线程的泄漏 |
| `io/cboard.hpp` | 125（原 71） | 成员顺序为什么必须 queue_ 在 can_ 之前、`imu_at` 阻塞无超时 |
| `io/socketcan.hpp` | 241（原 158） | epoll + 10us sleep 的重复延迟、多 fd 时的读错、`close()` 不置 -1、写失败的日志洪水 |
| `io/command.hpp` | 44（原 16） | 只有位置没有前馈（MPC 发不出去的根本原因）、bool 未初始化 |
| `io/camera.cpp` | 78（原 39） | 工厂模式、两个驱动的参数不通用、曝光与帧率的隐性冲突 |
| `io/hikrobot/hikrobot.cpp` | 409（原 245） | **`timestamp = now()` 的那一刻为什么是时间轴上最大的偏差**、Bayer 转换的死代码、`cvtColor` 隐式保证了内存安全、`capture_stop` 三处 return 的泄漏 |
| `tools/math_tools.cpp` | 353（原 202） | 通用欧拉角算法（proper vs Tait-Bryan）、万向锁处理、ZYX 矩阵、球坐标雅可比、`limit_rad` 的左开右闭 |
| `tools/trajectory.cpp` | 78（原 33） | 从抛物运动推导出一元二次方程的全过程 |
| `tools/extended_kalman_filter.cpp` | 145（原 93） | 预测/更新公式、Joseph 形式、NIS/NEES 与卡方阈值的真实口径 |
| `tools/thread_safe_queue.hpp` | 190（原 111） | **`PopWhenFull` 两种策略的语义差异**、`pop(T&)` 里的死代码、`return std::move` 反模式、析构无法唤醒消费者 |

全部只增注释、未改代码：`git diff` 剥离注释后与原版逐行一致，可自行验证（30 个文件全部通过）。

### 1.6 串口通信 / MPC / 哨兵决策 / 工具（第三轮）

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `src/*.cpp`（11 个） | — | 每个 main 的**兵种标注**（步兵/英雄/哨兵/无人机 + 上车 or 调试），以及 `sentry_bp` 的降级含义、`uav` 用传统 Detector 的反直觉处 |
| `io/gimbal/gimbal.cpp` | 294（原 222） | **唯一带前馈的通路**、上下行 mode 编码不同名、`q(t)` 的插值 vs 静默外推、串口帧头同步、`exit(1)` 的独一份 |
| `io/gimbal/gimbal.hpp` | 154（原 105） | 两个 packed 结构体的隐含假设（小端/IEEE754/无填充）、`GimbalState` 是 MPC 备好的初值来源 |
| `tools/crc.cpp` | 110（原 91） | 反射式 CRC 的特征（右移+低位异或）、表首项与多项式的对应、字节序必须与发送方一致 |
| `tools/crc.hpp` | 40（原 22） | `len` 含不含校验位的四种组合 |
| `tools/thread_pool.hpp` | 249（原 185） | OrderedQueue 的按序交付、**某一帧丢失会导致无限阻塞**、`get_size()` 无锁 |
| `tools/recorder.hpp` | 85（原 45） | 离线复现所需的三要素、队列深度 1 的取舍、`img` 浅拷贝的隐式依赖 |
| `tools/exiter.hpp` / `.cpp` | 40 / 43 | 为什么需要优雅退出（否则设备句柄不释放）、全局 bool vs `sig_atomic_t` |
| `tools/plotter.hpp` / `.cpp` | 53 / 33 | 自己不画图、UDP 静默失败的排查方法 |
| `tasks/auto_aim/planner/planner.cpp` | 375（原 204） | **初值取自参考轨迹而非实测状态**（最关键的一处）、只取中间列的真实含义、`get_trajectory` 的中心差分推导、yaw/pitch 语义不对称、开火判据的物理意义 |
| `tasks/auto_aim/planner/planner.hpp` | 130（原 59） | DT/HALF_HORIZON/HORIZON 三常量的作用、`TinySolver*` 裸指针无析构的泄漏、`debug_xyza` 未初始化 |
| `tasks/omniperception/decider.cpp` | 420（原 243） | 三路轮询 vs 单相机 vs 并行队列、`delta_angle` 的硬编码安装角、**`sort()` 里对空 list 调 `front()` 的 UB** |
| `tasks/omniperception/decider.hpp` | 130（原 95） | 两张优先级表的战术含义、`detector_` 成员从未使用、`const` map 应该 static |
| `io/mindvision/mindvision.cpp` | 305（原 171） | 与 hikrobot 逐行同构的对照、`CameraSetFrameSpeed` 注释存疑、**每帧新建 Mat 是必要的**（因为队列深度 1） |
| `io/mindvision/mindvision.hpp` | 75（原 45） | gamma vs gain 的配置不可互换、`height_` 在前 `width_` 在后的坑 |

### 1.7 打符模块 auto_buff（第四轮，12 个文件）

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `buff_type.hpp` | 135（原 71） | 5 个扇叶槽位为什么必须补齐、`points[4]/[5]` 是方向标记不是角点、`PowerRune` 构造函数会就地修改入参 |
| `buff_type.cpp` | 215（原 102） | target 判定的三种情况、强制生成 5 槽位的双循环、`FanBlade(_unlight)` 用 `exit(-1)` 做断言 |
| `buff_detector.hpp` | 95（原 39） | 三个 detect 的分工、include guard 与文件名不符 |
| `buff_detector.cpp` | 330（原 194） | **`get_r_center` 的 1.4 系数其实可推导**（0.7/(0.7-0.22)≈1.458）、`handle_lose` 的 LOSE 永远不可达、detect/detect_24 逐字重复 |
| `buff_solver.hpp` | 120（原 66） | buff 坐标系定义（x=法向、yz=圆盘平面、target 固定在 (0,0,0.7)）、OBJECT_POINTS 的 7 个点语义 |
| `buff_solver.cpp` | 250（原 148） | 只需 4 角点 + IPPE 的原因、`r_center` 加了却不用、`solve()` 名为 const 实有副作用（OpenCV OutputArray） |
| `buff_aimer.hpp` | 105（原 58） | aim 与 mpc_aim 的分工、`switch_fanblade_` 未初始化、无用的 `SmallTarget target_` 成员 |
| `buff_aimer.cpp` | 380（原 200） | 换扇叶的三段逻辑、**未初始化 yaw/pitch 与死变量 angle_changed**、pitch_acc 与 yaw_acc 公式符号不对称、`fsqrt` 非标准函数、两轮弹道迭代 |
| `yolo11_buff.hpp` | 115（原 55） | 与自瞄 YOLO11 完全独立的两套实现、`fill_tensor_data_image` 返回的是 1/scale |
| `yolo11_buff.cpp` | 460（原 321） | **`get_multicandidateboxes` 有三处叠加错误**（局部张量遮蔽、factor 用反、rowRange 起点错）→ 小符多候选路径不可用；`get_onecandidatebox` 才是正确实现 |
| `buff_target.hpp` | 240（原 116） | 7 维 / 10 维状态逐项含义、SmallTarget 把 ω 钳在 π/3±10°、BigTarget 用 RANSAC 拟合正弦转速、`h_jacobian` 的链式分解技巧 |
| `buff_target.cpp` | 1030（原 712） | **一次 update 做两次 EKF 更新**（圆心线性 + 扇叶非线性）、扇叶跳变按 72° 整数倍对齐、`h_jacobian` 的 H3·H2·H1·H0 分解、大符速度模型 ω=a·sin(wt+φ)+2.09−a 的解析积分；另标出 4 处问题（static lost_cn 不清零、BigTarget 发散检测漏 `unsolvable_`、`h2` 忽略参数 x、注释维度未更新） |
| `buff_predict.hpp` | 375（原 344） | **未被任何代码引用的死文件**（第一版预测器），只在头部注明来历与可删除性 |

### 1.8 工具层与哨兵并行感知（第五轮，12 个文件）

| 文件 | 行数 | 注释重点 |
|---|---|---|
| `tools/logger.hpp` / `.cpp` | 27 / 55 | **`logs/` 目录不会自动创建**（换机器 clone 后启动即崩）、`flush_on(info)` 的策略含义、懒初始化非线程安全 |
| `tools/img_tools.hpp` / `.cpp` | 47 / 55 | `drawContours` 会闭合、Point2f 强转丢亚像素、putText 的基线起点约定、全英文调试信息的原因 |
| `tools/pid.hpp` / `.cpp` | 53 / 65 | **微分先行（derivative on measurement）为什么是正确的**、**缺少 reset 导致切换目标时积分残留**、无抗积分饱和/积分分离 |
| `tools/yaml.hpp` | 65 | 「配置缺失就 exit」的设计取向、`read<T>` 不捕获 BadConversion 的定位困难 |
| `tools/ransac_sine_fitter.hpp` / `.cpp` | 105 / 215 | **把 A·sin(ωt+φ)+C 线性化成 A₁sin+A₂cos+C** 的降维技巧、每帧 15000 次 sin 的性能代价、`best_result_.inliers` 不清零导致长中断后卡在旧模型 |
| `tasks/omniperception/detection.hpp` | 55 | 手写 `operator=` 是多余的、两个角度成员未初始化 |
| `tasks/omniperception/perceptron.hpp` / `.cpp` | 95 / 220 | **`[&]` 捕获构造函数参数导致悬垂引用**（真实 UAF）、`get_detection_queue` 的注释与实现不符（pop 会阻塞）、四份模型的内存代价、析构时 notify 无效 |

### 覆盖补全说明（原「未注释」清单已全部完成）

| 文件 | 现在的内容 |
|---|---|
| `tasks/auto_aim/planner/tinympc/*`（10 个，第三方） | 文件头注明：CMU TinyMPC、vendored、只用了 5 个 API、`codegen` 分支从未启用、`TinySolver*` 无析构 |
| `io/dm_imu/*` | 协议逐字段解释（57 字节 / 3 子帧 / CRC16 长度 16）、**全项目无引用**、三处可移植性隐患 |
| `io/usbcamera/*` | UVC 驱动、左右相机靠 sharpness 默认值区分、无参 `read()` 已废弃且与采集线程冲突 |
| `io/ros2/*` | 门面 + 发布/订阅三个文件、字符串序列化的脆弱性、"最新一条 + 1.5s 过期"的设计 |
| `calibration/*`（5 个） | 内参 / 手眼 / robotworld 三种标定的区别、两个版本标定板坐标定义不能混用、`split_video` 的 off-by-one |
| `tests/*.cpp`（21 个） | 每个程序验证什么、用法、前提、以及"静默退出"这类陷阱 |
| 其余头文件 | `target/tracker/aimer/solver/voter/camera/math_tools/ekf/trajectory/hikrobot/recorder` 等逐成员注释 |

---

## 二、一次完整的调用链（跟着这个读）

以 `standard` 跑一帧为例，从入口到 CAN 帧：

```
main (standard.cpp)
├─ camera.read(img, t)
│   └─ HikRobot::read → queue_.pop → 返回 (img, timestamp)
│       └─ 后台 capture_thread 循环：sleep(1ms) → MV_CC_GetImageBuffer → now()
│
├─ cboard.imu_at(t - 1ms)
│   └─ 在 IMU 队列里前进到 timestamp 之后，取前后两帧做 slerp 插值
│
├─ solver.set_R_gimbal2world(q)
│   └─ R_g2w = R_g2ib^T · R_ib2abs · R_g2ib
│
├─ detector.detect(img)                    ← yolo.cpp 工厂 → yolo11.cpp
│   ├─ resize 到 640×640（黑边填充）
│   ├─ create_infer_request() → infer()
│   └─ parse(): transpose → 逐行取 xywh/score/kpts → NMSBoxes → sort_keypoints
│       返回 list<Armor>（仅像素坐标）
│
├─ tracker.track(armors, t)                ← tracker.cpp
│   ├─ 按颜色过滤 → 按距中心排序 → 按优先级排序
│   ├─ 若 lost：set_target()
│   │   ├─ solver.solve(armor)             ← solver.cpp
│   │   │   ├─ solvePnP(IPPE) → camera→gimbal→world
│   │   │   └─ optimize_yaw()：±70° 扫 140 次重投影，取误差最小的 yaw
│   │   └─ Target(armor, ...)              ← target.cpp 构造 EKF
│   ├─ 否则：update_target()
│   │   ├─ target.predict(t)               ← F/Q 推进
│   │   └─ 每块同类装甲板：solve() → target.update()
│   │       ├─ 用预测的 4 块板位置匹配 id（距离排序取前 3 + 角度误差最小）
│   │       └─ update_ypda()：z=[ypd_yaw, ypd_pitch, dist, armor_yaw]，H 由 h_jacobian 给出
│   └─ 三重丢弃：diverged / NIS 失败率 >40% / 状态机置 lost
│
├─ aimer.aim(targets, t, bullet_speed)     ← aimer.cpp
│   ├─ future = t + (now - t) + delay_time
│   ├─ target.predict(future)
│   ├─ choose_aim_point()：非小陀螺选正对的板 / 小陀螺选迎面转来的板
│   ├─ Trajectory(v0, d, h) → pitch, fly_time    ← trajectory.cpp
│   └─ 迭代 10 次：predict(future+fly_time) → 重选板 → 重解弹道，直到 fly_time 收敛
│
└─ cboard.send(command)
    └─ 8 字节 CAN 帧：control, shoot, yaw, pitch, horizon_distance
```

---

## 三、其余模块索引

### 3.1 io/ —— 驱动层（读它之前先看接口，别陷进 SDK）

| 文件 | 职责 | 关键点 |
|---|---|---|
| `io/camera.cpp` | 相机抽象 | 只转发给具体实现，`read()` 签名统一 |
| `io/hikrobot/hikrobot.cpp` | 海康工业相机 | 后台线程轮询取帧；**时间戳是 `now()`**，即出队时刻 |
| `io/mindvision/` | 迈德威视相机 | 同一套接口，另一套 SDK |
| `io/usbcamera/` | USB 摄像头 | 哨兵全向感知用，4 路并行 |
| `io/cboard.cpp` | CAN 通信 | `imu_at()` 的 slerp 插值是全项目最精致的一段；`send()` 只有 8 字节 |
| `io/gimbal/gimbal.cpp` | 串口通信 | 64 字节结构体，**带 yaw_vel/yaw_acc 前馈**（MPC 只走这条路） |
| `io/dm_imu/` | 达妙 IMU | 独立读取，部分配置用它替代 CBoard 的 IMU |
| `io/serial/` | 第三方串口库 | 不用读 |
| `io/ros2/` | ROS2 发布/订阅 | 哨兵用，把目标位置发出去 |

**关键差异**：`CBoard`（CAN，8 字节）只发位置；`Gimbal`（串口，64 字节）发位置+速度+加速度。这决定了 MPC 前馈能不能落地。

### 3.2 tasks/auto_aim/ —— 自瞄业务

| 文件 | 职责 | 要不要读 |
|---|---|---|
| `armor.hpp` | 数据结构 Armor | **必读**，所有模块的通用语言 |
| `yolo.cpp` | 检测器工厂（按配置选 v5/v8/v11） | 快速过 |
| `yolos/yolo11.cpp` | YOLO11 + OpenVINO 实现 | 想改检测就读 |
| `yolos/yolov8.cpp` / `yolov5.cpp` | 另两套实现 | 只读差异部分 |
| `detector.cpp` | 传统视觉（灯条 + PCA 角点修正） | 只有 uav 用，可跳过 |
| `classifier.cpp` | 装甲板数字分类（双后端） | 已被 YOLO 取代，基本废弃 |
| `voter.cpp` | 计数器：统计各类别出现次数 | 20 行，一眼看完 |
| `shooter.cpp` | 开火判断：距离阈值 + 角度容差 + 冷却 | 42 行，值得读 |
| `planner/` | MPC 轨迹规划（TinyMPC） | 建议跳过，见架构分析 |
| `multithread/` | 双线程版检测器 + 命令生成线程 | 想理解 mt_standard 就读 |

### 3.3 tasks/auto_buff/ —— 打符

`buff_detector`（找能量机关扇叶）→ `buff_solver`（PnP）→ `buff_target`（预测转动相位）→ `buff_aimer`（瞄准）。
和自瞄同构，但因为是**匀速圆周运动**，预测用解析式而不是 EKF。`buff_target.cpp` 有 712 行，是全项目逻辑最长的文件。

### 3.4 tasks/omniperception/ —— 哨兵全向感知

`perceptron.cpp` 用线程池并行跑 4 路 USB 相机；`decider.cpp` 决定"周围哪个目标更值得打"。
产出的 `DetectionResult` 会喂给 `Tracker::track()` 的第二个重载。

### 3.5 tools/ —— 基础层

| 文件 | 职责 |
|---|---|
| `extended_kalman_filter.*` | 通用 EKF（动态尺寸，含 NIS 卡方检验） |
| `trajectory.*` | 弹道解算（已加注释） |
| `math_tools.*` | 欧拉角、球坐标、角度归一化、雅可比 |
| `thread_safe_queue.hpp` | 模板队列（深度满时的策略见架构分析 A2） |
| `thread_pool.hpp` | 线程池，全向感知用 |
| `yaml.hpp` | `tools::read<T>()` 带默认值的配置读取 |
| `recorder.*` | 录 (img, q, t)，离线回放用 |
| `plotter.*` | UDP 发 JSON 到 9870 端口画曲线 |
| `exiter.*` | 注册信号，Ctrl+C 优雅退出 |
| `img_tools.*` | 画点、画文字、画框 |
| `logger.*` | spdlog 封装 |
| `crc.*` / `pid.*` / `ransac_sine_fitter.*` | CRC 校验 / PID / 正弦拟合（打符用） |

---

## 四、三个核心数据结构的演化

读代码时盯住这三个类型，就不会迷路：

```
cv::Mat (图像)
  ↓ detector.detect()
list<Armor>            // 只有像素信息：points(4 角点), name, type, color, confidence
  ↓ solver.solve()  ← 在这一步才变成世界坐标
Armor + xyz_in_world + ypr_in_world + ypd_in_world
  ↓ tracker.track()
list<Target>           // 有 11 维 EKF 状态，能预测任意时刻的位置
  ↓ aimer.aim()
io::Command            // {control, shoot, yaw, pitch, horizon_distance}
  ↓ cboard.send()
8 字节 CAN 帧
```

**一个容易误解的点**：`detector.detect()` 返回的 Armor **没有世界坐标**。
`solve()` 不是在检测阶段调用的，而是在 tracker 里、只对"真正参与跟踪的装甲板"调用。
这是有意的性能取舍——没被跟踪的检测结果不必做 PnP 和 140 次 yaw 搜索。

---

## 五、建议的阅读顺序

1. `armor.hpp` —— 先认识数据结构
2. `src/standard.cpp`（已注释）—— 看主干
3. `yolo11.cpp` 的 `detect()` + `parse()` —— 看输入怎么变成 Armor
4. `solver.cpp`（已注释）—— 看 Armor 怎么变成世界坐标，重点 `optimize_yaw()`
5. `target.cpp`（已注释）—— 最难的部分，11 维状态 + 观测方程
6. `tracker.cpp`（已注释）—— 状态机，看工程逻辑
7. `aimer.cpp`（已注释）+ `trajectory.cpp`（已注释）—— 看输出怎么算出来
8. `io/cboard.cpp` —— 看最后一公里

前 7 步覆盖了算法全貌，第 8 步只是通信细节。

---

## 六、读的时候顺手记下这几个「为什么」

这些是代码里没写、但决定了设计的问题，想清楚它们比读完代码更有价值：

1. 为什么跟踪整车中心，而不是直接跟踪装甲板？（遮挡 + 小陀螺）
2. 为什么观测用球坐标 `(yaw, pitch, distance)` 而不是 `(x, y, z)`？（噪声各向同性）
3. 为什么 yaw 要用重投影搜索，而不是直接信 PnP？（平面目标的翻转歧义）
4. 为什么 `Target::predict()` 要自己记住 `t_`？（调用方只知道绝对时间）
5. 为什么 `aimer` 要迭代 10 次？（飞行时间和瞄准点互相依赖）
6. 为什么 `choose_aim_point` 要分小陀螺和非小陀螺两条路？（命中窗口不同）
7. 为什么 `diverged()` 只看半径？（用物理约束兜底比用残差更鲁棒）
