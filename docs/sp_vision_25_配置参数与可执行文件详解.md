# sp_vision_25 配置参数与可执行文件详解

> 分析对象：`sp_vision_25` @ `bae8b13`（2026-12-05，工作区无未提交改动）
> 方法：逐个打开读取 yaml 的源文件，确认每个键被谁读、单位怎么换算、实际在哪里生效；再用脚本把「每个程序会读哪些键」和 10 份 yaml 逐一比对，得出第五节的兼容矩阵。
> 配套文档：`sp_vision_25_架构分析.md`（问题与优化）、`sp_vision_25_代码导读.md`（函数级注释）、`培训_第二周_部署与代码结构.md`（部署）。本文与培训文档有出入的地方集中列在第六节。
>
> 作者：ClawsGO Science Agent

---

## 一、文件结构

### 1.1 目录树

```
sp_vision_25/
├── CMakeLists.txt          顶层构建：找依赖、加 5 个子目录、定义全部可执行文件
├── configs/                10 份 yaml，每台车/每个场景一份（第二、三节）
├── src/                    13 个上车主程序，每个兵种/调试场景一个 main（第四节）
├── calibration/            5 个标定工具
├── tests/                  21 个独立测试程序
│
├── tasks/                  算法层
│   ├── auto_aim/           自瞄
│   │   ├── yolo.*              检测器工厂：按 yolo_name 选 yolov5 / yolov8 / yolo11
│   │   ├── yolos/              三套 YOLO 推理实现（当前所有 yaml 都选 yolov5）
│   │   ├── detector.*          传统灯条法。uav 用它做主检测；yolov5 用它在框内精修角点
│   │   ├── classifier.*        传统法的数字分类网络（tiny_resnet.onnx）
│   │   ├── armor.*             Lightbar / Armor 数据结构，颜色、编号、大小板定义
│   │   ├── solver.*            PnP 解算：像素 → 相机 → 云台 → 世界坐标
│   │   ├── target.*            单目标 11 维 EKF（整车中心、角度、角速度、半径）
│   │   ├── tracker.*           目标状态机 lost / detecting / tracking / temp_lost / switching
│   │   ├── aimer.*             选打哪块板 + 飞行时间迭代 + 弹道解算 → yaw/pitch
│   │   ├── shooter.*           开火判定
│   │   ├── voter.*             投票器（当前没有程序使用）
│   │   ├── multithread/        mt_detector（异步推理）、commandgener（约 500 Hz 的下发线程）
│   │   └── planner/            Planner（MPC 轨迹规划）+ tinympc 求解器源码
│   ├── auto_buff/          打符：yolo11_buff 检测 → buff_solver → buff_target（小符/大符滤波）→ buff_aimer
│   └── omniperception/     哨兵全向感知：decider（选目标、USB 相机像素→角度）、perceptron（4 路 USB 并行推理）
│
├── io/                     硬件层
│   ├── camera.*            工业相机工厂：按 camera_name 选 hikrobot / mindvision
│   ├── hikrobot/           海康 SDK 封装 + 头文件 + amd64/arm64 的 .so
│   ├── mindvision/         迈德威视 SDK 封装 + 头文件 + .so
│   ├── usbcamera/          V4L2 USB 相机（哨兵、无人机的广角）
│   ├── cboard.*            CAN 下位机通信；socketcan.hpp 是 SocketCAN 封装
│   ├── command.hpp         视觉 → 下位机的 Command 结构（control, shoot, yaw, pitch, horizon_distance）
│   ├── gimbal/             串口云台协议，帧里带速度和加速度，MPC 程序用它
│   ├── serial/             第三方串口库（wjwwood/serial）
│   ├── dm_imu/             达妙 IMU 串口驱动（只有 dm_test 和 minimum_vision_system 用）
│   └── ros2/               哨兵与导航之间的 ROS2 话题收发
│
├── tools/                  通用工具
│   ├── yaml.hpp            tools::load / tools::read：读配置，缺键时打日志并 exit(1)
│   ├── logger.*            spdlog，同时写屏幕和 logs/<时间>.log
│   ├── plotter.*           把 JSON 用 UDP 发到 127.0.0.1:9870，给 PlotJuggler 画曲线
│   ├── recorder.*          录 records/<时间>.avi + .txt（每帧时间戳 + 四元数）
│   ├── exiter.*            捕获 Ctrl+C，让主循环正常退出
│   ├── extended_kalman_filter.*  通用 EKF
│   ├── trajectory.*        抛物线弹道（无空气阻力，g = 9.7833）
│   ├── math_tools.*        欧拉角、坐标变换、角度归一化
│   ├── crc.*               串口帧校验
│   ├── thread_pool.hpp / thread_safe_queue.hpp   多线程基础件
│   ├── ransac_sine_fitter.*  打符大符转速的正弦拟合
│   └── pid.*               （当前没有程序使用）
│
├── assets/                 模型与演示数据
│   ├── yolov5.xml/.bin     自瞄模型（OpenVINO IR，.xml 是结构，.bin 是权重，640×640 输入）
│   ├── yolov8.xml/.bin     416×416 输入
│   ├── yolo11.xml/.bin     640×640 输入
│   ├── yolo11_buff_int8.*  打符模型（INT8）
│   ├── tiny_resnet.onnx    传统法的数字分类器
│   ├── best2-sim.onnx、standard_fanblade.jpg   当前代码不引用
│   └── demo/demo.avi + demo.txt   一段录像 + 每帧四元数，auto_aim_test 默认读它
│
├── mpc_layout.xml / buff_layout.xml   PlotJuggler 的曲线布局
├── autostart.sh            开机自启：用 screen 启动 watchdog.sh（watchdog.sh 被 .gitignore 排除，不在仓库里）
└── readme.md
```

### 1.2 编译产物

| CMake 目标 | 类型 | 内容 |
|---|---|---|
| `tools` | OBJECT 库 | tools/ 下所有 .cpp |
| `io` | 静态库 | 相机、CAN、串口云台、USB 相机、达妙 IMU；找到 ROS2 时再加 ros2/ |
| `serial` | 静态库 | io/serial |
| `auto_aim` | OBJECT 库 | 自瞄全部 + multithread + planner，链接 OpenVINO 和 tinympcstatic |
| `auto_buff` | OBJECT 库 | 打符，额外依赖 Ceres |
| `omniperception` | OBJECT 库 | 哨兵全向感知 |
| 可执行文件 | 39 个 | src 13 + calibration 5 + tests 21。没有 ROS2 时少 7 个（4 个 sentry* 和 3 个 ROS2 测试），剩 32 个 |

依赖方向单向：`src / tests / calibration → tasks → io + tools`。

### 1.3 运行时会在当前目录生成的东西

程序用相对路径读写，所以**必须在仓库根目录下运行**（`./build/xxx`），否则找不到 `configs/` 和 `assets/`。

| 目录/端口 | 谁产生 | 说明 |
|---|---|---|
| `logs/` | logger | 每次启动一个 .log |
| `records/` | Recorder | 只有 `standard_mpc`、`sentry_multithread` 真正调用了 `record()`，会持续写视频，注意磁盘 |
| `imgs/` | YOLO 构造函数 | 只建目录；存图那行被注释掉了 |
| `patterns/` | 传统 Detector | 置信度不够或大小板矛盾的装甲板图案会存进来（`detector.cpp:417, 451`），uav 长时间跑会越积越多 |
| UDP 9870 | Plotter | 没开 PlotJuggler 也不报错，数据直接丢弃 |

### 1.4 一帧数据怎么流动（以 `standard` 为例）

```
camera.read(img, t)                  相机后台线程取帧，带时间戳
cboard.imu_at(t - 1ms)               从 CAN 收到的四元数队列里插值出拍照时刻的云台姿态
solver.set_R_gimbal2world(q)         更新 云台系 → 世界系 旋转
yolo.detect(img)                     YOLO 推理 + NMS + 置信度过滤（+ 可选传统法精修角点）
tracker.track(armors, t)             过滤敌方颜色 → 选目标 → PnP → EKF 更新 → 状态机
aimer.aim(targets, t, bullet_speed)  预测 → 选板 → 弹道迭代 → Command{yaw, pitch}
cboard.send(command)                 8 字节 CAN 帧下发
```

三个坐标系：相机系（z 前、x 右、y 下）、云台系（x 前、y 左、z 上，随云台转动）、世界系（由 IMU 定义，z 竖直向上，yaw 零点由 IMU 决定，不随云台转动）。`R_camera2gimbal` 的理想值是 `[0,0,1, -1,0,0, 0,-1,0]`，就是把相机的 z 轴对到云台的 x 轴。

---

## 二、yaml 参数逐项说明

### 2.0 先读懂三条规则

1. **每个模块自己打开 yaml，只读自己要的键。** 一个程序构造了哪些模块，就需要哪些键；多出来的键没人管。所以同一份 yaml 能不能用于某个程序，要看第五节的矩阵。
2. **缺键时的两种死法。** `Camera`、`CBoard`、`Gimbal`、`USBCamera`、`Planner` 用 `tools::read`，缺键会打印 `[YAML] xxx not found!` 后退出，一眼能看出缺什么。其余模块（YOLO、Detector、Tracker、Aimer、Shooter、Solver、打符、Decider）直接用 `yaml["xxx"].as<T>()`，缺键时抛 yaml-cpp 异常，报错通常只有 `bad conversion`，看不出是哪个键。遇到这种报错，先对照第五节查缺了什么。
3. **角度在 yaml 里写度，代码里除以 57.3 转成弧度**（`yaw_offset`、`pitch_offset`、`comming_angle`、`leaving_angle`、`max_angle_error`、`max_rectangular_error`、`first/second_tolerance`、`left/right_yaw_offset`）。例外是 `fire_thresh`，它直接按弧度用。

下面每张表的「读取位置」可以直接点开源码对照。

### 2.1 敌我与检测后端

| 参数 | 读取位置 | 取值 | 作用与注意 |
|---|---|---|---|
| `enemy_color` | `tasks/auto_aim/tracker.cpp:44`，哨兵另在 `decider.cpp:51` | `"red"` / `"blue"` | Tracker 在 `tracker.cpp:81` 删掉所有非敌方颜色的装甲板。判断写的是 `== "red"`，所以只有精确的 `red` 才是红，拼错（如 `Red`）会静默变成蓝。 |
| `yolo_name` | `tasks/auto_aim/yolo.cpp:32` | `yolov5` / `yolov8` / `yolo11` | 选检测实现，写错直接抛 `Unknown yolo name`。多线程检测器在 `mt_detector.cpp:39` 用 `yolo_name + "_model_path"` 拼键名找模型。多线程检测器把输入写死成 640×640，而 `yolov8.xml` 是 416×416，所以 `mt_*` 和 `minimum_vision_system` 不能配 yolov8。 |
| `yolov5_model_path` 等三个 | 各实现的构造函数，如 `yolov5.cpp:45` | 路径 | 只有 `yolo_name` 选中的那个会被读。`.xml` 和同名 `.bin` 必须放在一起。 |
| `classify_model` | `tasks/auto_aim/classifier.cpp:29` | `assets/tiny_resnet.onnx` | 传统法的数字分类网络。yolov5 和 yolov8 的构造函数里都会建一个 `Detector`，`Detector` 又会建 `Classifier`，所以**选 yolov5 时这个键也必须有效**（只有 yolo11 去掉了这层依赖）。分类器的推理设备写死成 `"AUTO"`，不受 `device` 控制。 |
| `device` | `yolov5.cpp:46`、`mt_detector.cpp:40` | `CPU` / `GPU` / `AUTO` | OpenVINO 设备名，`GPU` 指 Intel 核显或 Intel 独显，没有就改 `CPU`。只影响 YOLO 自瞄模型；打符模型在 `yolo11_buff.cpp:14` 写死 `"CPU"`。 |
| `min_confidence` | `yolov5.cpp:342`；传统法在 `detector.cpp:414` | 0~1 | **YOLO 路径**：先用写死的 `score_threshold_ = 0.7`（`yolov5.hpp:62`）粗筛和做 NMS，再用 `min_confidence` 卡同一个分数。实际门限是两者中较大的那个，所以**调到 0.7 以下没有效果**。**传统路径**：卡的是数字分类器的 softmax 置信度，不达标的图案会存进 `patterns/`。大多数 yaml 里这个键出现了两次（神经网络段和传统段各一次），两处值相同，修改时两处都改。 |
| `use_traditional` | `yolov5.cpp:60`，使用处 `yolov5.cpp:319` | bool | 只有 yolov5 读。为 `true` 时，对每个 YOLO 框在框附近重新二值化找灯条，用灯条上下端点替换网络给的四个角点，让 PnP 更准。精修失败时保留网络角点，**不会增删检测结果**。精修只用到 `threshold` 和灯条级的几何阈值（见 2.3）。 |

### 2.2 ROI

| 参数 | 读取位置 | 作用与注意 |
|---|---|---|
| `roi.x / y / width / height` | `yolov5.cpp:53-56`（yolov8、yolo11 同样） | 只在这个矩形里做推理，角点再加回 `(x, y)` 偏移。**四个子键和 `use_roi` 必须存在**，即使不开 ROI。`width/height = -1` 表示取整幅图的宽/高，但代码只替换宽高、不改 `x/y`（`yolov5.cpp:127-131`），所以 `-1` 只能配 `x = 0` / `y = 0`，否则矩形越界、OpenCV 直接报错。 |
| `use_roi` | `yolov5.cpp:57` | ROI 总开关，所有 yaml 都是 `false`。多线程检测器不裁图，但后处理仍会按 `use_roi` 给角点加偏移（`yolov5.cpp:291`、`mt_detector.cpp:151`），所以 **`mt_standard`、`mt_auto_aim_debug`、`minimum_vision_system` 必须保持 `false`**，否则所有角点整体错位。 |

### 2.3 传统灯条法阈值

谁会用到：`uav` / `uav_debug` 的主检测器、`camera_detect_test -t` / `detector_video_test -t` 的全图传统检测，以及 `use_traditional: true` 时的角点精修（只用前五个）。

yolov5 和 yolov8 在构造时都会建一个 `Detector`，所以**即使不用传统法，选这两个后端时下表的键和 `min_confidence`、`classify_model` 也必须全部存在**。

| 参数 | 读取位置 | 单位 | 判据（几何量定义见 `tasks/auto_aim/armor.cpp`） |
|---|---|---|---|
| `threshold` | `detector.cpp:43` | 灰度 0~255 | 灰度图二值化阈值，比它亮的像素才可能是灯条。场地亮、相机过曝时调高，画面暗时调低。YOLO 类也读这个键，但读进来没用。 |
| `max_angle_error` | `detector.cpp:45` → `:383` | 度 | 灯条偏离竖直方向的角度上限。 |
| `min_lightbar_ratio` / `max_lightbar_ratio` | `:47-48` → `:384` | 比值 | 灯条长度 ÷ 宽度的范围。太小是圆点噪声，太大是细长反光。 |
| `min_lightbar_length` | `:50` → `:385` | 像素 | 灯条最短长度。调大能滤掉远处噪点，也会丢掉远处的真目标。 |
| `min_armor_ratio` / `max_armor_ratio` | `:52-53` → `:398` | 比值 | 两根灯条中心距 ÷ 较长灯条长度。另外 `detector.cpp:543-549` 用写死的 3.0 / 2.5 按这个比值区分大板和小板。 |
| `max_side_ratio` | `:55` → `:399` | 比值 | 较长灯条 ÷ 较短灯条。侧对目标时两根灯条长度差得多，超过就丢弃。 |
| `max_rectangular_error` | `:58` → `:400` | 度 | 灯条方向与两灯条连线的垂直偏差，取两根中较大的那个。 |

后四个是装甲板级判据，只在全图传统检测里用；精修路径只检查灯条级的前五个。

### 2.4 Tracker

| 参数 | 读取位置 | 单位 | 作用与注意 |
|---|---|---|---|
| `min_detect_count` | `tracker.cpp:46` → `:250` | 帧 | 目标刚出现时处于 `detecting` 状态，连续检测到这么多帧才转为 `tracking`。注意 `track()` 只要状态不是 `lost` 就输出目标（`tracker.cpp:136`），所以 **`detecting` 状态下云台已经在跟、也可能开火**。这个参数实际决定的是：新目标在攒够帧数之前，只要漏检一帧就直接丢掉（`tracking` 状态下漏检会进 `temp_lost` 慢慢容忍）。 |
| `max_temp_lost_count` | `:48` → `:285` | 帧 | `temp_lost` 状态下最多容忍连续漏检多少帧，超过就判 `lost`。容忍期间 Tracker 仍输出 EKF 预测的目标，Aimer 照常瞄准，Shooter 照常可能开火。帧数换算成时间要除以实际帧率，100 fps 下 15 帧约 0.15 s。另有一条写死规则：两帧间隔超过 0.1 s 直接判 `lost`（`:76`）。 |
| `outpost_max_temp_lost_count` | `:50` → `:281` | 帧 | 目标是前哨站时换用这个上限。前哨站旋转时装甲板经常被挡，所以放得更宽（75，uav 是 150）。 |
| `image_width` / `image_height`（可选） | `:55-57` | 像素 | 提交 `1f3b4c0`（2026-12-02，「优化 mt_detector 数据竞争与若干性能热点」）新加的读取，原仓库这里写死 1440×1080：有这两个键就用它们算画面中心，否则用默认的 (720, 540)，即 1440×1080 的中心（`tracker.hpp:49`）。画面中心用于「同优先级时选离中心最近的装甲板」。问题是现有 yaml 里这两个键描述的是 **USB 相机**的分辨率（sentry 是 1280×720，uav/mvs 是 640×360），会让主相机的画面中心算错。这几份 yaml 需要另起键名，或者删掉 Tracker 里的这段读取。 |

还有两条写死的丢弃条件：EKF 解出的半径不在 0.05~0.5 m 之间（`target.cpp:357`），或最近一段时间 40% 以上的更新没通过卡方检验（`tracker.cpp:128`）。

### 2.5 Aimer（非 MPC 程序的瞄准）

| 参数 | 读取位置 | 单位 | 作用与注意 |
|---|---|---|---|
| `yaw_offset` | `aimer.cpp:46` → `:180` | 度 | 直接加到输出 yaw 上。yaw 由 `atan2(y, x)` 算出，世界系 y 轴朝左，所以**正值让枪口向左偏**。弹着点固定偏右就加大它。打符的 `buff_aimer.cpp:12` 也读这个键，自瞄和打符共用一个值。 |
| `pitch_offset` | `aimer.cpp:47` → `:183` | 度 | 输出 `pitch = -(弹道仰角 + pitch_offset)`，下位机约定 pitch 向上为负，所以**正值让枪口抬高**。弹着点普遍偏低就加大它。打符同样共用。`standard3.yaml` 的 6.5° 明显偏大，常见原因是弹道模型不含空气阻力（`tools/trajectory.cpp`），或枪管与相机光轴不平行。 |
| `comming_angle` / `leaving_angle` | `aimer.cpp:49-50` | 度 | 本意是小陀螺时只打「转过来」的那块板。但进入小陀螺分支的条件写在 `aimer.cpp:251`：`abs(ekf_x[8]) <= 2 && 非前哨站` 时走普通分支。`ekf_x[8]` 是半径，被 Tracker 限制在 0.5 m 以内，这个条件恒成立。结果是**非前哨站目标永远走普通分支**（在车心方向 ±60° 内选夹角最小的板并锁定，`:261`），前哨站走小陀螺分支但用写死的 70° / 30°（`:291-292`）。**这两个键当前对任何目标都没有作用**。原仓库就是这样，怀疑本意是 `ekf_x[7]`（角速度）。 |
| `decision_speed` | `aimer.cpp:56` → `:85` | rad/s | 目标角速度超过它时用 `high_speed_delay_time`，否则用 `low_speed_delay_time`。Aimer 这里比较的是带符号的角速度，没取绝对值，**反方向旋转的小陀螺永远走低速分支**；Planner 里取了绝对值（`planner.cpp:218`），没有这个问题。 |
| `high_speed_delay_time` / `low_speed_delay_time` | `aimer.cpp:53-54` → `:99` | 秒 | 预测时刻 = 图像时刻 + 实测处理耗时（`now - t`）+ 这个值。也就是说，**流水线耗时已经自动补偿，这里补的是额外的云台响应和发弹延迟**。`standard3.yaml` 填 0.0 表示不做额外补偿。 |
| `left_yaw_offset` / `right_yaw_offset` | `aimer.cpp:58-60` | 度 | 只有 sentry.yaml 有，两个都存在才启用。哨兵有左右两根枪管，下位机在 CAN 帧里告诉视觉当前用哪根（`shoot_mode`），Aimer 用对应的值替换 `yaw_offset`。`sentry`、`sentry_bp`、`sentry_debug` 会用到；`sentry_multithread` 调用的是不带 `shoot_mode` 的重载，用不到。 |

写死的兜底：弹速低于 14 m/s（摩擦轮没转起来时下位机会报 0）时按 23 m/s 算（`aimer.cpp:89`）。

### 2.6 Shooter（开火判定）

| 参数 | 读取位置 | 单位 | 作用 |
|---|---|---|---|
| `first_tolerance` | `shooter.cpp:23` | 度 | 近距离的允许误差 |
| `second_tolerance` | `shooter.cpp:24` | 度 | 远距离的允许误差，一般比近距离小 |
| `judge_distance` | `shooter.cpp:25` | 米 | 远近分界，用 EKF 整车中心的水平距离判断 |
| `auto_fire` | `shooter.cpp:26` | bool | `false` 时只瞄不打 |

开火条件（`shooter.cpp:35-60`，三条同时满足）：本帧指令 yaw 与上一帧指令 yaw 相差小于 2 倍容差（目标没在跳变）；当前云台 yaw 与上一帧指令 yaw 相差小于容差（云台已经跟上）；瞄准点有效。**只检查 yaw，不检查 pitch**。`ascento.yaml` 把两个容差都设成 100°，等于有目标就打。

Shooter 只在 `mt_standard`、`mt_auto_aim_debug`、`uav`、`uav_debug` 和四个 `sentry*` 里真正参与下发。`standard` 构造了 Shooter 却没调用（见 4.1），MPC 程序的开火由 `fire_thresh` 决定。

### 2.7 工业相机

| 参数 | 读取位置 | 作用与注意 |
|---|---|---|
| `camera_name` | `io/camera.cpp:39` | `hikrobot` 或 `mindvision`，其他值抛异常。 |
| `exposure_ms` | `camera.cpp:45` | 曝光时间，毫秒。两个驱动都乘 1000 转成微秒交给 SDK。海康驱动把帧率写死为 150 fps（`hikrobot.cpp:156`），曝光超过约 6.7 ms 时帧率会下降，代码不提示。sentry 用 0.8 ms，uav 用 8 ms。 |
| `gain` | `camera.cpp:54` | **只有海康读**，海康 SDK 的 Gain（dB）。增益同时放大噪声，能靠曝光解决就别加增益。 |
| `gamma` | `camera.cpp:48` | **只有迈德威视读**，乘 100 后交给 `CameraSetGamma`（`mindvision.cpp:128`）。 |
| `vid_pid` | `camera.cpp:49 / 55` | 形如 `2bdf:0001`，十六进制的 USB 厂商号:产品号。**只用于相机掉线时用 libusb 软复位 USB 端口**（`hikrobot.cpp:401`），不用来选择打开哪台相机。两个驱动都只打开枚举到的第一台（`hikrobot.cpp:132`），所以同一台电脑插两台同品牌工业相机时无法指定。 |

迈德威视总是用相机的最大分辨率；海康用相机当前配置的分辨率。

### 2.8 USB 相机与哨兵全向感知

谁会用到：`sentry`、`sentry_debug`、`sentry_multithread` 和 `usbcamera*` 测试。`sentry_bp` 不开 USB 相机，但它构造的 Decider 同样要读 `image_width`、`fov_*`、`new_fov_*`、`mode`，所以这些键也不能少。

| 参数 | 读取位置 | 作用与注意 |
|---|---|---|
| `image_width` / `image_height` | `io/usbcamera/usbcamera.cpp:16-17` | USB 采集分辨率。驱动先读相机的 sharpness 属性来认左右：2 是左、3 是右（`usbcamera.cpp:109-118`），**只有认出左右时才设置分辨率和曝光**。这要求提前在两台相机里分别把 sharpness 设成 2 和 3。这两个键同时被 Tracker 读去算画面中心，见 2.4。 |
| `usb_frame_rate` | `usbcamera.cpp:19` | 采集帧率 |
| `usb_exposure` | `usbcamera.cpp:18` | V4L2 的手动曝光值（多数 UVC 相机单位是 100 µs），注释里的 1~80000 是取值范围 |
| `usb_gamma` / `usb_gain` | `usbcamera.cpp:20-21` | V4L2 的 gamma / gain |
| `new_fov_h` / `new_fov_v` | `decider.cpp:45-46` → `:212, 218` | USB 相机的水平/垂直视场角（度）。Decider 把装甲板在画面里的归一化位置换算成角度：`delta_yaw = ±62 + fov_h/2 − x × fov_h`，62° 是左右相机相对枪口的安装角，写死在代码里。后相机的安装角 170° 和视场 54.2°×44.5° 也写死（`:225`）。 |
| `fov_h` / `fov_v` | `decider.cpp:43-44` | 读了但没用到，起作用的是 `new_fov_*`。 |
| `mode` | `decider.cpp:52` → `:284` | 哨兵选目标的优先级表。`1`：3、4 号最优先，1 号其次，5 号和哨兵第三，2 号工程第四。其他任何值：2 号工程最优先，1 号和 3~5 号第二，哨兵第三。Decider 还会固定排除 5 号、前哨站，以及导航通过 ROS2 告知的无敌目标。 |

### 2.9 标定结果（不要手改）

| 参数 | 读取位置 | 格式 | 含义 |
|---|---|---|---|
| `camera_matrix` | `solver.cpp:79` | 9 个数，行优先 | 内参 `[fx,0,cx, 0,fy,cy, 0,0,1]`，单位像素。由 `calibrate_camera` 产出。 |
| `distort_coeffs` | `solver.cpp:80` | 5 个数 | 畸变 `k1,k2,p1,p2,k3`。标定时固定了 k3（`calibrate_camera.cpp:111`），所以第五个总是 0。 |
| `R_gimbal2imubody` | `solver.cpp:68` | 9 个数，行优先 | 云台系到 IMU 机体系的安装旋转，用于 `R_gimbal2world = Rᵀ · R_imu · R`（`solver.cpp:99`）。IMU 坐标轴和云台对齐（x 前 y 左 z 上）时是单位阵；demo.yaml 的 `diag(-1,-1,1)` 表示 IMU 绕竖直轴转了 180° 安装。这一项要按实际安装手写，是唯一需要人填的旋转。 |
| `R_camera2gimbal` | `solver.cpp:71` | 9 个数，行优先 | 相机系到云台系的旋转，手眼标定产出。 |
| `t_camera2gimbal` | `solver.cpp:72` | 3 个数，米 | 相机光心在云台系里的位置，手眼标定产出（标定程序已把毫米换成米）。 |

打符的 `buff_solver.cpp:30-38` 读同一组键。yaml 里 `# 重投影误差`、`# 相机同理想情况的偏角` 等注释是标定程序打印出来、随结果一起粘贴的，只供参考。各份 yaml 的内参重投影误差：uav 0.103 px，mvs 0.132，ascento 0.149，standard3 0.182，sentry 0.183，example 0.194，demo 0.270，standard4 0.315。**mvs.yaml 的外参是理想值占位**（`[0,0,1,-1,0,0,0,-1,0]` 和 `[0.1, 0, 0.05]`），没有真正标定过。

PnP 用到的装甲板尺寸写死在 `solver.cpp:40-42`：灯条长 56 mm，大板宽 230 mm，小板宽 135 mm。

### 2.10 CAN 通信（CBoard）

| 参数 | 读取位置 | 方向 | 帧内容（`io/cboard.cpp`） |
|---|---|---|---|
| `quaternion_canid` | `cboard.cpp:280` | 下位机 → 视觉 | 四元数 x、y、z、w，各 2 字节有符号整数 ÷ 10000（`:208-211`）。视觉按收到时间排队，`imu_at(t)` 在前后两帧之间球面插值。 |
| `bullet_speed_canid` | `:281` | 下位机 → 视觉 | 字节 0-1 弹速 ÷ 100（m/s）；字节 2 模式（0 空闲、1 自瞄、2 小符、3 大符、4 前哨站）；字节 3 枪管选择（0 左、1 右、2 双）；字节 4-5 `ft_angle` ÷ 10000（`:232-239`）。 |
| `send_canid` | `:282` | 视觉 → 下位机 | 字节 0 是否控制云台，字节 1 是否开火，字节 2-3 yaw × 10000，字节 4-5 pitch × 10000（弧度），字节 6-7 水平距离 × 10000（米）（`:160-165`）。水平距离只有 `mt_*` 会填，2 字节有符号整数乘 10000 后最大只能表示 3.27 m，更远会溢出。 |
| `can_interface` | `:287-291` | — | `can0` / `can1`。接口要先 `ip link set can0 up type can bitrate 1000000`。 |

三个 ID 必须和电控代码一致。现有 yaml 分两组：standard3/4、ascento、demo 用 `0x100 / 0x101 / 0xff`；sentry、uav、mvs、calibration 用 `0x01 / 0x110 / 0xff`。

CBoard 构造时会等到收齐两帧四元数才返回（`cboard.cpp:59`）。程序启动后卡在 `[Cboard] Waiting for q...`，说明 CAN 没收到 IMU 数据，先用 `candump can0` 看总线。

### 2.11 串口云台（Gimbal，MPC 程序用）

| 参数 | 读取位置 | 作用与注意 |
|---|---|---|
| `com_port` | `io/gimbal/gimbal.cpp:31` | 串口设备名，建议用 udev 规则固定成 `/dev/gimbal`。代码没有设置波特率（串口库默认 9600），USB 虚拟串口不受影响；如果下位机走的是真实 UART，需要补 `setBaudrate`。构造时同样会等到收到第一帧数据才返回。 |
| `yaw_kp` / `yaw_kd` / `pitch_kp` / `pitch_kd` | 无 | 只出现在 standard3.yaml，代码不读，是遗留键。 |

协议帧头都是 `'S','P'`，结尾 CRC16。下位机 → 视觉：模式、四元数（wxyz）、yaw/pitch 及其角速度、弹速、累计发弹数。视觉 → 下位机：模式（0 不控制、1 控制、2 控制并开火）、yaw/pitch 的位置、速度、加速度。

### 2.12 MPC 规划（Planner）

谁会用到：`standard_mpc`、`auto_aim_debug_mpc`、`planner_test*`。

| 参数 | 读取位置 | 单位 | 作用 |
|---|---|---|---|
| `fire_thresh` | `planner.cpp:52` → `:191` | **弧度** | 在当前时刻往后 20 ms（写死 2 步）的位置，比较「目标轨迹」与「云台规划轨迹」的 yaw/pitch 偏差，合成误差小于它才开火。0.0035 rad ≈ 0.2°。 |
| `max_yaw_acc` / `max_pitch_acc` | `:255`、`:296` | rad/s² | MPC 控制量（角加速度）的上下限，应按云台电机实际能力设置。 |
| `Q_yaw` / `Q_pitch` | `:256`、`:297` | 2 个数 | 状态权重 `[角度误差, 角速度误差]`。 |
| `R_yaw` / `R_pitch` | `:257`、`:298` | 1 个数 | 控制量（加速度）权重。现有配置 Q = 9e6、R = 1，表示几乎只关心跟上目标角度。 |
| `yaw_offset` / `pitch_offset` | `:50-51` | 度 | 同 Aimer，符号约定一致。 |
| `decision_speed` / `high/low_speed_delay_time` | `:55-57` → `:218` | rad/s、秒 | 预测时刻 = 当前时刻 + 延迟（`plan()` 内部再加子弹飞行时间）。 |

写死的常量（`planner.hpp:28-30`）：步长 10 ms，预测窗口 100 步（1 s），规划线程 10 ms 跑一次。Planner 选离自己最近的那块装甲板，不使用 `comming_angle` / `leaving_angle`。

### 2.13 打符

| 参数 | 读取位置 | 单位 | 作用 |
|---|---|---|---|
| `model` | `tasks/auto_buff/yolo11_buff.cpp:10` | 路径 | 打符模型，固定在 CPU 上推理。 |
| `fire_gap_time` | `buff_aimer.cpp:14` → `:61` | 秒 | 两次开火的最小间隔。检测到换扇叶时不开火，并重新计时。 |
| `predict_time` | `buff_aimer.cpp:15` → `:33` | 秒 | 预测时刻 = 实测处理耗时 + 这个值，之后再加子弹飞行时间。 |
| `yaw_offset` / `pitch_offset` | `buff_aimer.cpp:12-13` | 度 | 与自瞄共用。 |

写死的兜底：弹速低于 10 m/s 时按 24 m/s 算（`buff_aimer.cpp:28`）。

### 2.14 标定专用（calibration.yaml）

| 参数 | 读取位置 | 作用 |
|---|---|---|
| `pattern_cols` / `pattern_rows` | `calibrate_camera.cpp`、`calibrate_handeye.cpp` 等 | 圆点标定板的列数、行数（10 × 7），用对称圆点网格识别（`findCirclesGrid`）。`capture` 预览时把 10 × 7 写死，不读这两个键。 |
| `center_distance_mm` | 同上 | 相邻圆心间距，毫米。 |

### 2.15 读了没用、或根本没人读的键

| 键 | 出现在 | 说明 |
|---|---|---|
| `comming_angle`、`leaving_angle` | 全部机器人配置 | 会被读取，但如 2.5 所述没有作用 |
| `fov_h`、`fov_v` | 有 USB 参数的配置 | 会被读取，但没有使用 |
| `yaw_kp`、`yaw_kd`、`pitch_kp`、`pitch_kd` | standard3 | 完全不读 |
| `new_image_width`、`new_image_height`、`new_usb_exposure` | mvs、uav | 完全不读 |
| `min_spin_speed` | uav | 完全不读 |
| `mode` | uav | uav 程序不构造 Decider，用不到 |
| `detect:` 整块、`aim_time`、`wait_time`、`command_fire_gap` | demo、mvs | 旧版传统打符检测器的参数，现在打符改用 YOLO 模型，这些都不读 |


---

## 三、10 份配置文件各自是干什么的

### 3.1 定位

文件名没有统一规范，下表的「用途」根据文件内容和哪个程序把它当默认值推断，标「推测」的没有代码直接佐证。

| 文件 | 用途 | 相机 | 通信 | 包含的段 | 被谁当默认配置 |
|---|---|---|---|---|---|
| `standard3.yaml` | 3 号步兵 | 海康 | CAN（0x100 组）+ 串口 | 最全：自瞄、MPC、打符、串口都有 | `standard` |
| `standard4.yaml` | 4 号步兵 | 海康 | CAN（0x100 组）+ 串口 | 同 standard3，少了 4 个不读的 PID 键 | — |
| `sentry.yaml` | 哨兵 | 海康主相机 + USB 1280×720@120 | CAN（0x01 组） | 自瞄、USB、左右枪管偏置、哨兵决策；**没有串口、MPC、打符** | 4 个 `sentry*`、`mt_auto_aim_debug`、`auto_aim_debug_mpc`、`auto_buff_test`、`camera_detect_test`、`detector_video_test`、`gimbal_response_test`、`usbcamera*` |
| `uav.yaml` | 无人机 | 迈德威视 + USB 640×360 | CAN（0x01 组） | 自瞄（CPU 推理）、USB、打符 | `uav`、`uav_debug` |
| `ascento.yaml` | 推测是轮腿/平衡步兵（Ascento 是一种轮腿机器人） | 海康 | CAN（0x100 组）+ 串口 | 自瞄、打符；`use_traditional: false`；两个开火容差都是 100°，有目标就打 | `camera_thread_test` |
| `demo.yaml` | 回放 `assets/demo` 录像用 | 海康 | CAN + 串口 | 自瞄、MPC、旧版打符参数；CPU 推理；IMU 装反（`R_gimbal2imubody = diag(-1,-1,1)`） | `auto_aim_test` |
| `mvs.yaml` | 推测给 `minimum_vision_system`（简称 MVS）用 | 海康 + USB | CAN（0x01 组） | 自瞄、USB、哨兵决策；**外参是理想值占位，没标定过** | — |
| `example.yaml` | 早期模板 | 迈德威视 + USB | CAN | 缺 `use_roi`、`decision_speed`、两个延迟、`outpost_max_temp_lost_count`，**几乎所有程序都跑不起来** | — |
| `calibration.yaml` | 标定专用 | 海康 | CAN（0x01 组） | 标定板尺寸、相机、CAN | `capture`、3 个 `calibrate_*` |
| `camera.yaml` | 哨兵后置相机 | 迈德威视 | — | 只有相机 4 个键 | `camera_test`；`sentry`、`sentry_bp`、`sentry_debug`、`multi_usbcamera_test` 在代码里写死这个路径 |

还有两个默认值指向**不存在**的文件：`cboard_test` 默认 `configs/standard.yaml`，`handeye_test` 默认 `configs/handeye.yaml`。这两个程序必须手动传配置。

### 3.2 各车实际取值对比

| 参数 | standard3 | standard4 | sentry | uav | ascento | demo | mvs |
|---|---|---|---|---|---|---|---|
| `enemy_color` | red | red | blue | red | blue | blue | blue |
| `device` | GPU | GPU | GPU | CPU | GPU | CPU | GPU |
| `use_traditional` | true | true | true | true | false | true | true |
| `exposure_ms` | 2.5 | 2 | 0.8 | 8 | 2 | 2 | 2 |
| `gain` / `gamma` | 16.9 | 16 | 16.9 | γ 0.6 | 16 | 16 | 16 |
| `max_temp_lost_count` | 15 | 15 | 25 | 15 | 15 | 15 | 15 |
| `outpost_max_temp_lost_count` | 75 | 75 | 75 | 150 | 75 | 75 | 75 |
| `yaw_offset`（°） | 2 | -2 | -0.8 | 0 | 1.5 | -1 | -2.5 |
| `pitch_offset`（°） | 6.5 | 0 | -1 | 1.5 | -0.5 | -1.4 | 0 |
| `decision_speed`（rad/s） | 7 | 8 | 10 | 12 | 7 | 8 | 7 |
| `high_speed_delay_time`（s） | 0 | 0.015 | 0.026 | 0.005 | 0.05 | 0.03 | 0.066 |
| `low_speed_delay_time`（s） | 0 | 0.015 | 0.01 | 0.005 | 0.015 | 0.015 | 0.015 |
| `first_tolerance`（°） | 3 | 3 | 5 | 2 | 100 | 3 | 3 |
| `second_tolerance`（°） | 2 | 2 | 2 | 0.8 | 100 | 2 | 2 |
| `judge_distance`（m） | 2 | 2 | 3 | 0.5 | 2 | 2 | 2 |
| CAN ID（四元数/弹速/下发） | 0x100/0x101/0xff | 同左 | 0x01/0x110/0xff | 同 sentry | 0x100 组 | 0x100 组 | 0x01 组 |
| 内参 fx（px） | 1785 | 1852 | 2415 | 2925 | 1775 | 1818 | 1777 |
| `fire_gap_time`（s） | 0.7 | 0.52 | — | 0.6 | 0.52 | — | — |

从对比里能看出几点：

- 所有配置都选 `yolov5`，所以 yolov8、yolo11 两套实现目前没有车在用。
- `yaw_offset`、`pitch_offset`、两个延迟每台车都不一样，这些是实弹调出来的，换车必须重调，不能照抄。
- sentry 和 uav 的 fx 明显更大，多半换了焦距更长的镜头：视场更窄，远处目标在画面里更大。
- uav 的 `judge_distance` 只有 0.5 m，远距离容差 0.8°，开火判定最严。

---

## 四、可执行文件逐个说明

### 4.0 命令行写法（容易踩的坑）

所有程序都用 OpenCV 的 `cv::CommandLineParser` 解析参数，规则如下（已对照 OpenCV 4.x 源码 `command_line_parser.cpp` 确认）：

- **位置参数**直接写：`./build/standard configs/standard3.yaml`。
- **带名字的选项必须用等号**：`-c=configs/demo.yaml` 或 `--config-path=configs/demo.yaml`。写成 `-c configs/demo.yaml`（空格隔开）时，`c` 的值会变成字符串 `"true"`，后面的路径被当成下一个位置参数，结果是去打开名为 `true` 的配置文件，程序报 `bad file` 后退出。
- 开关型选项单独写即可：`-d`（显示画面）、`-t`（用传统法）、`-f`（允许开火）。
- `-h` 打印该程序的全部参数和默认值，拿不准时先跑一遍。

下面表格里「配置怎么传」一列：**位置**表示直接写路径，**`-c=`** 表示必须用等号选项。

所有程序都要在**仓库根目录**下运行（`./build/xxx`），因为配置、模型和 `configs/camera.yaml` 都是相对路径。

### 4.1 上车主程序（src/，13 个）

| 程序 | 默认配置 | 通信 | 检测器 | 线程 | 按模式切换 | 会开火 | 说明 |
|---|---|---|---|---|---|---|---|
| `standard` | `standard3.yaml` | CAN | YOLO | 单线程 | **否** | **否** | 最简单的自瞄链路（见 1.4）。读了 `cboard.mode` 但只打印日志，任何模式下都在自瞄，没有打符分支。构造了 Shooter 却没调用，Aimer 返回的 `shoot` 恒为 false（`aimer.cpp:184`），**所以这个程序只瞄不打**。适合学习主链路，不适合上场。 |
| `mt_standard` | 无，必须传 | CAN | 多线程 YOLO | 3 个 | 是 | 是 | 步兵的完整版。采集线程只在自瞄模式下取图并提交异步推理；主线程做后处理、PnP、跟踪；CommandGener 线程每 2 ms 取最新目标做瞄准和开火判定再下发，目标超过 0.2 s 没更新就停止下发。小符/大符模式在主线程里同步跑打符。空闲和前哨站模式什么都不做。 |
| `standard_mpc` | 无，必须传 | 串口 | YOLO（弹窗） | 2 个 | 是 | 是（`fire_thresh`） | 串口云台 + MPC 版本。主线程检测和跟踪，规划线程每 10 ms 用 Planner 算一条带速度、加速度的轨迹下发；打符用 `mpc_aim`。**无条件录像**到 `records/`。YOLO 以调试模式构造会弹窗，但主循环没有 `waitKey`，窗口不会刷新；没有显示器时 `imshow` 会报错退出。只有下位机支持串口协议的车能用。 |
| `mt_auto_aim_debug` | `sentry.yaml` | CAN | 多线程 YOLO | 3 个 | 否 | **是** | `mt_standard` 自瞄部分的调试版：弹出检测框和重投影画面，向 PlotJuggler 发曲线。不看模式、一直自瞄，**Shooter 正常工作，会实弹开火**。 |
| `auto_aim_debug_mpc` | `sentry.yaml`（**跑不起来**） | 串口 | YOLO | 2 个 | 否 | 是 | `standard_mpc` 自瞄部分的调试版，加重投影画面和曲线。默认的 sentry.yaml 缺 `com_port` 和 MPC 参数，要手动传 standard3/4。 |
| `auto_buff_debug` | 无 | CAN | 打符 YOLO | 单线程 | 否 | 是 | 只跑打符，画面加曲线。**小符写死**（`auto_buff_debug.cpp:62`），调大符要把第 62、63 行的注释互换后重新编译。 |
| `auto_buff_debug_mpc` | 无 | 串口 | 打符 YOLO | 单线程 | 否 | 是 | 打符 + MPC 的调试版，同样写死小符。 |
| `uav` | `uav.yaml` | CAN | **传统灯条法** | 单线程 | 是 | 是 | 无人机完整版。自瞄和前哨站模式走传统 Detector，小符/大符走打符链路。Detector 默认调试模式，每帧调用 `imshow` 却没有 `waitKey`，需要显示环境。 |
| `uav_debug` | `uav.yaml` | CAN | 传统灯条法 | 单线程 | 否 | 是 | `uav` 自瞄部分的调试版。额外构造了一个 YOLO 但从不使用，白白多加载一次模型。 |
| `sentry` | `sentry.yaml` | CAN + ROS2 | YOLO | 单线程 | 否 | 是 | 哨兵主程序。主相机正常自瞄；Tracker 丢失目标时，每帧轮流读一路副相机（左 USB、右 USB、后置迈德威视），发现敌人就把云台转过去。用 ROS2 从导航接收「当前无敌的敌人」并过滤掉，再把目标位置发回导航。 |
| `sentry_bp` | `sentry.yaml` | CAN + ROS2 | YOLO | 单线程 | 否 | 是 | `sentry` 去掉两路 USB 相机的版本，丢失目标时只看后置相机。USB 相机掉线或带宽不够时用。同样需要 ROS2 才能编译。 |
| `sentry_debug` | `sentry.yaml` | CAN + ROS2 | YOLO | 单线程 | 否 | 是 | `sentry` 加可视化，另外订阅导航的 `autoaim_target` 话题，只保留导航指定的目标。 |
| `sentry_multithread` | `sentry.yaml` | CAN + ROS2 | YOLO × 5 | 1 + 4 个 | 否 | 是 | 4 路 USB 相机（video0/2/4/6）各开一个线程、各加载一份 YOLO 并行推理。Tracker 多了 `switching` 状态：副相机发现更高优先级的目标时，主动把云台转过去。**无条件录像**。 |

ROS2 话题：发布 `auto_aim_target_pos`，类型是 `std_msgs/String`，内容是逗号分隔的 `x,y,1,编号+1`（目标装甲板在云台系下的 x、y，单位米；没有目标时全 0）。订阅 `enemy_status` 和 `autoaim_target`（`sp_msgs` 自定义消息）。

### 4.2 标定工具（calibration/，5 个）

标定流程按顺序是：`capture` 采图 → `calibrate_camera` 得内参 → 把内参贴进配置 → `calibrate_handeye` 或 `calibrate_robotworld_handeye` 得外参 → 用 `handeye_test` 验证。

| 程序 | 配置怎么传 | 需要硬件 | 做什么 |
|---|---|---|---|
| `capture` | 位置，默认 `calibration.yaml` | 相机 + CAN（要 IMU 四元数） | 实时显示画面，叠加 IMU 欧拉角和圆点板识别结果（10 × 7 写死）。按 `s` 把当前帧存成 `N.jpg`、对应四元数（wxyz）存成 `N.txt`，按 `q` 退出。`-o=` 指定输出目录，默认 `assets/img_with_q`。叠加的欧拉角可以用来确认 IMU 轴向、检查零漂。 |
| `calibrate_camera` | `-c=`，默认 `calibration.yaml` | 无 | 从输入目录读 `1.jpg、2.jpg…` 直到缺号，逐张识别对称圆点网格，**每张都要按任意键继续**。最后打印 `camera_matrix`、`distort_coeffs` 和重投影误差，复制进目标 yaml。 |
| `calibrate_handeye` | `-c=` | 无 | 读同一批图和四元数，用配置里的内参对每张图做 PnP，再用 OpenCV `calibrateHandEye` 解相机到云台的外参。打印 `R_gimbal2imubody`、`R_camera2gimbal`、`t_camera2gimbal` 和相机相对理想安装的偏角。**配置里必须已有内参**：现有 `calibration.yaml` 没有 `camera_matrix`，直接跑会失败，要先把上一步的结果贴进去。同样每张图都要按键继续。 |
| `calibrate_robotworld_handeye` | `-c=` | 无 | 输入与上一个相同，改用 `calibrateRobotWorldHandEye`，同时解出标定板在世界系里的位置，多打印「标定板到世界原点的水平距离」和「标定板偏角」两行注释（standard3.yaml 里那两行就是它产出的）。两种手眼标定都要求采图时标定板固定不动、只转云台。 |
| `split_video` | 位置参数是录像路径（不带扩展名） | 无 | 从 `records/` 里的 `xxx.avi + xxx.txt` 截取 `-s=` 到 `-e=` 帧，另存为 `-p=` 指定的新一对文件，方便把一段问题录像单独拿出来回放。 |

### 4.3 测试程序（tests/，21 个）

**不需要任何硬件，可以在笔记本上跑**

| 程序 | 配置怎么传 | 做什么 |
|---|---|---|
| `auto_aim_test` | `-c=`，默认 `demo.yaml` | 回放录像，跑 YOLO → Solver → Tracker → Aimer 整条自瞄链路，不下发。位置参数是**不带扩展名**的录像路径，默认 `assets/demo/demo`（读 `.avi` 和每行 `t w x y z` 的 `.txt`）。弹速固定 27 m/s，处理耗时按写死的 5 ms 算（再加配置里的延迟），开火按「yaw 变化小于 2°」简单判断。每帧打印各模块耗时，弹出重投影画面，曲线发给 PlotJuggler。readme 的 demo 就是这个。`-s=`、`-e=` 指定起止帧。 |
| `auto_buff_test` | `-c=`，默认 `sentry.yaml`（**跑不起来**） | 回放录像跑打符链路（大符），弹速固定 22 m/s。sentry.yaml 没有打符参数，要传 `-c=configs/standard3.yaml`，录像路径也必须给。 |
| `detector_video_test` | `-c=`，默认 `sentry.yaml` | 回放 avi（这里要写**带扩展名**的完整路径），只跑检测，弹出检测框，把第一个装甲板四个角点的像素坐标发给 PlotJuggler，用来看角点抖动。加 `-t` 改用传统法全图检测。 |
| `planner_test_offline` | 位置，必须传 | 构造一个虚拟目标（距离 `-d=` 米、转速 `-w=` rad/s），每 10 ms 跑一次 MPC，只画曲线，不连云台。调 `Q/R/max_acc` 时先用它。 |
| `publish_test` / `subscribe_test` / `topic_loop_test` | 无 | ROS2 话题自测：每秒发一次假目标；打印收到的无敌名单；自发自收 `enemy_status` 看链路是否通。需要 ROS2 环境。 |

**只需要相机**

| 程序 | 配置怎么传 | 做什么 |
|---|---|---|
| `camera_test` | `-c=`，默认 `camera.yaml` | 打开工业相机，打印帧率，加 `-d` 显示画面。确认相机、曝光是否正常的第一步。 |
| `camera_detect_test` | 位置，默认 `sentry.yaml` | 相机 + YOLO（加 `-t` 用传统法），弹出检测框，打印检测耗时折算的帧率。 |
| `camera_thread_test` | 位置，默认 `ascento.yaml` | 实验性质：建 8 个 YOLO 实例放进线程池并行检测，曲线显示帧率和检测数。8 个实例都以调试模式构造，会在工作线程里调用 `imshow`。OpenCV 的界面函数不保证线程安全，容易崩溃。 |
| `usbcamera_test` | 位置，默认 `sentry.yaml` | 打开一路 USB 相机（`-n=video0`），打印帧率，`-d` 显示。 |
| `multi_usbcamera_test` | 位置，默认 `sentry.yaml` | 同时打开 video0、video2 和 `camera.yaml` 里的工业相机，测三路一起采集的帧率。 |
| `usbcamera_detect_test` | 位置，默认 `sentry.yaml` | 一路 USB 相机 + YOLO 检测。 |

**需要下位机或额外硬件**

| 程序 | 配置怎么传 | 硬件 | 做什么 |
|---|---|---|---|
| `cboard_test` | 位置，默认 `configs/standard.yaml`（**文件不存在**） | CAN | 持续打印 IMU 欧拉角和弹速。必须手动传配置，如 `./build/cboard_test configs/standard3.yaml`。程序卡在 `Waiting for q...` 说明没收到 IMU 帧。 |
| `gimbal_test` | 位置，必须传 | 串口 | 让云台转到 yaw = 1 rad（约 57°）、pitch = 0，画出云台角度、角速度、弹速、发弹计数。加 `-f` 后每约 1 s 开火约 0.2 s，并打印从下达开火到计数增加的延迟。 |
| `fire_test` | 位置，必须传 | 串口 | 云台保持 yaw = pitch = 0，每 1.6 s 发一次开火指令，测发射机构。 |
| `gimbal_response_test` | 位置，默认 `sentry.yaml` | CAN | 先归零并等 5 s，再按 `-m=` 给云台发测试信号：`triangle_wave`（默认，从 0 匀速转到 `-a=` 度再跳回）、`step`（每约 2.7 s 累加一个 `-a=` 度的阶跃）、`circle`（yaw 做幅值 7°、周期 4 s 的正弦，pitch 在 18° 附近做同样的正弦并错开 90° 相位，枪口画圆）。`-x=yaw/pitch` 只对三角波有效，阶跃只动 yaw，而且角度一直累加不回零。注意这个程序里的 `-c=` 是三角波周期（秒，默认 0.2），不是配置路径；配置用位置参数传。曲线对比指令角和实际角，用来调下位机的云台 PID、估计响应延迟。 |
| `planner_test` | 位置，必须传 | 串口 | 和 `planner_test_offline` 一样的虚拟目标，但把 MPC 轨迹真的发给云台，可能开火。用来看云台能否跟上规划轨迹。 |
| `handeye_test` | `-c=`，默认 `configs/handeye.yaml`（**文件不存在**） | 相机 + CAN | 在云台下方 `height` 米的地面上虚拟一片间距 `grid_size` 米的网格点（前后各 `grid_num` 行，左右共 `grid_num` 列），按当前 IMU 姿态投影到画面上（加 `-d` 显示）。转动云台时网格点如果钉在地面不动，说明内外参和时间对齐都对。`delay`（毫秒）用来补偿图像与 IMU 的时间差。这四个键没有任何现成 yaml 提供，要复制一份车的配置再补上。 |
| `minimum_vision_system` | 位置，必须传 | 相机 + 达妙 IMU | 不接下位机的桌面版自瞄：姿态来自串口达妙 IMU（写死 `/dev/ttyACM0`、921600），跑多线程检测 + 跟踪 + 瞄准 + 开火判定，只显示画面、不下发。弹速固定 22 m/s。 |
| `dm_test` | 无 | 达妙 IMU | 持续打印达妙 IMU 的欧拉角。 |

### 4.4 会让云台动或开火的程序

下面这些程序一启动就会控制云台，有些会实弹发射。运行前确认枪口方向没有人，必要时先断摩擦轮电源：

`mt_standard`、`standard_mpc`、`mt_auto_aim_debug`、`auto_aim_debug_mpc`、`auto_buff_debug`、`auto_buff_debug_mpc`、`uav`、`uav_debug`、四个 `sentry*`（以上都会开火）；`gimbal_test`（加 `-f` 开火）、`fire_test`（开火）、`gimbal_response_test`（只动云台）、`planner_test`（可能开火）。

`standard` 会控制云台但不开火。`mt_auto_aim_debug` 和 `uav_debug` 名字里有 debug，但同样会实弹开火。

---

## 五、哪份配置能给哪个程序用

### 5.1 兼容矩阵

做法：列出每个程序构造的模块，汇总这些模块会读的键，再用脚本检查每份 yaml 是否全都有（相机按 `camera_name` 分别检查 `gain` / `gamma`；模型按 `yolo_name` 检查对应的 `*_model_path`）。✓ 表示所有必需键都在，✗ 表示至少缺一个，启动时就会退出或抛异常。

✓ 只说明「键齐全、能启动」，不代表参数对这台车正确。例如用 standard3.yaml 跑 `uav`，键是齐的，但标定和偏置都是步兵的。

| 程序 | standard3 | standard4 | sentry | uav | ascento | demo | mvs | example | calibration | camera |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `standard` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `mt_standard` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `standard_mpc` | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `auto_aim_debug_mpc` | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| `mt_auto_aim_debug` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `auto_buff_debug` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `auto_buff_debug_mpc` | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `uav` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `uav_debug` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `sentry` / `sentry_debug` / `sentry_multithread` | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| `sentry_bp` | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| `capture` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| `calibrate_camera` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ |
| `calibrate_handeye` / `calibrate_robotworld_handeye` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `auto_aim_test` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `auto_buff_test` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `camera_detect_test` / `detector_video_test` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `camera_test` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cboard_test` / `gimbal_response_test` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| `gimbal_test` / `fire_test` | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| `planner_test` / `planner_test_offline` | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| `usbcamera_test` / `multi_usbcamera_test` | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ |
| `usbcamera_detect_test` | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| `minimum_vision_system` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `handeye_test` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

### 5.2 常见的 ✗ 是缺了什么

| 组合 | 缺的键 | 怎么补 |
|---|---|---|
| sentry / mvs / demo 跑任何带打符的程序（`mt_standard`、`uav`、`auto_buff_*`） | `model`、`fire_gap_time`（sentry 还缺 `predict_time`） | 从 standard3.yaml 复制打符段 |
| sentry / uav / mvs 跑串口程序 | `com_port` | 加 `com_port: "/dev/gimbal"` |
| 非 standard3/4、demo 跑 MPC 程序 | `fire_thresh`、`max_*_acc`、`Q_*`、`R_*` | 从 standard3.yaml 复制 planner 段 |
| 步兵配置跑 `sentry*` 或 USB 测试 | `image_width/height`、`usb_*`、`new_fov_*`、`fov_*`、`mode` | 从 sentry.yaml 复制 USB 与 decider 段。注意 2.4 提到的 Tracker 画面中心问题 |
| example.yaml 跑自瞄 | `use_roi`、`decision_speed`、两个延迟、`outpost_max_temp_lost_count` | 不建议再用这份，直接基于 standard3 改 |
| 任何车的配置跑 `calibrate_*` | `pattern_cols`、`pattern_rows`、`center_distance_mm` | 用 calibration.yaml，手眼标定前再贴入内参 |
| 任何配置跑 `handeye_test` | `height`、`grid_num`、`grid_size`、`delay` | 复制车的配置后补这四个键 |

新车建配置的稳妥做法：**复制 standard3.yaml**（它的键最全，13 个上车程序里只有哨兵类缺键），改 `enemy_color`、相机、CAN ID，重新标定替换四个标定项，`yaw_offset`、`pitch_offset`、两个延迟先置 0 再实弹调。

---

## 六、与《培训_第二周》文档的出入

《培训_第二周_部署与代码结构.md》第二节（冒烟测试）、第四节（参数）、第五节（可执行文件）有以下几处和代码对不上，以本文为准：

| 培训文档原文 | 实际情况 | 依据 |
|---|---|---|
| `min_confidence`「调太低 → 误检多」 | YOLO 路径还有写死的 0.7 门限，调到 0.7 以下没有效果 | `yolov5.hpp:62`、`yolov5.cpp:213` |
| `use_traditional`「关掉后只剩神经网络，逆光/过曝时更脆」 | 它只在 YOLO 框内精修角点，不增加也不减少检测结果；影响的是 PnP 精度 | `yolov5.cpp:319` |
| `classify_model`「YOLO 路径不加载它了」 | yolov5、yolov8 都会通过内部的 Detector 加载它；只有 yolo11 不加载 | `yolov5.cpp:36`、`detector.cpp:38` |
| `comming_angle` / `leaving_angle`「选出命中窗口最长的板」 | 判断条件用错了状态量，这两个键对任何目标都不生效 | `aimer.cpp:251, 291` |
| `high_speed_delay_time`「步兵配 0 等于没补偿」 | 流水线耗时由 `now - t` 自动补偿，这个值只是额外的云台和发弹延迟；配 0 表示没有额外补偿 | `aimer.cpp:99` |
| `gain`「模拟增益」（未说明属于哪种相机） | 只有海康读 `gain`，只有迈德威视读 `gamma`。换相机品牌时要换键，缺键会直接退出 | `camera.cpp:48, 54` |
| `vid_pid`「用于区分同型号多台相机」 | 只用于掉线时 USB 软复位；两个驱动都只打开第一台相机 | `hikrobot.cpp:132, 401` |
| `yaw_kp/kd`、`pitch_kp/kd`「视觉端自带 PID 的增益」 | 代码完全不读这四个键 | 全仓库搜索无读取 |
| `aim_time`「从决策到命中的时间估计」、`command_fire_gap`「指令层面的发弹间隔」、`detect:`「检测相关的一组子参数」 | 这些都是旧版打符的参数，代码都不读 | 全仓库搜索无读取 |
| ROI「`use_roi: false` 但值仍然配了，调试时直接打开就能用」 | 单线程 YOLO 打开可以；`mt_*` 和 `minimum_vision_system` 打开后所有角点会整体错位 | 见 2.2 |
| `mode`「决策器工作模式」 | 具体是哨兵选目标的优先级表，1 是步兵优先，其他值是工程优先；uav.yaml 里的 `mode` 用不到 | `decider.cpp:284` |
| `min_spin_speed`「无人机判定高速自旋的门限」 | 代码不读 | 全仓库搜索无读取 |
| 「`mt_standard` 实际比赛用的就是这个」 | 仓库里找不到能证实的地方；比赛实际用哪个取决于 watchdog.sh，而这个文件不在仓库里 | `.gitignore` |
| `standard`「步兵/英雄主力程序」 | 它不按模式切换、不开火，不适合上场 | `standard.cpp:102-135` |
| `sentry_bp`「CAN」，`sentry_debug`、`sentry_multithread`「ROS2」 | 四个 `sentry*` 都是 CAN 发指令 + ROS2 与导航通信，都要 ROS2 才能编译 | `CMakeLists.txt:112-117`、各文件 `io::CBoard` 构造处 |
| `uav`、`uav_debug`「串口」；4.10「Gimbal（串口，无人机/MPC 版本）」 | 两个无人机程序都走 CAN（`io::CBoard`），用串口的只有三个 `*_mpc` 程序和 `gimbal_test`、`fire_test`、`planner_test` | `uav.cpp:66`、`uav_debug.cpp:56` |
| 冒烟测试 `./build/detector_video_test assets/demo/demo.avi -c configs/sentry.yaml` | `-c` 后面要用等号：`-c=configs/sentry.yaml`，否则会去打开名为 `true` 的配置文件 | 见 4.0 |
| `./build/standard --help` 作为冒烟测试 | `--help` 只打印用法后退出，不会构造任何模块，验证不了依赖和模型 | `standard.cpp` |

---

## 附：建议的上手顺序

1. 无硬件：`./build/auto_aim_test`（默认读 demo 录像和 demo.yaml），对照本文 1.4 看每个模块的输出。
2. 接相机：`./build/camera_test -c=configs/xxx.yaml -d` 调曝光 → `./build/camera_detect_test configs/xxx.yaml` 看检测框。
3. 接下位机：`./build/cboard_test configs/xxx.yaml`，确认 IMU 角度随云台转动、弹速正常。
4. 标定：`capture` → `calibrate_camera` → `calibrate_handeye` → `handeye_test` 验证。
5. 不开火联调：把 `auto_fire` 设成 `false` 后跑 `mt_auto_aim_debug`，看云台是否跟得上、PlotJuggler 曲线是否平滑。
6. 实弹调 `yaw_offset`、`pitch_offset`、延迟，最后切到 `mt_standard`（或串口车用 `standard_mpc`）。
