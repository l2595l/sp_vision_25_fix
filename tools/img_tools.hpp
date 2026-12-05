// ============================================================================
// img_tools.hpp —— 几个绘图封装
//
// 存在的意义：把「画点/画多边形/写字」这几个高频操作收敛成一行调用，
// 免得每个调试函数里都出现 cv::circle / cv::drawContours / cv::putText。
//
// 注意这是 tools 层，被 tasks 和 io 都引用，所以它**不能依赖业务类型**——
// 参数全是 cv::Point / cv::Scalar，没有 Armor / FanBlade。这个边界划得清楚。
//
// ⚠️ 所有函数都是**原地修改 img**（第一参数是非 const 引用）。
//    在热路径上要注意：这些绘制并不便宜（cv::putText 尤其），
//    而且会污染传进来的图——如果调用方之后还要用这张图做检测，就会受影响。
// ============================================================================

#ifndef TOOLS__IMG_TOOLS_HPP
#define TOOLS__IMG_TOOLS_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace tools
{
// 画一个实心圆。默认红色（BGR 里 {0,0,255}）、半径 3。
// 注意默认参数是 `{0, 0, 255}`，即**红色**（OpenCV 是 BGR 顺序）。
void draw_point(
  cv::Mat & img, const cv::Point & point, const cv::Scalar & color = {0, 0, 255}, int radius = 3);

// 把一串点按顺序连成多边形（**闭合**，因为 drawContours 默认闭合）。
// 用于画装甲板的 4 个角点、扇叶的轮廓。
// 注意 thickness 是线宽，默认 2。
void draw_points(
  cv::Mat & img, const std::vector<cv::Point> & points, const cv::Scalar & color = {0, 0, 255},
  int thickness = 2);

// Point2f 重载：内部**强制截断**成整数点（见 .cpp），
// 所以亚像素精度会丢。画图无所谓，但如果拿它做几何计算就不行。
void draw_points(
  cv::Mat & img, const std::vector<cv::Point2f> & points, const cv::Scalar & color = {0, 0, 255},
  int thickness = 2);

// 写文字。默认**黄色**（{0,255,255} 在 BGR 里是黄）、字号 1.0、线宽 2。
// point 是文字的**左下角基线起点**（cv::putText 的约定），不是左上角——
// 这是写多了才发现的一个细节，画在框上方时 y 要减一点。
void draw_text(
  cv::Mat & img, const std::string & text, const cv::Point & point,
  const cv::Scalar & color = {0, 255, 255}, double font_scale = 1.0, int thickness = 2);

}  // namespace tools

#endif  // TOOLS__IMG_TOOLS_HPP
