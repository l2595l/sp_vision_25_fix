// ============================================================================
// img_tools.cpp —— 绘图封装实现
//
// 四个函数都只有一两行，本质是「换个名字调 OpenCV」。
// 这里唯一值得说的是 draw_points 用 drawContours 的副作用（见下）。
// ============================================================================

#include "img_tools.hpp"

namespace tools
{
// cv::circle 的最后一个参数 -1 表示**填充**（实心圆），正数表示线宽（空心）。
void draw_point(cv::Mat & img, const cv::Point & point, const cv::Scalar & color, int radius)
{
  cv::circle(img, point, radius, color, -1);
}

// 用 drawContours 画「一条轮廓」。
//
// ⚠️ 两个副作用要注意：
//   1) drawContours 会把点序列**首尾相连**（闭合）。所以传 4 个角点会画出闭合四边形，
//      这是想要的效果；但如果只想画折线（不闭合），这个函数做不到。
//   2) contours 参数类型是 vector<vector<Point>>，所以这里构造了一个临时嵌套 vector。
//      每调用一次就分配一次——在 130fps 的热路径上（每帧画 8 个装甲板）是 1000+ 次/秒的
//      小分配。可以改成一个复用的静态容器，或者直接用 cv::polylines（不需要嵌套）。
//      cv::polylines 更直接，且支持 isClosed 参数控制闭合。
void draw_points(
  cv::Mat & img, const std::vector<cv::Point> & points, const cv::Scalar & color, int thickness)
{
  std::vector<std::vector<cv::Point>> contours = {points};
  cv::drawContours(img, contours, -1, color, thickness);
}

// Point2f → Point 的转换用**强转**（隐式截断，不是四舍五入）。
// 所以 3.9 会变成 3，而不是 4——画图差 1 像素看不出来，
// 但如果拿它算 IoU 之类就会偏。
void draw_points(
  cv::Mat & img, const std::vector<cv::Point2f> & points, const cv::Scalar & color, int thickness)
{
  std::vector<cv::Point> int_points(points.begin(), points.end());
  draw_points(img, int_points, color, thickness);
}

// 固定用 FONT_HERSHEY_SIMPLEX。想要中文必须换 FreeType（OpenCV 的 putText 不支持中文），
// 这也是为什么全项目的调试信息都是英文/数字。
void draw_text(
  cv::Mat & img, const std::string & text, const cv::Point & point, const cv::Scalar & color,
  double font_scale, int thickness)
{
  cv::putText(img, text, point, cv::FONT_HERSHEY_SIMPLEX, font_scale, color, thickness);
}

}  // namespace tools
