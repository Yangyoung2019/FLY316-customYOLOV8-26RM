// Native postprocessing for the FLY316 [N,21] model output.
// Only primitive buffers cross the ABI. Python and native OpenCV can differ in version.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

namespace {
using Row = std::array<float, 21>;
using Quad = std::array<cv::Point2f, 4>;

struct Box {
    float left, top, right, bottom;
    float area() const { return (right - left) * (bottom - top); }
};

struct Board {
    Row row;
    Box box;
};

bool decode(const float* src, int width, int height, float sx, float sy,
            float pad_x, float pad_y, float threshold, Board& board) {
    if (!std::all_of(src, src + 21, [](float v) { return std::isfinite(v); })) return false;
    if (1.f / (1.f + std::exp(-src[8])) < threshold) return false;

    std::copy_n(src, 21, board.row.begin());
    Quad xy, edge;
    Box& box = board.box;
    box = {float(width), float(height), 0.f, 0.f};
    for (int i = 0; i < 4; ++i) {
        const float x = (src[2*i] - pad_x) / sx;
        const float y = (src[2*i+1] - pad_y) / sy;
        if (!(x >= 0 && x <= width && y >= 0 && y <= height)) return false;
        board.row[2*i] = x;
        board.row[2*i+1] = y;
        xy[i] = {x, y};
        box.left   = std::min(box.left, x);
        box.top    = std::min(box.top, y);
        box.right  = std::max(box.right, x);
        box.bottom = std::max(box.bottom, y);
    }
    // LT, LB, RB, RT must form a convex, correctly oriented quadrilateral.
    for (int i = 0; i < 4; ++i) edge[i] = xy[(i+1)%4] - xy[i];
    for (int i = 0; i < 4; ++i) {
        const auto a = edge[i], b = edge[(i+1)%4];
        if (a.x * b.y - a.y * b.x >= 0.f) return false;
    }
    const auto right = edge[1] - edge[3], down = edge[0] - edge[2];
    return right.x + down.y > std::abs(right.y - down.x);
}

bool suppressed(const Box& a, const Box& b) {
    const float w = std::min(a.right, b.right) - std::max(a.left, b.left);
    const float h = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    if (w <= 0 || h <= 0) return false;
    const float intersection = w * h;
    return intersection / (a.area() + b.area() - intersection) > .5f;
}

std::vector<Board> select(std::vector<Board>& candidates) {
    std::stable_sort(candidates.begin(), candidates.end(), [](const Board& a, const Board& b) {
        return a.row[8] > b.row[8];
    });
    std::vector<Board> kept;
    for (const Board& candidate : candidates) {
        if (std::none_of(kept.begin(), kept.end(), [&](const Board& prev) {
                return suppressed(candidate.box, prev.box);
            })) kept.push_back(candidate);
    }
    std::stable_sort(kept.begin(), kept.end(), [](const Board& a, const Board& b) {
        if (a.box.left != b.box.left) return a.box.left < b.box.left;
        return a.box.top < b.box.top;
    });
    return kept;
}

// BGR: blue, red, gray and purple. Keep the numbers separate from the lamps.
const cv::Scalar colors[] = {{255,124,30}, {55,60,255}, {192,192,192}, {255,100,191}};
const cv::Scalar dark(26,17,12), white(255,255,255);

cv::Point pixel(float x, float y, const cv::Mat& frame) {
    return {std::clamp(cvRound(x), 0, frame.cols - 1),
            std::clamp(cvRound(y), 0, frame.rows - 1)};
}

cv::Rect label_position(const Box& box, int size, int gap, const cv::Mat& frame,
                        const std::vector<cv::Rect>& occupied) {
    const int x = cvRound((box.left + box.right - size) / 2);
    const int y = cvRound((box.top + box.bottom - size) / 2);
    const cv::Point options[] = {{x, cvRound(box.top)-size-gap}, {x, cvRound(box.bottom)+gap},
                                 {cvRound(box.right)+gap, y}, {cvRound(box.left)-size-gap, y}};
    int least = -1;
    cv::Rect best;
    for (const auto& p : options) {
        cv::Rect tag(std::clamp(p.x, 0, std::max(0, frame.cols-size)),
                     std::clamp(p.y, 0, std::max(0, frame.rows-size)), size, size);
        int overlap = 0;
        for (const auto& other : occupied) overlap += (tag & other).area();
        if (!overlap) return tag;
        if (least < 0 || overlap < least) {
            least = overlap;
            best = tag;
        }
    }
    return best;
}

void draw(cv::Mat& frame, const std::vector<Board>& boards) {
    const double scale = std::clamp(std::min(frame.cols / 1440., frame.rows / 1080.), .45, 3.);
    const int thickness = std::max(2, cvRound(4 * scale));
    const int weight = std::max(1, cvRound(3 * scale));
    const int size = cvRound(48 * scale);
    std::vector<cv::Rect> occupied;
    for (const auto& board : boards) {
        const auto& b = board.box;
        occupied.emplace_back(cvRound(b.left), cvRound(b.top),
                              cvRound(b.right - b.left), cvRound(b.bottom - b.top));
    }
    for (const auto& board : boards) {
        const float* row = board.row.data();
        const int color_id = int(std::max_element(row+9, row+13) - (row+9));
        const int digit = int(std::max_element(row+13, row+21) - (row+13));
        const auto& color = colors[color_id];
        std::array<cv::Point, 4> pts;
        for (int i = 0; i < 4; ++i) pts[i] = pixel(row[i*2], row[i*2+1], frame);
        const cv::Point* points = pts.data();
        const int count = 4;
        cv::polylines(frame, &points, &count, 1, true, dark, thickness + 3, cv::LINE_AA);
        cv::polylines(frame, &points, &count, 1, true, color, thickness, cv::LINE_AA);
        for (auto p : pts) {
            cv::circle(frame, p, thickness + 3, dark, cv::FILLED, cv::LINE_AA);
            cv::circle(frame, p, thickness + 1, color, cv::FILLED, cv::LINE_AA);
        }
        const auto tag = label_position(board.box, size, thickness + 6, frame, occupied);
        occupied.push_back(tag);
        const auto text = std::to_string(digit);
        const double font = scale * 1.25;
        const auto extent = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font, weight, nullptr);
        const cv::Point pos(tag.x + (size - extent.width)/2, tag.y + (size + extent.height)/2);
        cv::rectangle(frame, tag, dark, cv::FILLED);
        cv::rectangle(frame, tag, color, std::max(1, thickness - 1), cv::LINE_AA);
        cv::putText(frame, text, pos, cv::FONT_HERSHEY_SIMPLEX, font, white, weight, cv::LINE_AA);
    }
}
}  // namespace

// Output capacity must be at least n rows. A null image requests decoded rows only.
extern "C" int board_postprocess(const float* raw, int n, int width, int height,
                                 float sx, float sy, float pad_x, float pad_y, float threshold,
                                 float* output, unsigned char* image, size_t step,
                                 char* error, size_t error_size) noexcept {
    try {
        std::vector<Board> candidates;
        candidates.reserve(n);
        for (int i = 0; i < n; ++i) {
            Board candidate;
            if (decode(raw + i * 21, width, height, sx, sy, pad_x, pad_y, threshold, candidate))
                candidates.push_back(candidate);
        }
        const auto kept = select(candidates);
        for (size_t i = 0; i < kept.size(); ++i)
            std::copy_n(kept[i].row.data(), 21, output + i * 21);
        if (image && !kept.empty()) {
            cv::Mat frame(height, width, CV_8UC3, image, step);
            draw(frame, kept);
        }
        return int(kept.size());
    } catch (const std::exception& exc) {
        std::snprintf(error, error_size, "%s", exc.what());
    } catch (...) {
        std::snprintf(error, error_size, "unknown C++ postprocessing error");
    }
    return -1;
}
