#pragma once

#include <deque>
#include <memory>
#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "config/Config.hpp"
#include "pipeline/PipelineOutput.hpp"
#include "smoothing/BoxKalmanFilter.hpp"
#include "tracking/CsrtTracker.hpp"

namespace cv {
class BackgroundSubtractor;
}

namespace pipeline {

class TrackingPipeline {
public:
    explicit TrackingPipeline(config::PipelineConfig config = {});

    void initializeWithBox(
        const cv::Mat& frame,
        const BoundingBox& box,
        const std::string& label = "target",
        float score = 1.0f);

    bool hasTarget() const { return target_.has_value(); }
    void clear();

    PipelineOutput step(const cv::Mat& frame);
    PipelineOutput step(const cv::Mat& frame, const std::optional<BoundingBox>& groundTruth);

private:
    enum class State { Tracking, Lost };

    void ensureBackgroundModel();
    cv::Mat& updateForegroundMask(const cv::Mat& frame);
    void updateFrameHistory(const cv::Mat& frame);
    void updateTemplateHistogram(const cv::Mat& frame, const BoundingBox& box);
    std::optional<BoundingBox> predictKalman();
    std::optional<BoundingBox> correctKalman(const BoundingBox& measurement);
    void reinitializeTracker(const cv::Mat& frame, const BoundingBox& box);
    float motionEnergy(const cv::Mat& mask, const BoundingBox& box) const;

    config::PipelineConfig config_;
    std::unique_ptr<tracking::CsrtTracker> tracker_;
    std::unique_ptr<smoothing::BoxKalmanFilter> kalman_;
    std::optional<TrackingTarget> target_;

    int frameIndex_{0};
    int nextTrackId_{1};
    State state_{State::Tracking};
    int lostCount_{0};
    int framesSinceHistogramUpdate_{0};
    int warmupCounter_{0};
    int rescueBlendFramesRemaining_{0};
    BoundingBox rescueBlendTarget_{};

    cv::Ptr<cv::BackgroundSubtractor> backgroundSubtractor_;
    cv::Mat foregroundMask_;
    cv::Mat hsvFrame_;
    cv::Mat templateHistogram_;
    cv::Mat morphologyKernelOpen_;
    cv::Mat morphologyKernelClose_;
    cv::Mat morphologyKernelDilate_;
    std::deque<cv::Mat> frameHistory_;
    std::optional<BoundingBox> lastPrediction_;
};

}  // namespace pipeline
