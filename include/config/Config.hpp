#pragma once

#include "smoothing/BoxKalmanFilter.hpp"

namespace config {

struct QualityConfig {
    float minArea{400.0f};
    float minAspectRatio{0.1f};
    float maxAspectRatio{6.0f};
    float minIoU{0.05f};
    float groundTruthLostIoU{0.4f};
};

struct ForegroundConfig {
    int history{500};
    double varThreshold{16.0};
    bool detectShadows{false};
    int warmupFrames{15};
    double warmupLearningRate{0.1};
    double steadyLearningRate{0.005};
    int openingKernel{3};
    int closingKernel{7};
    int dilationKernel{3};
    bool enableDilation{true};
    int minArea{1200};
    float minAspectRatio{0.25f};
    float maxAspectRatio{4.0f};
    float motionThreshold{0.2f};
    float iouLowThreshold{0.2f};
    int lostThreshold{5};
    float recoverScoreThreshold{0.4f};
    float blendAlpha{0.5f};
    int blendFrames{4};
    float gatingScale{2.0f};
    int histogramUpdateInterval{12};
    float histogramMotionThreshold{0.2f};
    int deltaFrames{7};
    int deltaThreshold{20};
};

struct PipelineConfig {
    QualityConfig quality{};
    ForegroundConfig foreground{};
    smoothing::KalmanParams kalman{};
};

}  // namespace config
