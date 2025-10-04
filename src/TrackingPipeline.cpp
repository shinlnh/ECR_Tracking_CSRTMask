#include "pipeline/TrackingPipeline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/video/background_segm.hpp>

#include "pipeline/Types.hpp"

namespace {

cv::Rect toClampedRect(const pipeline::BoundingBox& box, const cv::Size& frameSize) {
    const int x = std::clamp(static_cast<int>(std::floor(box.x)), 0, frameSize.width);
    const int y = std::clamp(static_cast<int>(std::floor(box.y)), 0, frameSize.height);
    const int maxW = frameSize.width - x;
    const int maxH = frameSize.height - y;
    const int w = std::clamp(static_cast<int>(std::round(box.width)), 0, std::max(0, maxW));
    const int h = std::clamp(static_cast<int>(std::round(box.height)), 0, std::max(0, maxH));
    return {x, y, w, h};
}

pipeline::BoundingBox clampBox(const pipeline::BoundingBox& box, const cv::Size& frameSize) {
    return box.clamp(static_cast<float>(frameSize.width), static_cast<float>(frameSize.height));
}

pipeline::BoundingBox blendBoxes(const pipeline::BoundingBox& a, const pipeline::BoundingBox& b, float alpha) {
    alpha = std::clamp(alpha, 0.0f, 1.0f);
    const float beta = 1.0f - alpha;
    const auto [acx, acy] = a.center();
    const auto [bcx, bcy] = b.center();
    const float cx = beta * acx + alpha * bcx;
    const float cy = beta * acy + alpha * bcy;
    const float width = beta * a.width + alpha * b.width;
    const float height = beta * a.height + alpha * b.height;
    return {cx - width * 0.5f, cy - height * 0.5f, width, height};
}

cv::Mat computeHistogram(const cv::Mat& hsvFrame, const cv::Rect& roi) {
    if (roi.empty()) {
        return {};
    }
    cv::Mat hist;
    const cv::Mat roiView = hsvFrame(roi);
    const int histSize[] = {16, 16};
    const float hRange[] = {0.0f, 180.0f};
    const float sRange[] = {0.0f, 256.0f};
    const int channels[] = {0, 1};
    const float* ranges[] = {hRange, sRange};
    cv::calcHist(&roiView, 1, channels, cv::Mat(), hist, 2, histSize, ranges);
    if (hist.empty()) {
        return {};
    }
    cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L1);
    return hist;
}

float histogramSimilarity(const cv::Mat& reference, const cv::Mat& sample) {
    if (reference.empty() || sample.empty()) {
        return 0.0f;
    }
    const double distance = cv::compareHist(reference, sample, cv::HISTCMP_BHATTACHARYYA);
    const double similarity = 1.0 - distance;
    return static_cast<float>(std::clamp(similarity, 0.0, 1.0));
}

double computeMotionEnergy(const cv::Mat& mask, const pipeline::BoundingBox& box) {
    if (mask.empty()) {
        return 0.0;
    }
    const cv::Rect roi = toClampedRect(box, mask.size());
    if (roi.empty()) {
        return 0.0;
    }
    const int nonZero = cv::countNonZero(mask(roi));
    const double area = static_cast<double>(roi.area());
    if (area <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(nonZero) / area;
}

struct BlobCandidate {
    pipeline::BoundingBox box;
    double area{0.0};
    double motion{0.0};
    double iouPred{0.0};
    double similarity{0.0};
};

bool withinGating(const pipeline::BoundingBox& candidate, const pipeline::BoundingBox& reference, float scale) {
    const auto [cxRef, cyRef] = reference.center();
    const auto [cx, cy] = candidate.center();
    const float radiusX = std::max(reference.width * 0.5f * scale, 1.0f);
    const float radiusY = std::max(reference.height * 0.5f * scale, 1.0f);
    const float dx = cx - cxRef;
    const float dy = cy - cyRef;
    const float norm = (dx * dx) / (radiusX * radiusX) + (dy * dy) / (radiusY * radiusY);
    return norm <= 1.0f;
}

std::vector<BlobCandidate> collectBlobCandidates(
    const cv::Mat& mask,
    const cv::Mat& hsvFrame,
    const config::ForegroundConfig& cfg,
    const cv::Size& frameSize,
    const std::optional<pipeline::BoundingBox>& predicted,
    const cv::Mat& templateHist) {
    std::vector<BlobCandidate> blobs;
    if (mask.empty()) {
        return blobs;
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int components = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    blobs.reserve(std::max(0, components - 1));
    for (int i = 1; i < components; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < cfg.minArea) {
            continue;
        }
        const int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (height <= 0) {
            continue;
        }
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        if (aspect < cfg.minAspectRatio || aspect > cfg.maxAspectRatio) {
            continue;
        }
        const int left = stats.at<int>(i, cv::CC_STAT_LEFT);
        const int top = stats.at<int>(i, cv::CC_STAT_TOP);
        cv::Rect roi{left, top, width, height};
        roi &= cv::Rect{0, 0, frameSize.width, frameSize.height};
        if (roi.empty()) {
            continue;
        }
        pipeline::BoundingBox box{
            static_cast<float>(roi.x),
            static_cast<float>(roi.y),
            static_cast<float>(roi.width),
            static_cast<float>(roi.height)};
        const double motion = computeMotionEnergy(mask, box);
        if (motion <= 0.0) {
            continue;
        }
        double similarity = 0.0;
        if (!templateHist.empty()) {
            const cv::Mat hist = computeHistogram(hsvFrame, roi);
            similarity = histogramSimilarity(templateHist, hist);
        }
        double iouPred = 0.0;
        if (predicted) {
            iouPred = box.iou(*predicted);
        }
        blobs.push_back(BlobCandidate{box, static_cast<double>(area), motion, iouPred, similarity});
    }
    return blobs;
}

std::optional<BlobCandidate> selectSnapCandidate(
    const std::vector<BlobCandidate>& blobs,
    const pipeline::BoundingBox& reference,
    float motionThreshold) {
    const auto [cx, cy] = reference.center();
    double bestDistance = std::numeric_limits<double>::max();
    const BlobCandidate* best = nullptr;
    for (const auto& blob : blobs) {
        if (blob.motion < motionThreshold) {
            continue;
        }
        const auto [bx, by] = blob.box.center();
        const double dx = static_cast<double>(bx) - static_cast<double>(cx);
        const double dy = static_cast<double>(by) - static_cast<double>(cy);
        const double dist = dx * dx + dy * dy;
        if (dist < bestDistance) {
            bestDistance = dist;
            best = &blob;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return *best;
}

std::optional<BlobCandidate> selectRecoveryCandidate(
    const std::vector<BlobCandidate>& blobs,
    const pipeline::BoundingBox& predicted,
    const config::ForegroundConfig& cfg) {
    const BlobCandidate* best = nullptr;
    double bestScore = cfg.recoverScoreThreshold;
    for (const auto& blob : blobs) {
        if (!withinGating(blob.box, predicted, cfg.gatingScale)) {
            continue;
        }
        if (blob.motion < cfg.motionThreshold) {
            continue;
        }
        const double iouPred = blob.box.iou(predicted);
        const double score = 0.5 * blob.motion + 0.3 * iouPred + 0.2 * blob.similarity;
        if (score > bestScore) {
            bestScore = score;
            best = &blob;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    BlobCandidate result = *best;
    result.iouPred = result.box.iou(predicted);
    return result;
}

cv::Mat computeDifferentialMask(
    const std::deque<cv::Mat>& history,
    int deltaFrames,
    int threshold,
    const cv::Mat& kernelOpen,
    const cv::Mat& kernelClose,
    const cv::Mat& kernelDilate,
    bool enableDilate) {
    if (deltaFrames <= 0 || history.size() <= static_cast<std::size_t>(deltaFrames)) {
        return {};
    }
    const cv::Mat& current = history.back();
    const cv::Mat& past = history[history.size() - 1 - deltaFrames];
    cv::Mat diff;
    cv::absdiff(current, past, diff);
    cv::threshold(diff, diff, threshold, 255, cv::THRESH_BINARY);
    if (!kernelOpen.empty()) {
        cv::morphologyEx(diff, diff, cv::MORPH_OPEN, kernelOpen);
    }
    if (!kernelClose.empty()) {
        cv::morphologyEx(diff, diff, cv::MORPH_CLOSE, kernelClose);
    }
    if (enableDilate && !kernelDilate.empty()) {
        cv::dilate(diff, diff, kernelDilate);
    }
    return diff;
}

}  // namespace

namespace pipeline {

TrackingPipeline::TrackingPipeline(config::PipelineConfig config)
    : config_(std::move(config)),
      tracker_(std::make_unique<tracking::CsrtTracker>()),
      kalman_(std::make_unique<smoothing::BoxKalmanFilter>(config_.kalman)) {}

void TrackingPipeline::initializeWithBox(
    const cv::Mat& frame,
    const BoundingBox& box,
    const std::string& label,
    float score) {
    ensureBackgroundModel();
    state_ = State::Tracking;
    lostCount_ = 0;
    framesSinceHistogramUpdate_ = 0;
    rescueBlendFramesRemaining_ = 0;
    warmupCounter_ = 0;

    target_ = TrackingTarget{nextTrackId_++, label, box, score};
    reinitializeTracker(frame, box);
    cv::cvtColor(frame, hsvFrame_, cv::COLOR_BGR2HSV);
    updateTemplateHistogram(frame, box);
    updateFrameHistory(frame);
    lastPrediction_ = box;
}

void TrackingPipeline::clear() {
    target_.reset();
    if (tracker_) {
        tracker_->reset();
    }
    kalman_.reset();
    backgroundSubtractor_.release();
    foregroundMask_.release();
    hsvFrame_.release();
    templateHistogram_.release();
    frameHistory_.clear();
    state_ = State::Tracking;
    lostCount_ = 0;
    framesSinceHistogramUpdate_ = 0;
    rescueBlendFramesRemaining_ = 0;
    warmupCounter_ = 0;
    lastPrediction_.reset();
}

PipelineOutput TrackingPipeline::step(const cv::Mat& frame) {
    return step(frame, std::nullopt);
}

PipelineOutput TrackingPipeline::step(
    const cv::Mat& frame,
    const std::optional<BoundingBox>& groundTruth) {
    ++frameIndex_;

    PipelineOutput output{};
    output.frameIndex = frameIndex_;

    updateFrameHistory(frame);

    if (!target_) {
        output.lost = true;
        return output;
    }

    ensureBackgroundModel();

    cv::cvtColor(frame, hsvFrame_, cv::COLOR_BGR2HSV);
    cv::Mat& mask = updateForegroundMask(frame);

    const cv::Size frameSize = frame.size();
    std::optional<BoundingBox> predicted = predictKalman();
    if (!predicted && target_) {
        predicted = target_->box;
    }

    std::optional<BoundingBox> trackerBox;
    if (tracker_) {
        trackerBox = tracker_->update(frame);
        if (trackerBox) {
            *trackerBox = clampBox(*trackerBox, frameSize);
        }
    }

    std::optional<BoundingBox> currentBox = predicted;
    if (trackerBox) {
        if (auto corrected = correctKalman(*trackerBox)) {
            currentBox = corrected;
        } else {
            currentBox = trackerBox;
        }
    }

    bool trackerOk = trackerBox.has_value();
    float iouWithPrediction = 1.0f;
    if (trackerBox && predicted) {
        iouWithPrediction = trackerBox->iou(*predicted);
    }

    if (!trackerOk || (trackerBox && predicted && iouWithPrediction < config_.foreground.iouLowThreshold)) {
        ++lostCount_;
    } else {
        lostCount_ = 0;
    }

    if (lostCount_ >= config_.foreground.lostThreshold) {
        state_ = State::Lost;
    }

    bool forcedLostByGroundTruth = false;
    if (groundTruth && currentBox) {
        if (currentBox->iou(*groundTruth) < config_.quality.groundTruthLostIoU) {
            forcedLostByGroundTruth = true;
            state_ = State::Lost;
            if (lostCount_ < config_.foreground.lostThreshold) {
                lostCount_ = config_.foreground.lostThreshold;
            }
        }
    }

    const bool foregroundReady = warmupCounter_ >= config_.foreground.warmupFrames;
    const bool foregroundUseful = foregroundReady && (state_ == State::Lost || lostCount_ > 0);
    std::vector<BlobCandidate> candidates;
    if (foregroundUseful) {
        candidates = collectBlobCandidates(
            mask,
            hsvFrame_,
            config_.foreground,
            frameSize,
            predicted,
            templateHistogram_);
    }

    if (state_ == State::Tracking) {
        if (foregroundUseful && currentBox && !candidates.empty()) {
            const auto snap = selectSnapCandidate(candidates, *currentBox, config_.foreground.motionThreshold);
            if (snap && currentBox->iou(snap->box) < 0.3f) {
                const BoundingBox blended = blendBoxes(*currentBox, snap->box, config_.foreground.blendAlpha);
                reinitializeTracker(frame, blended);
                currentBox = blended;
            }
        }

        if (rescueBlendFramesRemaining_ > 0 && currentBox) {
            *currentBox = blendBoxes(*currentBox, rescueBlendTarget_, config_.foreground.blendAlpha);
            --rescueBlendFramesRemaining_;
            reinitializeTracker(frame, *currentBox);
        }

        if (currentBox) {
            target_->update(*currentBox);
            framesSinceHistogramUpdate_++;
            const float motion = motionEnergy(mask, *currentBox);
            if (framesSinceHistogramUpdate_ >= config_.foreground.histogramUpdateInterval &&
                motion > config_.foreground.histogramMotionThreshold) {
                updateTemplateHistogram(frame, *currentBox);
                framesSinceHistogramUpdate_ = 0;
            }
        }

        if (lostCount_ >= config_.foreground.lostThreshold) {
            state_ = State::Lost;
        }
    }

    if (state_ == State::Lost) {
        const BoundingBox reference = predicted.value_or(target_->box);
        std::optional<BlobCandidate> best;
        if (foregroundUseful && !candidates.empty()) {
            best = selectRecoveryCandidate(candidates, reference, config_.foreground);
        }

        if (!best && foregroundReady) {
            const cv::Mat diffMask = computeDifferentialMask(
                frameHistory_,
                config_.foreground.deltaFrames,
                config_.foreground.deltaThreshold,
                morphologyKernelOpen_,
                morphologyKernelClose_,
                morphologyKernelDilate_,
                config_.foreground.enableDilation);
            if (!diffMask.empty()) {
                const auto diffCandidates = collectBlobCandidates(
                    diffMask,
                    hsvFrame_,
                    config_.foreground,
                    frameSize,
                    predicted,
                    templateHistogram_);
                best = selectRecoveryCandidate(diffCandidates, reference, config_.foreground);
            }
        }

        if (best) {
            const BoundingBox blended = blendBoxes(target_->box, best->box, config_.foreground.blendAlpha);
            reinitializeTracker(frame, blended);
            updateTemplateHistogram(frame, blended);
            target_->update(blended);
            lostCount_ = 0;
            state_ = State::Tracking;
            rescueBlendFramesRemaining_ = config_.foreground.blendFrames;
            rescueBlendTarget_ = best->box;
            currentBox = blended;
        } else {
            currentBox = predicted;
        }
    }

    output.target = target_;
    output.rawBox = currentBox;
    output.smoothedBox = currentBox;
    output.lost = forcedLostByGroundTruth || (state_ != State::Tracking);
    return output;
}

void TrackingPipeline::ensureBackgroundModel() {
    if (!backgroundSubtractor_) {
        backgroundSubtractor_ = cv::createBackgroundSubtractorMOG2(
            config_.foreground.history,
            config_.foreground.varThreshold,
            config_.foreground.detectShadows);
        warmupCounter_ = 0;
    }
    if (morphologyKernelOpen_.empty()) {
        morphologyKernelOpen_ = cv::getStructuringElement(
            cv::MORPH_RECT,
            cv::Size(config_.foreground.openingKernel, config_.foreground.openingKernel));
    }
    if (morphologyKernelClose_.empty()) {
        morphologyKernelClose_ = cv::getStructuringElement(
            cv::MORPH_RECT,
            cv::Size(config_.foreground.closingKernel, config_.foreground.closingKernel));
    }
    if (morphologyKernelDilate_.empty()) {
        morphologyKernelDilate_ = cv::getStructuringElement(
            cv::MORPH_RECT,
            cv::Size(config_.foreground.dilationKernel, config_.foreground.dilationKernel));
    }
}

cv::Mat& TrackingPipeline::updateForegroundMask(const cv::Mat& frame) {
    ensureBackgroundModel();
    const double learningRate = (warmupCounter_ < config_.foreground.warmupFrames)
        ? config_.foreground.warmupLearningRate
        : config_.foreground.steadyLearningRate;
    backgroundSubtractor_->apply(frame, foregroundMask_, learningRate);
    ++warmupCounter_;
    cv::threshold(foregroundMask_, foregroundMask_, 200, 255, cv::THRESH_BINARY);
    if (!morphologyKernelOpen_.empty()) {
        cv::morphologyEx(foregroundMask_, foregroundMask_, cv::MORPH_OPEN, morphologyKernelOpen_);
    }
    if (!morphologyKernelClose_.empty()) {
        cv::morphologyEx(foregroundMask_, foregroundMask_, cv::MORPH_CLOSE, morphologyKernelClose_);
    }
    if (config_.foreground.enableDilation && !morphologyKernelDilate_.empty()) {
        cv::dilate(foregroundMask_, foregroundMask_, morphologyKernelDilate_);
    }
    return foregroundMask_;
}

void TrackingPipeline::updateFrameHistory(const cv::Mat& frame) {
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    frameHistory_.push_back(gray);
    const std::size_t maxLength = static_cast<std::size_t>(std::max(config_.foreground.deltaFrames + 1, 1));
    while (frameHistory_.size() > maxLength) {
        frameHistory_.pop_front();
    }
}

void TrackingPipeline::updateTemplateHistogram(const cv::Mat& frame, const BoundingBox& box) {
    if (hsvFrame_.empty() || hsvFrame_.size() != frame.size()) {
        cv::cvtColor(frame, hsvFrame_, cv::COLOR_BGR2HSV);
    }
    const cv::Rect roi = toClampedRect(box, frame.size());
    templateHistogram_ = computeHistogram(hsvFrame_, roi);
}

std::optional<BoundingBox> TrackingPipeline::predictKalman() {
    if (!kalman_) {
        kalman_ = std::make_unique<smoothing::BoxKalmanFilter>(config_.kalman);
        if (target_) {
            kalman_->reset(target_->box);
        } else {
            return std::nullopt;
        }
    }
    auto predicted = kalman_->predict();
    if (predicted) {
        lastPrediction_ = predicted;
    }
    return predicted;
}

std::optional<BoundingBox> TrackingPipeline::correctKalman(const BoundingBox& measurement) {
    if (!kalman_) {
        kalman_ = std::make_unique<smoothing::BoxKalmanFilter>(config_.kalman);
        kalman_->reset(measurement);
        lastPrediction_ = measurement;
        return measurement;
    }
    auto corrected = kalman_->correct(measurement);
    if (corrected) {
        lastPrediction_ = corrected;
    }
    return corrected;
}

void TrackingPipeline::reinitializeTracker(const cv::Mat& frame, const BoundingBox& box) {
    if (!tracker_) {
        tracker_ = std::make_unique<tracking::CsrtTracker>();
    } else {
        tracker_->reset();
    }
    tracker_->initialize(frame, box);
    if (!kalman_) {
        kalman_ = std::make_unique<smoothing::BoxKalmanFilter>(config_.kalman);
    }
    kalman_->reset(box);
    lastPrediction_ = box;
}

float TrackingPipeline::motionEnergy(const cv::Mat& mask, const BoundingBox& box) const {
    return static_cast<float>(computeMotionEnergy(mask, box));
}

}  // namespace pipeline
