#pragma once

#include <optional>

#include "pipeline/Types.hpp"

namespace pipeline {

struct PipelineOutput {
    int frameIndex{0};
    std::optional<TrackingTarget> target;
    std::optional<BoundingBox> smoothedBox;
    std::optional<BoundingBox> rawBox;
    bool lost{true};
};

}  // namespace pipeline
