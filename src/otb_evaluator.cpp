#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "pipeline/TrackingPipeline.hpp"
#include "pipeline/Types.hpp"

namespace {

struct Args {
    std::string datasetPath;
    std::optional<std::string> sequenceName;
    float successThreshold{0.5f};
};

void printUsage() {
    std::cout << "Usage: eldercare_tracking_otb --dataset <path> [options]\n"
                 "Options:\n"
                 "  --sequence <name>           Evaluate a single sequence\n"
                 "  --success-threshold <float> IoU threshold for success rate (default: 0.5)\n"
                 "  --help                      Show this help message\n";
}

bool parseArgs(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string current = argv[i];
        if (current == "--dataset" && (i + 1) < argc) {
            args.datasetPath = argv[++i];
        } else if (current == "--sequence" && (i + 1) < argc) {
            args.sequenceName = std::string(argv[++i]);
        } else if (current == "--success-threshold" && (i + 1) < argc) {
            args.successThreshold = std::stof(argv[++i]);
        } else if (current == "--help") {
            printUsage();
            return false;
        } else {
            std::cerr << "Unknown or incomplete option: " << current << "\n";
            return false;
        }
    }

    if (args.datasetPath.empty()) {
        std::cerr << "Missing required option --dataset\n";
        return false;
    }

    args.successThreshold = std::clamp(args.successThreshold, 0.0f, 1.0f);
    return true;
}

std::vector<std::filesystem::path> collectFramePaths(const std::filesystem::path& imgDir) {
    std::vector<std::filesystem::path> frames;
    if (!std::filesystem::exists(imgDir)) {
        return frames;
    }
    for (const auto& entry : std::filesystem::directory_iterator(imgDir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
            frames.push_back(entry.path());
        }
    }
    std::sort(frames.begin(), frames.end());
    return frames;
}

std::optional<std::vector<pipeline::BoundingBox>> loadGroundTruth(const std::filesystem::path& file) {
    std::ifstream stream(file);
    if (!stream.is_open()) {
        return std::nullopt;
    }
    std::vector<pipeline::BoundingBox> boxes;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty()) {
            continue;
        }
        for (char& ch : line) {
            if (ch == ',' || ch == '\t') {
                ch = ' ';
            }
        }
        std::stringstream ss(line);
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        if (!(ss >> x >> y >> w >> h)) {
            continue;
        }
        boxes.emplace_back(x - 1.0f, y - 1.0f, w, h);
    }
    return boxes;
}

std::optional<std::filesystem::path> resolveSequenceDirectory(const std::filesystem::path& candidate) {
    if (!std::filesystem::exists(candidate) || std::filesystem::is_regular_file(candidate)) {
        return std::nullopt;
    }

    if (std::filesystem::exists(candidate / "groundtruth_rect.txt")) {
        return candidate;
    }

    if (!candidate.filename().empty()) {
        const auto nested = candidate / candidate.filename();
        if (std::filesystem::exists(nested / "groundtruth_rect.txt")) {
            return nested;
        }
    }

    if (!std::filesystem::is_directory(candidate)) {
        return std::nullopt;
    }

    for (const auto& entry : std::filesystem::directory_iterator(candidate)) {
        if (!entry.is_directory()) {
            continue;
        }
        const auto nestedDir = entry.path();
        if (std::filesystem::exists(nestedDir / "groundtruth_rect.txt")) {
            return nestedDir;
        }
    }

    return std::nullopt;
}

struct SequenceData {
    std::string name;
    std::vector<std::filesystem::path> frames;
    std::vector<pipeline::BoundingBox> groundTruth;
};

struct SequenceResult {
    std::string name;
    int frames{0};
    double averageIoU{0.0};
    double successRate{0.0};
    double fps{0.0};
};

std::optional<SequenceData> loadSequence(const std::filesystem::path& path) {
    const auto resolved = resolveSequenceDirectory(path);
    if (!resolved) {
        return std::nullopt;
    }

    SequenceData data;
    data.name = resolved->filename().string();
    data.frames = collectFramePaths(*resolved / "img");
    if (data.frames.empty()) {
        return std::nullopt;
    }

    const auto groundTruth = loadGroundTruth(*resolved / "groundtruth_rect.txt");
    if (!groundTruth || groundTruth->empty()) {
        return std::nullopt;
    }
    data.groundTruth = *groundTruth;
    return data;
}

std::optional<SequenceResult> evaluateSequence(const Args& args, const SequenceData& data) {
    if (data.frames.empty() || data.groundTruth.empty()) {
        return std::nullopt;
    }

    cv::Mat firstFrame = cv::imread(data.frames.front().string(), cv::IMREAD_COLOR);
    if (firstFrame.empty()) {
        std::cerr << "Failed to load frame " << data.frames.front() << "\n";
        return std::nullopt;
    }

    pipeline::TrackingPipeline pipeline;
    pipeline.initializeWithBox(firstFrame, data.groundTruth.front(), data.name, 1.0f);

    SequenceResult result;
    result.name = data.name;

    const std::size_t frameCount = std::min(data.frames.size(), data.groundTruth.size());
    if (frameCount == 0) {
        return std::nullopt;
    }

    double sumIoU = 0.0;
    int successFrames = 0;
    double totalSeconds = 0.0;
    int timedFrames = 0;

    // Record initial frame (same as main.cpp behaviour)
    const double initialIoU = data.groundTruth.front().iou(data.groundTruth.front());
    sumIoU += initialIoU;
    if (initialIoU >= static_cast<double>(args.successThreshold)) {
        ++successFrames;
    }
    result.frames = 1;

    for (std::size_t idx = 1; idx < frameCount; ++idx) {
        cv::Mat frame = cv::imread(data.frames[idx].string(), cv::IMREAD_COLOR);
        if (frame.empty()) {
            std::cerr << "Failed to load frame " << data.frames[idx] << "\n";
            break;
        }

        const auto start = std::chrono::steady_clock::now();
        std::optional<pipeline::BoundingBox> gt = data.groundTruth[idx];
        pipeline::PipelineOutput output = pipeline.step(frame, gt);
        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(end - start).count();
        if (elapsed > 0.0) {
            totalSeconds += elapsed;
            ++timedFrames;
        }

        if (output.smoothedBox) {
            const double iou = output.smoothedBox->iou(data.groundTruth[idx]);
            sumIoU += iou;
            if (iou >= static_cast<double>(args.successThreshold)) {
                ++successFrames;
            }
        }

        ++result.frames;
    }

    if (result.frames == 0) {
        return std::nullopt;
    }

    result.averageIoU = sumIoU / static_cast<double>(result.frames);
    result.successRate = static_cast<double>(successFrames) / static_cast<double>(result.frames);
    result.fps = (totalSeconds > 0.0 && timedFrames > 0) ?
        static_cast<double>(timedFrames) / totalSeconds : 0.0;
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parseArgs(argc, argv, args)) {
        return 1;
    }

    const std::filesystem::path datasetRoot(args.datasetPath);
    if (!std::filesystem::exists(datasetRoot)) {
        std::cerr << "Dataset path does not exist: " << datasetRoot << "\n";
        return 1;
    }

    std::vector<std::filesystem::path> sequencePaths;
    if (std::filesystem::exists(datasetRoot / "groundtruth_rect.txt")) {
        sequencePaths.push_back(datasetRoot);
    } else if (args.sequenceName) {
        sequencePaths.push_back(datasetRoot / *args.sequenceName);
    } else {
        for (const auto& entry : std::filesystem::directory_iterator(datasetRoot)) {
            if (entry.is_directory()) {
                sequencePaths.push_back(entry.path());
            }
        }
        std::sort(sequencePaths.begin(), sequencePaths.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.filename().string() < rhs.filename().string();
        });
    }

    if (sequencePaths.empty()) {
        std::cerr << "No sequences found under " << datasetRoot << "\n";
        return 1;
    }

    std::vector<SequenceResult> results;
    const std::size_t totalSequences = sequencePaths.size();
    std::size_t sequenceIndex = 0;
    for (const auto& sequencePath : sequencePaths) {
        ++sequenceIndex;
        const auto maybeSequence = loadSequence(sequencePath);
        if (!maybeSequence) {
            std::cerr << "[" << sequenceIndex << "/" << totalSequences << "] "
                      << sequencePath.filename().string() << " skipped (missing frames or ground truth)\n";
            continue;
        }
        std::cout << "[" << sequenceIndex << "/" << totalSequences << "] " << maybeSequence->name << "..." << std::endl;
        const auto maybeResult = evaluateSequence(args, *maybeSequence);
        if (maybeResult) {
            std::cout << "    IoU=" << std::fixed << std::setprecision(3) << maybeResult->averageIoU
                      << " Success=" << std::fixed << std::setprecision(3) << maybeResult->successRate
                      << " FPS=" << std::fixed << std::setprecision(2) << maybeResult->fps << std::endl;
            results.push_back(*maybeResult);
        } else {
            std::cout << "    Failed to evaluate sequence." << std::endl;
        }
    }

    if (results.empty()) {
        std::cerr << "No sequences were successfully evaluated.\n";
        return 1;
    }

    std::ostringstream successHeader;
    successHeader << std::fixed << std::setprecision(2) << args.successThreshold;
    const std::string successColumn = "Success@" + successHeader.str();

    std::cout << std::left << std::setw(18) << "Sequence"
              << std::right << std::setw(10) << "Frames"
              << std::setw(12) << "Avg IoU"
              << std::setw(16) << successColumn
              << std::setw(12) << "FPS" << "\n";
    std::cout << std::string(68, '-') << "\n";

    double totalIoU = 0.0;
    int totalFrames = 0;
    int totalSuccess = 0;
    double totalSeconds = 0.0;

    for (const auto& result : results) {
        std::cout << std::left << std::setw(18) << result.name
                  << std::right << std::setw(10) << result.frames
                  << std::setw(12) << std::fixed << std::setprecision(3) << result.averageIoU
                  << std::setw(16) << std::fixed << std::setprecision(3) << result.successRate
                  << std::setw(12) << std::fixed << std::setprecision(2) << result.fps << "\n";

        totalIoU += result.averageIoU * static_cast<double>(result.frames);
        totalFrames += result.frames;
        totalSuccess += static_cast<int>(result.successRate * result.frames + 0.5);
        totalSeconds += (result.frames > 0 && result.fps > 0.0)
            ? static_cast<double>(result.frames) / result.fps
            : 0.0;
    }

    if (results.size() > 1 && totalFrames > 0) {
        const double avgIoU = totalIoU / static_cast<double>(totalFrames);
        const double successRate = static_cast<double>(totalSuccess) / static_cast<double>(totalFrames);
        const double fps = (totalSeconds > 0.0) ? static_cast<double>(totalFrames) / totalSeconds : 0.0;
        std::cout << std::string(68, '-') << "\n";
        std::cout << std::left << std::setw(18) << "Overall"
                  << std::right << std::setw(10) << totalFrames
                  << std::setw(12) << std::fixed << std::setprecision(3) << avgIoU
                  << std::setw(16) << std::fixed << std::setprecision(3) << successRate
                  << std::setw(12) << std::fixed << std::setprecision(2) << fps << "\n";
    }

    return 0;
}
