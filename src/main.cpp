#include <signal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ohaudio/native_audiocapturer.h>
#include <ohaudio/native_audiostreambuilder.h>

#include "sherpa-onnx/c-api/c-api.h"

namespace fs = std::filesystem;

struct Args {
  std::string model_dir = "./models";
  std::string tokens =
      "sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt";
  std::string paraformer =
      "sherpa-onnx-paraformer-zh-2024-03-09/model.onnx";
  std::string embedding_model = "wespeaker_zh_cnceleb_resnet34.onnx";
  std::string silero_vad_model = "silero_vad.onnx";
  std::string speaker_file = "./speaker.txt";
  std::string enroll_dir = "./data/enroll";
  std::string output_dir = "./output";
  std::string output_file = "";
  std::string provider = "cpu";
  int32_t num_threads = 1;
  int32_t sample_rate = 16000;
  int32_t channels = 1;
  int32_t feature_dim = 80;
  float threshold = 0.6f;
  bool regenerate_speaker_file = false;
  bool debug = false;
};

static std::atomic<bool> g_stop{false};

static void HandleSigInt(int) { g_stop.store(true); }

static void PrintUsage(const char *prog) {
  std::cerr
      << "Usage: " << prog << " [options]\n\n"
      << "Options:\n"
      << "  --model-dir <path>          Base directory for model files (default: "
      << "./models)\n"
      << "  --tokens <path>             Tokens file (relative to --model-dir)\n"
      << "  --paraformer <path>         Paraformer model.onnx (relative to "
         "--model-dir)\n"
      << "  --embedding-model <path>    Speaker embedding model (relative to "
         "--model-dir)\n"
      << "  --silero-vad-model <path>   Silero VAD model (relative to "
         "--model-dir)\n"
      << "  --speaker-file <path>       Path to speaker.txt (default: "
         "./speaker.txt)\n"
      << "  --enroll-dir <path>         Enrollment wav/flac directory (default: "
         "./data/enroll)\n"
      << "  --output-dir <path>         Output directory (default: ./output)\n"
      << "  --output-file <path>        Output filename (default: auto)\n"
      << "  --threshold <float>         Speaker match threshold (default: 0.6)\n"
      << "  --num-threads <int>         Number of threads (default: 1)\n"
      << "  --sample-rate <int>         Sample rate (default: 16000)\n"
      << "  --channels <int>            Input channels (default: 1)\n"
      << "  --feature-dim <int>         Feature dim (default: 80)\n"
      << "  --provider <string>         Inference provider (default: cpu)\n"
      << "  --regenerate-speaker-file   Regenerate speaker.txt from enroll dir\n"
      << "  --debug                     Enable debug logs\n"
      << "  -h, --help                  Show this help\n";
}

static bool ParseArgs(int argc, char **argv, Args *args) {
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "-h" || key == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else if (key == "--regenerate-speaker-file") {
      args->regenerate_speaker_file = true;
    } else if (key == "--debug") {
      args->debug = true;
    } else if (key == "--model-dir" && i + 1 < argc) {
      args->model_dir = argv[++i];
    } else if (key == "--tokens" && i + 1 < argc) {
      args->tokens = argv[++i];
    } else if (key == "--paraformer" && i + 1 < argc) {
      args->paraformer = argv[++i];
    } else if (key == "--embedding-model" && i + 1 < argc) {
      args->embedding_model = argv[++i];
    } else if (key == "--silero-vad-model" && i + 1 < argc) {
      args->silero_vad_model = argv[++i];
    } else if (key == "--speaker-file" && i + 1 < argc) {
      args->speaker_file = argv[++i];
    } else if (key == "--enroll-dir" && i + 1 < argc) {
      args->enroll_dir = argv[++i];
    } else if (key == "--output-dir" && i + 1 < argc) {
      args->output_dir = argv[++i];
    } else if (key == "--output-file" && i + 1 < argc) {
      args->output_file = argv[++i];
    } else if (key == "--threshold" && i + 1 < argc) {
      args->threshold = std::stof(argv[++i]);
    } else if (key == "--num-threads" && i + 1 < argc) {
      args->num_threads = std::stoi(argv[++i]);
    } else if (key == "--sample-rate" && i + 1 < argc) {
      args->sample_rate = std::stoi(argv[++i]);
    } else if (key == "--channels" && i + 1 < argc) {
      args->channels = std::stoi(argv[++i]);
    } else if (key == "--feature-dim" && i + 1 < argc) {
      args->feature_dim = std::stoi(argv[++i]);
    } else if (key == "--provider" && i + 1 < argc) {
      args->provider = argv[++i];
    } else {
      std::cerr << "Unknown or incomplete arg: " << key << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }

  if (args->channels <= 0) {
    std::cerr << "Invalid channels: " << args->channels << "\n";
    return false;
  }
  if (args->sample_rate <= 0) {
    std::cerr << "Invalid sample rate: " << args->sample_rate << "\n";
    return false;
  }
  return true;
}

static std::string ResolvePath(const fs::path &base_dir,
                               const std::string &path_str) {
  if (path_str.empty()) {
    return "";
  }
  fs::path path(path_str);
  if (!path.is_absolute()) {
    path = base_dir / path;
  }
  return path.lexically_normal().string();
}

static bool FileExists(const std::string &path) {
  return fs::exists(path) && fs::is_regular_file(path);
}

static bool DirExists(const std::string &path) {
  return fs::exists(path) && fs::is_directory(path);
}

static std::string ParseSpeakerName(const fs::path &path) {
  std::string stem = path.stem().string();
  auto pos = stem.find('-');
  if (pos != std::string::npos) {
    return stem.substr(0, pos);
  }
  pos = stem.find('_');
  if (pos != std::string::npos) {
    return stem.substr(0, pos);
  }
  return stem;
}

static bool GenerateSpeakerFile(const fs::path &enroll_dir,
                                const fs::path &speaker_file,
                                std::string *err) {
  if (!fs::exists(enroll_dir) || !fs::is_directory(enroll_dir)) {
    if (err) {
      *err = "Enroll dir not found: " + enroll_dir.string();
    }
    return false;
  }

  std::vector<fs::path> wav_files;
  for (const auto &entry : fs::directory_iterator(enroll_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    auto ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".wav" || ext == ".flac") {
      wav_files.push_back(entry.path());
    }
  }

  if (wav_files.empty()) {
    if (err) {
      *err = "No wav/flac files found in " + enroll_dir.string();
    }
    return false;
  }

  std::sort(wav_files.begin(), wav_files.end());

  fs::create_directories(speaker_file.parent_path());
  std::ofstream out(speaker_file);
  if (!out) {
    if (err) {
      *err = "Failed to write speaker file: " + speaker_file.string();
    }
    return false;
  }

  for (const auto &wav_path : wav_files) {
    std::string name = ParseSpeakerName(wav_path);
    fs::path abs_path = fs::absolute(wav_path);
    fs::path rel_path = abs_path.lexically_relative(speaker_file.parent_path());
    if (rel_path.empty()) {
      rel_path = abs_path;
    }
    out << name << " " << rel_path.string() << "\n";
  }

  return true;
}

static bool LoadSpeakerFile(
    const fs::path &speaker_file,
    std::unordered_map<std::string, std::vector<std::string>> *map,
    std::string *err) {
  std::ifstream in(speaker_file);
  if (!in) {
    if (err) {
      *err = "Speaker file not found: " + speaker_file.string();
    }
    return false;
  }

  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::istringstream iss(line);
    std::string name, path;
    if (!(iss >> name >> path)) {
      if (err) {
        *err = "Invalid line in speaker file: " + line;
      }
      return false;
    }
    fs::path audio_path(path);
    if (audio_path.is_relative()) {
      audio_path = speaker_file.parent_path() / audio_path;
    }
    (*map)[name].push_back(audio_path.lexically_normal().string());
  }
  return true;
}

static std::vector<float> ComputeAverageEmbedding(
    const SherpaOnnxSpeakerEmbeddingExtractor *extractor,
    const std::vector<std::string> &files, int32_t expected_sample_rate) {
  const int32_t dim = SherpaOnnxSpeakerEmbeddingExtractorDim(extractor);
  std::vector<float> avg(dim, 0.0f);

  if (files.empty()) {
    return avg;
  }

  int32_t count = 0;
  for (const auto &filename : files) {
    const SherpaOnnxWave *wave = SherpaOnnxReadWave(filename.c_str());
    if (!wave) {
      std::cerr << "Failed to read " << filename << "\n";
      continue;
    }

    if (wave->sample_rate != expected_sample_rate) {
      std::cerr << "Warning: " << filename << " sample rate "
                << wave->sample_rate << " != " << expected_sample_rate
                << "\n";
    }

    const SherpaOnnxOnlineStream *stream =
        SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor);
    SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                         wave->samples, wave->num_samples);
    SherpaOnnxOnlineStreamInputFinished(stream);

    if (!SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor, stream)) {
      std::cerr << "Extractor not ready for " << filename << "\n";
      SherpaOnnxDestroyOnlineStream(stream);
      SherpaOnnxFreeWave(wave);
      continue;
    }

    const float *embedding =
        SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor, stream);

    for (int32_t i = 0; i < dim; ++i) {
      avg[i] += embedding[i];
    }
    ++count;

    SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(embedding);
    SherpaOnnxDestroyOnlineStream(stream);
    SherpaOnnxFreeWave(wave);
  }

  if (count > 0) {
    for (int32_t i = 0; i < dim; ++i) {
      avg[i] /= static_cast<float>(count);
    }
  }

  return avg;
}

static std::string UtcTimestamp() {
  using namespace std::chrono;
  auto now = system_clock::now();
  std::time_t t = system_clock::to_time_t(now);
  std::tm tm_utc;
  gmtime_r(&t, &tm_utc);

  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
  return std::string(buf);
}

static std::string DefaultOutputFilename() {
  using namespace std::chrono;
  auto now = system_clock::now();
  std::time_t t = system_clock::to_time_t(now);
  std::tm tm_local;
  localtime_r(&t, &tm_local);

  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_local);
  return std::string("asr_") + buf + ".txt";
}

struct AudioQueue {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::vector<float>> queue;
  bool stopped = false;
};

struct CallbackContext {
  AudioQueue *queue = nullptr;
  int32_t channels = 1;
};

static int32_t OnReadData(OH_AudioCapturer *, void *userData, void *buffer,
                          int32_t length) {
  auto *ctx = static_cast<CallbackContext *>(userData);
  if (!ctx || !ctx->queue || length <= 0) {
    return 0;
  }

  const int32_t bytes_per_sample = static_cast<int32_t>(sizeof(int16_t));
  int32_t total_samples = length / bytes_per_sample;
  if (total_samples <= 0) {
    return 0;
  }

  int32_t channels = std::max(1, ctx->channels);
  int32_t frames = total_samples / channels;
  if (frames <= 0) {
    return 0;
  }

  const int16_t *pcm = static_cast<const int16_t *>(buffer);
  std::vector<float> block;
  block.reserve(frames);

  for (int32_t i = 0; i < frames; ++i) {
    int32_t base = i * channels;
    int32_t sum = 0;
    for (int32_t c = 0; c < channels; ++c) {
      sum += pcm[base + c];
    }
    float mono = static_cast<float>(sum) / static_cast<float>(channels);
    block.push_back(mono / 32768.0f);
  }

  {
    std::lock_guard<std::mutex> lock(ctx->queue->mu);
    ctx->queue->queue.push_back(std::move(block));
  }
  ctx->queue->cv.notify_one();
  return 0;
}

static void ProcessLoop(AudioQueue *queue,
                        const SherpaOnnxVoiceActivityDetector *vad,
                        const SherpaOnnxSpeakerEmbeddingExtractor *extractor,
                        const SherpaOnnxSpeakerEmbeddingManager *manager,
                        const SherpaOnnxOfflineRecognizer *recognizer,
                        int32_t sample_rate, int32_t window_size,
                        float threshold, std::ofstream *out) {
  std::vector<float> buffer;
  buffer.reserve(sample_rate * 2);

  int64_t index = 0;

  auto process_segment = [&](const SherpaOnnxSpeechSegment *segment) {
    if (!segment || segment->n <= 0) {
      return;
    }
    if (segment->n < static_cast<int32_t>(0.5f * sample_rate)) {
      return;
    }

    const SherpaOnnxOnlineStream *spk_stream =
        SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor);
    SherpaOnnxOnlineStreamAcceptWaveform(spk_stream, sample_rate,
                                         segment->samples, segment->n);
    SherpaOnnxOnlineStreamInputFinished(spk_stream);

    std::string speaker = "unknown";
    if (SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor, spk_stream)) {
      const float *embedding =
          SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor,
                                                              spk_stream);
      const char *name = SherpaOnnxSpeakerEmbeddingManagerSearch(manager,
                                                                 embedding,
                                                                 threshold);
      if (name) {
        speaker = name;
        SherpaOnnxSpeakerEmbeddingManagerFreeSearch(name);
      }
      SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(embedding);
    }
    SherpaOnnxDestroyOnlineStream(spk_stream);

    const SherpaOnnxOfflineStream *asr_stream =
        SherpaOnnxCreateOfflineStream(recognizer);
    SherpaOnnxAcceptWaveformOffline(asr_stream, sample_rate, segment->samples,
                                    segment->n);
    SherpaOnnxDecodeOfflineStream(recognizer, asr_stream);
    const SherpaOnnxOfflineRecognizerResult *result =
        SherpaOnnxGetOfflineStreamResult(asr_stream);

    std::string text = result && result->text ? result->text : "";

    if (result) {
      SherpaOnnxDestroyOfflineRecognizerResult(result);
    }
    SherpaOnnxDestroyOfflineStream(asr_stream);

    std::string timestamp = UtcTimestamp();
    std::string line = timestamp + "\t" + std::to_string(index++) + "\t" +
                       speaker + "\t" + text;

    std::cout << line << std::endl;
    if (out && out->is_open()) {
      (*out) << line << "\n";
      out->flush();
    }
  };

  while (true) {
    std::vector<float> block;
    {
      std::unique_lock<std::mutex> lock(queue->mu);
      queue->cv.wait(lock, [&] {
        return queue->stopped || !queue->queue.empty();
      });
      if (queue->queue.empty()) {
        if (queue->stopped) {
          break;
        }
        continue;
      }
      block = std::move(queue->queue.front());
      queue->queue.pop_front();
    }

    buffer.insert(buffer.end(), block.begin(), block.end());

    while (static_cast<int32_t>(buffer.size()) >= window_size) {
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad, buffer.data(),
                                                    window_size);
      buffer.erase(buffer.begin(), buffer.begin() + window_size);
    }

    while (!SherpaOnnxVoiceActivityDetectorEmpty(vad)) {
      const SherpaOnnxSpeechSegment *segment =
          SherpaOnnxVoiceActivityDetectorFront(vad);
      process_segment(segment);
      SherpaOnnxDestroySpeechSegment(segment);
      SherpaOnnxVoiceActivityDetectorPop(vad);
    }
  }

  if (!buffer.empty()) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad, buffer.data(),
                                                  static_cast<int32_t>(
                                                      buffer.size()));
  }
  SherpaOnnxVoiceActivityDetectorFlush(vad);

  while (!SherpaOnnxVoiceActivityDetectorEmpty(vad)) {
    const SherpaOnnxSpeechSegment *segment =
        SherpaOnnxVoiceActivityDetectorFront(vad);
    process_segment(segment);
    SherpaOnnxDestroySpeechSegment(segment);
    SherpaOnnxVoiceActivityDetectorPop(vad);
  }
}

int main(int argc, char **argv) {
  Args args;
  if (!ParseArgs(argc, argv, &args)) {
    return 1;
  }

  signal(SIGINT, HandleSigInt);

  fs::path model_dir = fs::absolute(args.model_dir);
  args.tokens = ResolvePath(model_dir, args.tokens);
  args.paraformer = ResolvePath(model_dir, args.paraformer);
  args.embedding_model = ResolvePath(model_dir, args.embedding_model);
  args.silero_vad_model = ResolvePath(model_dir, args.silero_vad_model);

  if (!FileExists(args.tokens)) {
    std::cerr << "Tokens not found: " << args.tokens << "\n";
    return 1;
  }
  if (!FileExists(args.paraformer)) {
    std::cerr << "Paraformer model not found: " << args.paraformer << "\n";
    return 1;
  }
  if (!FileExists(args.embedding_model)) {
    std::cerr << "Embedding model not found: " << args.embedding_model << "\n";
    return 1;
  }
  if (!FileExists(args.silero_vad_model)) {
    std::cerr << "Silero VAD model not found: " << args.silero_vad_model
              << "\n";
    return 1;
  }

  fs::path speaker_file = fs::absolute(args.speaker_file);
  fs::path enroll_dir = fs::absolute(args.enroll_dir);

  if (args.regenerate_speaker_file || !FileExists(speaker_file.string())) {
    std::string err;
    if (!GenerateSpeakerFile(enroll_dir, speaker_file, &err)) {
      std::cerr << err << "\n";
      return 1;
    }
  }

  SherpaOnnxOfflineParaformerModelConfig paraformer_config{};
  paraformer_config.model = args.paraformer.c_str();

  SherpaOnnxOfflineModelConfig model_config{};
  model_config.debug = args.debug ? 1 : 0;
  model_config.num_threads = args.num_threads;
  model_config.provider = args.provider.c_str();
  model_config.tokens = args.tokens.c_str();
  model_config.paraformer = paraformer_config;

  SherpaOnnxOfflineRecognizerConfig recognizer_config{};
  recognizer_config.decoding_method = "greedy_search";
  recognizer_config.model_config = model_config;
  recognizer_config.feat_config.sample_rate = args.sample_rate;
  recognizer_config.feat_config.feature_dim = args.feature_dim;

  const SherpaOnnxOfflineRecognizer *recognizer =
      SherpaOnnxCreateOfflineRecognizer(&recognizer_config);
  if (!recognizer) {
    std::cerr << "Failed to create offline recognizer" << "\n";
    return 1;
  }

  SherpaOnnxSpeakerEmbeddingExtractorConfig emb_config{};
  emb_config.model = args.embedding_model.c_str();
  emb_config.num_threads = args.num_threads;
  emb_config.debug = args.debug ? 1 : 0;
  emb_config.provider = args.provider.c_str();

  const SherpaOnnxSpeakerEmbeddingExtractor *extractor =
      SherpaOnnxCreateSpeakerEmbeddingExtractor(&emb_config);
  if (!extractor) {
    std::cerr << "Failed to create speaker embedding extractor" << "\n";
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 1;
  }

  int32_t dim = SherpaOnnxSpeakerEmbeddingExtractorDim(extractor);
  const SherpaOnnxSpeakerEmbeddingManager *manager =
      SherpaOnnxCreateSpeakerEmbeddingManager(dim);
  if (!manager) {
    std::cerr << "Failed to create speaker embedding manager" << "\n";
    SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 1;
  }

  std::unordered_map<std::string, std::vector<std::string>> speaker_map;
  std::string err;
  if (!LoadSpeakerFile(speaker_file, &speaker_map, &err)) {
    std::cerr << err << "\n";
    SherpaOnnxDestroySpeakerEmbeddingManager(manager);
    SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 1;
  }

  for (const auto &item : speaker_map) {
    const std::string &name = item.first;
    const std::vector<std::string> &files = item.second;
    auto avg = ComputeAverageEmbedding(extractor, files, args.sample_rate);
    if (!SherpaOnnxSpeakerEmbeddingManagerAdd(manager, name.c_str(),
                                              avg.data())) {
      std::cerr << "Failed to register speaker: " << name << "\n";
      SherpaOnnxDestroySpeakerEmbeddingManager(manager);
      SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
      SherpaOnnxDestroyOfflineRecognizer(recognizer);
      return 1;
    }
  }

  SherpaOnnxVadModelConfig vad_config{};
  vad_config.silero_vad.model = args.silero_vad_model.c_str();
  vad_config.silero_vad.threshold = 0.5f;
  vad_config.silero_vad.min_silence_duration = 0.25f;
  vad_config.silero_vad.min_speech_duration = 0.25f;
  vad_config.silero_vad.max_speech_duration = 10.0f;
  vad_config.silero_vad.window_size = 512;
  vad_config.sample_rate = args.sample_rate;
  vad_config.num_threads = args.num_threads;
  vad_config.debug = args.debug ? 1 : 0;

  const SherpaOnnxVoiceActivityDetector *vad =
      SherpaOnnxCreateVoiceActivityDetector(&vad_config, 100.0f);
  if (!vad) {
    std::cerr << "Failed to create VAD" << "\n";
    SherpaOnnxDestroySpeakerEmbeddingManager(manager);
    SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 1;
  }

  fs::path output_dir = fs::absolute(args.output_dir);
  fs::create_directories(output_dir);
  fs::path output_path;
  if (!args.output_file.empty()) {
    fs::path out = args.output_file;
    if (!out.is_absolute()) {
      out = output_dir / out;
    }
    output_path = out;
  } else {
    output_path = output_dir / DefaultOutputFilename();
  }

  std::ofstream out_file(output_path, std::ios::app);
  if (!out_file) {
    std::cerr << "Failed to open output file: " << output_path << "\n";
    SherpaOnnxDestroyVoiceActivityDetector(vad);
    SherpaOnnxDestroySpeakerEmbeddingManager(manager);
    SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 1;
  }

  std::cout << "Saving results to " << output_path << "\n";
  std::cout << "Started! Press Ctrl+C to stop." << std::endl;

  OH_AudioStreamBuilder *builder = nullptr;
  OH_AudioCapturer *capturer = nullptr;

  if (OH_AudioStreamBuilder_Create(&builder, AUDIOSTREAM_TYPE_CAPTURER) !=
      AUDIOSTREAM_SUCCESS) {
    std::cerr << "Failed to create audio stream builder" << "\n";
    return 1;
  }

  OH_AudioStreamBuilder_SetSamplingRate(builder, args.sample_rate);
  OH_AudioStreamBuilder_SetChannelCount(builder, args.channels);
  OH_AudioStreamBuilder_SetSampleFormat(builder, AUDIOSTREAM_SAMPLE_S16LE);
  OH_AudioStreamBuilder_SetEncodingType(builder, AUDIOSTREAM_ENCODING_TYPE_RAW);
  OH_AudioStreamBuilder_SetLatencyMode(builder, AUDIOSTREAM_LATENCY_MODE_NORMAL);
  OH_AudioStreamBuilder_SetCapturerInfo(builder, AUDIOSTREAM_SOURCE_TYPE_MIC);
  OH_AudioStreamBuilder_SetFrameSizeInCallback(builder,
                                               args.sample_rate / 10);

  AudioQueue queue;
  CallbackContext ctx{&queue, args.channels};
  OH_AudioCapturer_Callbacks callbacks{};
  callbacks.OH_AudioCapturer_OnReadData = OnReadData;
  callbacks.OH_AudioCapturer_OnStreamEvent = nullptr;
  callbacks.OH_AudioCapturer_OnInterruptEvent = nullptr;
  callbacks.OH_AudioCapturer_OnError = nullptr;
  OH_AudioStreamBuilder_SetCapturerCallback(builder, callbacks, &ctx);

  if (OH_AudioStreamBuilder_GenerateCapturer(builder, &capturer) !=
      AUDIOSTREAM_SUCCESS) {
    std::cerr << "Failed to create audio capturer" << "\n";
    OH_AudioStreamBuilder_Destroy(builder);
    return 1;
  }

  std::thread worker([&] {
    ProcessLoop(&queue, vad, extractor, manager, recognizer, args.sample_rate,
                vad_config.silero_vad.window_size, args.threshold, &out_file);
  });

  OH_AudioCapturer_Start(capturer);

  while (!g_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  OH_AudioCapturer_Stop(capturer);

  {
    std::lock_guard<std::mutex> lock(queue.mu);
    queue.stopped = true;
  }
  queue.cv.notify_all();

  worker.join();

  OH_AudioCapturer_Release(capturer);
  OH_AudioStreamBuilder_Destroy(builder);

  SherpaOnnxDestroyVoiceActivityDetector(vad);
  SherpaOnnxDestroySpeakerEmbeddingManager(manager);
  SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
  SherpaOnnxDestroyOfflineRecognizer(recognizer);

  std::cout << "Stopped." << std::endl;
  return 0;
}
