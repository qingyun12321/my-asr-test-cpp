# my-asr-test-cpp (OpenHarmony)

基于 sherpa-onnx C API + OHOS AudioCapturer 的离线 **说话人识别 + VAD + ASR** 示例。
实现效果与 `my-asr-test` 类似：麦克风实时输入，自动分段识别，输出 `timestamp\tindex\tspeaker\ttext`。

## 目录结构

- `src/`：C++ 源码
- `models/`：模型文件（Paraformer / Silero VAD / WeSpeaker）
- `data/`：说话人 enrollment 数据
- `speaker.txt`：说话人注册文件（相对路径，便于整体拷贝）
- `third_party/sherpa-onnx/`：已复制的头文件与 so 库
- `bin/`：构建后的可执行文件输出目录

## 构建（OHOS 5.1, arm64）

在宿主机上安装 OpenHarmony Command Line Tools（含 native SDK）。
设置 `OHOS_SDK_NATIVE_DIR` 环境变量，指向 `.../command-line-tools/sdk/default/openharmony/native`。

```bash
export OHOS_SDK_NATIVE_DIR=/path/to/command-line-tools/sdk/default/openharmony/native
./build.sh
```

构建产物：`bin/my_asr_test`

## 运行（开发板）

将整个 `my-asr-test-cpp` 文件夹拷贝到开发板，例如：

```bash
# 示例（路径仅供参考）
hdc file send my-asr-test-cpp /data/local/tmp/
```

在开发板上运行：

```bash
cd /data/local/tmp/my-asr-test-cpp
chmod +x run.sh bin/my_asr_test
./run.sh
```

如需重新生成说话人注册文件（比如新增 enrollment 音频）：

```bash
./run.sh --regenerate-speaker-file
```

## 常用参数

- `--model-dir`：模型目录（默认 `./models`）
- `--tokens` / `--paraformer` / `--embedding-model` / `--silero-vad-model`
- `--threshold`：说话人匹配阈值（默认 0.6）
- `--num-threads`：线程数
- `--sample-rate`：采样率（默认 16000）

## 说明

- 使用 AudioCapturer 自动选择系统麦克风（SourceType.MIC）。
- `speaker.txt` 使用相对路径，整体拷贝后仍可直接使用。
- 如果设备权限限制导致无法采集麦克风，请确保系统已授予麦克风权限。
