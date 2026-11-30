# 复现指南

以下命令在项目根目录运行。先替换示例里的路径、主机和设备参数。

## 1. GPU 端推理

使用已安装 CUDA/JAX 的 OpenPI 环境及与 checkpoint 匹配的模型定义。历史测试使用 Python 3.11、JAX 0.5.3、A100 40 GB。相关 OpenPI 源码基线见 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)。GPU 环境和模型资产需要另行准备。

checkpoint 目录包含 `params/` 和 `assets/tron2/norm_stats.json`。还需要单独的 PaliGemma tokenizer 文件。以下命令启动服务。

```bash
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m tron2_vla.server \
  --checkpoint /path/to/checkpoint/2999 --tokenizer /path/to/tokenizer.model \
  --serve --port 18770
```

`--noise-seed 50123` 可用于固定噪声的传输对照。常规推理省略该选项。服务绑定 `127.0.0.1`。在 Mac 终端执行以下命令建立隧道。

```bash
ssh -N -L 127.0.0.1:18770:127.0.0.1:18770 -p "$SSH_PORT" "$SSH_USER@$SSH_HOST"
```

`GET /health` 返回服务状态。首次推理会编译 GPU 路径，使用干跑或基准预热。

## 2. 无实机基准

在 Mac 的虚拟环境安装本项目，依赖包括 NumPy、Pillow 和 websocket-client。

```bash
python -m pip install -e .
python -m tron2_vla.live --dry-run --image-format rgb224
python -m tron2_vla.benchmark \
  --formats rgb8 rgb224 jpeg224 --samples 20 --output runs/benchmark.json
```

基准在 Mac 生成三张合成图，按格式分别预热后交替运行，保存客户端准备、请求往返、服务端接收请求体和模型计算时长。需要动作对照时，用固定噪声启动服务。动作逐值一致性只反映给定输入和该次服务进程。

## 3. 数据审计和保留集回放

原始 LeRobot v3 数据审计需要 PyArrow 21 或更新版本。全视频检查还需 FFmpeg 或 imageio-ffmpeg。审计将报告写到新的目录。

```bash
python tools/check_lerobot_dataset.py /path/to/lerobot-v3 --output reports/v3-audit
```

保留集回放需要最终 LeRobot v2.1 训练数据、PyAV 和 PyArrow。split JSON 包含 `train_episodes` 与 `validation_episodes` 两组 0-based episode ID。历史指标使用 12 个与训练集合不重叠的验证 ID。

```bash
python -m tron2_vla.server \
  --checkpoint /path/to/checkpoint/2999 --tokenizer /path/to/tokenizer.model \
  --dataset /path/to/lerobot-v2.1 --split /path/to/split.json \
  --report runs/heldout.json
```

回放报告包含观测状态和轨迹。发布汇总时只提取指标。GPU 训练参数和数据加工记录见 [技术文档](experiment.md)。

## 4. Mac 三相机和真机

安装 librealsense，确认实际 SDK 序列号。相机脚本默认读取 Homebrew ARM 的库路径 `/opt/homebrew/opt/librealsense/lib/librealsense2.dylib`。macOS 上如果普通账户打不开传感器，按厂商方式只提升需要 USB 的进程。 [RealSense macOS 安装文档](https://github.com/realsenseai/librealsense/blob/master/doc/installation_osx.md)

```bash
sudo /opt/homebrew/bin/rs-enumerate-devices --no-eth -s
sudo "$PYTHON" -B -X faulthandler -m tron2_vla.camera_diagnostic \
  --seconds 10 --first cam_left_wrist --serials "$HIGH" "$RIGHT" "$LEFT"
```

`$PYTHON` 为装有项目依赖的 Python 绝对路径。三相机诊断只访问相机。单路超时可用 `python -m tron2_vla.capture --serial "$LEFT" --seconds 5 --output captures/left` 检查。重跑前结束仍在占用相机的采集程序。

采集和推理跑通后，现场确认相机角色、机器人开发者模式、关节顺序、夹爪比例与急停。使用以下命令运行只读入口。

```bash
sudo "$PYTHON" -B -X faulthandler -m tron2_vla.live --infer-only \
  --robot-host "$ROBOT_HOST" --left-camera "$LEFT" --high-camera "$HIGH" \
  --right-camera "$RIGHT" --image-format rgb8
```

上机动作测试由现场人员发起。用同一命令改为 `--execute --robot-id "$ROBOT_ID"` 并输入 `START`。客户端验证响应、关节角范围、控制器身份和夹爪确认。遇到错误会停止发送后续动作，`Ctrl+C` 也会停止发送。此操作不代替硬件急停，限位检查不提供碰撞检测。首次迁移到 JPEG 或 RGB 224 时，先用只读观测验证图像和输出再启动动作。
