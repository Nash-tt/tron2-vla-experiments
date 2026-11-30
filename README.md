# TRON2 VLA 实验

TRON2 双臂抓娃娃入盒实验。项目包含 RealSense 三路采集、OpenPI π0.5 checkpoint 推理、保留集回放、真机客户端和网络延迟基准。其中模型在服务器返回预测，本地客户端负责机器人通信。

| 入口 | 用途 |
| --- | --- |
| `python -m tron2_vla.server` | GPU 推理服务与保留集回放 |
| `python -m tron2_vla.benchmark` | 合成图像端到端延迟和动作一致性测试 |
| `python -m tron2_vla.live` | 合成输入、真机只读推理和显式动作下发 |
| `python -m tron2_vla.camera_diagnostic` | 三相机启动顺序及并行采集诊断 |
| `python tools/check_lerobot_dataset.py` | 原始 LeRobot v3 数据只读审计 |

## 实验结果

- **保留集回放**覆盖 12 个 episode、24 个采样点。50 步双臂关节 MAE 为 **0.0345 rad**，保持当前状态的基线为 **0.0533 rad**。
- **真机原始图像请求**共 70 次，中位往返 **7.10 s**，服务端接收请求体 **6.69 s**，模型计算 **106 ms**。
- **A100 合成输入测试**中，JPEG 质量 95 的往返中位数 **245 ms**，20 次全部低于 1 s。等比例缩放后的 RGB + gzip 中位数 **808 ms**，与同进程原尺寸 RGB 的动作逐值一致，20 次中 15 次低于 1 s。

详细口径和局限见 [技术文档](docs/experiment.md)。环境、命令和故障排查见 [复现指南](docs/runbook.md)。可机器读取的汇总数据见 [results/summary.json](results/summary.json)。

## 快速验证

GPU 服务和本地回环隧道就绪后，在客户端运行以下命令。

```bash
python -m pip install -e .
python -m tron2_vla.live --dry-run --image-format jpeg224
python -m tron2_vla.benchmark --samples 20 --output runs/benchmark.json
```

这两个命令使用合成输入。运行真机需要自行提供相机序列号和机器人地址，动作下发还需要显式指定机器人 ID 和 `--execute`。数据集、checkpoint、tokenizer、真机画面及设备与登录信息由实验环境单独管理。

协议的本地测试可用 `python -m unittest discover -s tests` 运行。
