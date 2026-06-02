# PA
CAMS全球大气污染物预报模型PA: Meteorology–Pollution Decoupling Enables

## 项目简介
PA 是基于**CAMS（Copernicus Atmosphere Monitoring Service）**数据训练的全球大气污染物预报模型，采用 ONNX 格式部署，支持 GPU/CPU 高性能推理, [model](https://drive.google.com/drive/folders/1OS7YCLwHlPSNZpM4Rs5G5dlEdEbWEmPx?usp=drive_link)。

模型可预报**全球格点**的多种关键大气污染物（PM1/PM2.5/PM10、臭氧、一氧化碳、氮氧化物、二氧化硫、氨气、黑碳等），同时融合气象要素辅助预报，支持最长**120小时（10步×12小时）**滚动预报，并自动计算各预报步的加权 RMSE 精度指标。

## 项目结构
```
PA/
├── data/            # 存放输入的 CAMS ZARR 格式数据
├── model/           # 模型文件目录 
│   ├── model.data   # 模型参数文件
│   └── model.onnx   # ONNX 推理模型
├── inference.py     # 核心推理与精度评估脚本
├── reamde.md        # readme
└── run.sh           # 一键运行脚本
```

## 核心功能
- ✅ **ONNX 模型高效推理**：一次加载模型，批量执行多时次预报
- ✅ **全球污染物预报**：支持 PM1/PM2.5/PM10、O₃、CO、NO、NO₂、SO₂、NH₃、BC 等关键污染物
- ✅ **滚动时序预报**：最长 10 步（120小时）12小时间隔滚动预报
- ✅ **自动精度评估**：基于纬度加权计算 RMSE，输出逐通道、逐预报步精度
- ✅ **完整日志记录**：运行日志、错误信息、进度实时输出
- ✅ **GPU/CPU 自适应**：自动检测 CUDA，无 GPU 时切换 CPU 推理

## 环境依赖
### 基础环境
- Python 
- CUDA 11.x+（可选，GPU 推理）

### 安装依赖
```bash
pip install numpy pandas torch onnxruntime xarray tqdm loguru argparse
```

### 推荐一键安装
```bash
pip install -r requirements.txt
```

## 快速开始
### 1. 准备数据
将 CAMS 预报 ZARR 数据放入 `data/` 目录，默认数据路径：`./data/cams_fc.zarr`

### 2. 运行推理
#### 方式 1：直接运行 Python 脚本
```bash
# GPU 推理（默认）
python inference.py \
  --start_time "2022-06-01 00:00:00" \
  --end_time "2022-11-30 23:59:59" \
  --infer_steps 10 \
  --zarr_path "./data/cams_fc.zarr" \
  --onnx_path "./model/model.onnx" \
  --output_root "./inference_results" \
  --device cuda

# CPU 推理
python inference.py --device cpu
```

### 3. 查看结果
推理完成后，结果保存在 `inference_results/`：
- `YYYYMMDD_HH/`：单个时次的预报结果（.npy）+ 单时次 RMSE
- `aggregated_rmse_results.csv`：所有时次按预报步聚合的平均 RMSE（最终精度）
- `raw_rmse_results.csv`：所有时次原始 RMSE 结果
- `inference_log.log`：完整运行日志

## 命令行参数说明
| 参数名 | 说明 | 默认值 |
|-------|------|--------|
| `--start_time` | 预报起始时间 | 2022-06-01 00:00:00 |
| `--end_time` | 预报结束时间 | 2022-11-30 23:59:59 |
| `--infer_steps` | 预报步数（1步=12小时） | 10 |
| `--zarr_path` | CAMS 数据路径 | ./cams_fc.zarr |
| `--onnx_path` | ONNX 模型路径 | ./model/model.onnx |
| `--output_root` | 结果输出目录 | ./inference_results |
| `--device` | 推理设备（cuda/cpu） | cuda |

## 预报变量列表
### 污染物变量（13个，RMSE 计算目标）
`pm1`, `pm2p5`, `pm10`, `tcco`, `tcno2`, `tc_no`, `gtco3`, `tcso2`, `co_1000`, `no_1000`, `no2_1000`, `so2_1000`, `go3_1000`

### 气象辅助变量（26个）
`tcc`, `d2m`, `t2m`, `u10m`, `v10m`, `msl`, `z250`, `z500`, `z700`, `z925`, `z1000`, `t250`, `t500`, `t700`, `t925`, `t1000`, `u250`, `u500`, `u700`, `u925`, `u1000`, `v250`, `v500`, `v700`, `v925`, `v1000`

### 排放源变量（6个）
`ammonia`, `black-carbon`, `carbon-monoxide`, `nitrogen-oxides`, `non-methane-vocs`, `sulphur-dioxide`

## 核心特性说明
### 1. 纬度加权 RMSE
针对全球格点数据，使用**纬度余弦加权**计算 RMSE，消除高纬度格点稀疏带来的精度偏差。

### 2. 断点续跑
- 运行时创建 `.lock` 文件，防止重复执行
- 完成后创建 `.complete` 标记，再次运行自动跳过已完成时次
- 异常退出自动清理锁文件并记录错误信息

### 3. 数据预处理
- 对排放源变量执行 `log1p` 标准化
- 自动调整气象特征时间标签（偏移-12小时）
- 统一维度格式，适配模型输入

## 日志与监控
- 实时进度条展示推理进度
- 日志文件 `inference_log.log` 自动按 500MB 切割
- 关键步骤、错误、警告清晰标记，便于问题排查

## 许可证
本项目仅供学术研究与非商业用途使用。

## 联系方式
如有问题或改进建议，欢迎提交 Issue。
