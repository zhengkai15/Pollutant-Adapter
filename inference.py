import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.onnx
from loguru import logger
import onnxruntime as ort
import xarray as xr
from tqdm import tqdm
from pathlib import Path
import warnings
import time
warnings.filterwarnings('ignore')

# ===================== 全局配置与工具函数 =====================
def generate_lat_weights():
    """生成纬度权重（用于RMSE计算）"""
    lat = np.linspace(90.0, -90.0, 448, dtype=np.float32)
    weights = np.cos(np.deg2rad(np.abs(lat))).reshape(-1, 1)
    return weights

def modify_channel_time_labels(ds, future_feature_vars, offset_hours=-12):
    """修改指定channel的时间标签（元数据操作，不触碰原始数据）"""
    logger.info(f"修改 {len(future_feature_vars)} 个通道的时间标签，偏移量: {offset_hours}小时")
    # 拆分数据集
    ds_feat = ds.sel(channel=future_feature_vars)
    ds_other = ds.drop_sel(channel=future_feature_vars)
    
    # 修改时间坐标
    new_time = ds_feat.time.to_index() + pd.Timedelta(hours=offset_hours)
    ds_feat = ds_feat.assign_coords(time=new_time)
    
    # 重新合并
    ds_final = xr.concat([ds_other, ds_feat], dim="channel")
    return ds_final

def create_lock_file(dir_path):
    """创建lock文件，标记正在执行"""
    lock_file = dir_path / ".lock"
    if lock_file.exists():
        logger.warning(f"发现lock文件，{dir_path} 可能正在执行或上次执行异常")
        return False
    # 写入当前进程ID和时间，方便排查
    with open(lock_file, 'w', encoding='utf-8') as f:
        f.write(f"pid: {os.getpid()}\n")
        f.write(f"start_time: {pd.Timestamp.now()}\n")
    logger.info(f"创建lock文件: {lock_file}")
    return True

def create_complete_file(dir_path, success=True, message=""):
    """创建complete文件，标记执行完成"""
    complete_file = dir_path / ".complete"
    with open(complete_file, 'w', encoding='utf-8') as f:
        f.write(f"success: {success}\n")
        f.write(f"end_time: {pd.Timestamp.now()}\n")
        if message:
            f.write(f"message: {message}\n")
    logger.info(f"创建complete文件: {complete_file}")

def remove_lock_file(dir_path):
    """移除lock文件"""
    lock_file = dir_path / ".lock"
    if lock_file.exists():
        lock_file.unlink()
        logger.info(f"移除lock文件: {lock_file}")

# ===================== ONNX推理核心类 =====================
class ONNXInferencer:
    def __init__(self, onnx_path, device="cuda"):
        """初始化ONNX推理器（仅加载一次模型）"""
        self.onnx_path = onnx_path
        self.device = device
        self.lat_weights = generate_lat_weights()
        self.ort_session = self._init_onnx_session()
        
    def _init_onnx_session(self):
        """初始化ONNX Runtime会话"""
        logger.info(f"加载ONNX模型: {self.onnx_path}")
        ort.set_default_logger_severity(3)
        options = ort.SessionOptions()
        # 内存优化配置
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.enable_mem_reuse = False
        
        # 设置执行提供者
        try:
            if self.device == "cuda":
                providers = [('CUDAExecutionProvider', {'arena_extend_strategy':'kSameAsRequested'})]
            else:
                providers = ['CPUExecutionProvider']
        except Exception as e:
            logger.warning(f"CUDA初始化失败，切换到CPU: {e}")
            providers = ['CPUExecutionProvider']
        
        # 创建推理会话（仅执行一次）
        ort_session = ort.InferenceSession(
            self.onnx_path,
            sess_options=options,
            providers=providers
        )
        logger.success("ONNX模型加载完成")
        return ort_session
    
    def infer_single_init_time(self, init_time, data, channel, infer_steps=10, output_root="./inference_results"):
        """
        对单个初始时间执行推理并计算RMSE（带文件锁机制）
        Args:
            init_time: 初始时间（pd.Timestamp）
            data: 预处理后的xarray数据集
            channel: 通道列表
            infer_steps: 推理步数
            output_root: 结果输出根目录
        Returns:
            step_rmse_df: 当前初始时间的RMSE结果DataFrame
        """
        # 1. 创建结果存储目录
        time_str = init_time.strftime("%Y%m%d_%H")
        output_dir = Path(output_root) / time_str
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查是否已完成（存在complete文件则跳过）
        complete_file = output_dir / ".complete"
        if complete_file.exists():
            logger.info(f"初始时间 {time_str} 已执行完成，跳过")
            return pd.read_csv(output_dir / f"rmse_results.csv")
        
        # 2. 创建lock文件，防止重复执行
        if not create_lock_file(output_dir):
            return None
        
        try:
            logger.info(f"处理初始时间: {time_str}，结果存储至: {output_dir}")
            
            # 3. 准备输入数据
            try:
                # 初始输入（前12小时 + 当前时刻）
                meteo_np = data.sel(
                    time=[init_time - pd.Timedelta("12H"), init_time]
                ).to_array().values.astype(np.float32)
                
                # 后续时段数据（用于推理迭代）
                meteo_np_4_regression = data.sel(
                    time=slice(init_time + pd.Timedelta("12H"), init_time + pd.Timedelta(f"{infer_steps*12}H"))
                ).to_array().values.astype(np.float32)
                
                if meteo_np_4_regression.shape[1] < infer_steps:
                    raise Exception(f"后续数据不足{infer_steps}步")
            except Exception as e:
                logger.error(f"初始时间 {time_str} 数据读取失败: {e}")
                create_complete_file(output_dir, success=False, message=f"数据读取失败: {str(e)}")
                remove_lock_file(output_dir)
                return None
            
            # 4. 执行推理（恢复原始维度逻辑，不调整维度）
            new_input = meteo_np  # 原始4维输入，不添加batch维度
            step_rmse_results = []
            
            for step in tqdm(range(infer_steps), desc=f"推理 {time_str} step"):
                try:
                    # 执行ONNX推理（硬编码input名称，恢复原始逻辑）
                    ort_inputs = {"input": new_input}
                    ort_outputs = self.ort_session.run(None, ort_inputs)
                    
                    if not ort_outputs or len(ort_outputs) == 0:
                        logger.warning(f"Step {step} 推理结果为空")
                        continue
                    
                    # 保存推理结果
                    output = ort_outputs[0]
                    np.save(output_dir / f"output_{step}.npy", output)
                    
                    # 计算RMSE
                    step_rmse = {"step": step, "init_time": time_str}
                    target_time = init_time + pd.Timedelta(f"{(step+1)*12}H")
                    
                    for idx, c in enumerate(channel[:13]):
                        try:
                            # 获取目标值
                            meteo_target = data.sel(time=target_time).to_array().sel(channel=c).values
                            # 计算加权RMSE
                            error = output[:, :, idx] - meteo_target
                            weighted_mse = np.mean(np.square(error) * self.lat_weights)
                            rmse = np.sqrt(weighted_mse).round(2)
                            step_rmse[c] = rmse
                        except Exception as e:
                            logger.warning(f"计算{c} RMSE失败: {e}")
                            step_rmse[c] = np.nan
                    
                    step_rmse_results.append(step_rmse)
                    
                    # 更新下一步输入（恢复原始逻辑）
                    new_input_init = np.concatenate([ort_outputs[0], meteo_np_4_regression[:, step:step+1, 13:]], axis=2)
                    new_input = np.concatenate([new_input[:, -1:], new_input_init], axis=1)
                    
                except Exception as e:
                    logger.error(f"Step {step} 推理失败: {e}")
                    continue
            
            # 5. 保存当前初始时间的RMSE结果
            if step_rmse_results:
                step_rmse_df = pd.DataFrame(step_rmse_results)
                step_rmse_df.to_csv(output_dir / f"rmse_results.csv", index=False)
                logger.info(f"初始时间 {time_str} RMSE结果已保存")
                # 标记执行成功
                create_complete_file(output_dir, success=True, message=f"成功执行{len(step_rmse_results)}步推理")
                remove_lock_file(output_dir)
                return step_rmse_df
            else:
                raise Exception("无有效推理结果")
        
        except Exception as e:
            logger.error(f"初始时间 {time_str} 执行失败: {e}")
            create_complete_file(output_dir, success=False, message=f"执行失败: {str(e)}")
            remove_lock_file(output_dir)
            return None

# ===================== 主函数 =====================
def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="批量执行ONNX模型推理并计算RMSE（带文件锁）")
    parser.add_argument("--start_time", type=str, default="2022-06-01 00:00:00",
                        help="开始时间（格式：YYYY-MM-DD HH:MM:SS）")
    parser.add_argument("--end_time", type=str, default="2022-11-30 23:59:59",
                        help="结束时间（格式：YYYY-MM-DD HH:MM:SS）")
    parser.add_argument("--infer_steps", type=int, default=10,
                        help="推理步数（默认10步）")
    parser.add_argument("--zarr_path", type=str, default="./cams_fc.zarr",
                        help="ONNX模型路径")
    parser.add_argument("--onnx_path", type=str, default="./model/model.onnx",
                        help="ONNX模型路径")
    parser.add_argument("--output_root", type=str, default="./inference_results",
                        help="结果输出根目录")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                        help="推理设备（cuda/cpu）")
    args = parser.parse_args()
    
    # 配置logger
    logger.add("inference_log.log", rotation="500MB", level="INFO")
    
    # 1. 定义通道列表
    channel = [
        "pm1", "pm2p5", "pm10", "tcco", "tcno2", "tc_no", "gtco3",
        "tcso2", "co_1000", "no_1000", "no2_1000", "so2_1000", "go3_1000",
        "tcc", "d2m", "t2m", "u10m", "v10m", "msl", "z250", "z500",
        "z700", "z925", "z1000", "t250", "t500", "t700", "t925", "t1000", "u250",
        "u500", "u700", "u925", "u1000", "v250", "v500", "v700", "v925", "v1000",
        "ammonia", "black-carbon", "carbon-monoxide", "nitrogen-oxides",
        "non-methane-vocs", "sulphur-dioxide"
    ]
    
    # 2. 加载并预处理数据
    logger.info("加载ZARR数据...")
    data = xr.open_zarr(args.zarr_path).sel(channel=channel)
    
    # 对数变换目标变量
    log1p_target_vars = ["ammonia", "black-carbon", "carbon-monoxide", "nitrogen-oxides", "non-methane-vocs", "sulphur-dioxide"]
    keep_vars = np.setdiff1d(channel, log1p_target_vars)
    data = xr.concat([data.sel(channel=keep_vars), np.log1p(data.sel(channel=log1p_target_vars))], dim="channel")
    
    # 调整维度顺序
    data = data.transpose("time", "channel", ...).sel(channel=channel)
    
    # 修改未来特征的时间标签
    future_feature_vars = channel[13:]
    data = modify_channel_time_labels(data, future_feature_vars, offset_hours=-12)
    
    # 3. 生成需要推理的初始时间列表（仅00/12时次）
    start = pd.to_datetime(args.start_time)
    end = pd.to_datetime(args.end_time)
    init_times = pd.date_range(start=start, end=end, freq="12H")
    logger.info(f"生成初始时间列表: 共{len(init_times)}个时次（{start} 至 {end}，仅00/12时）")
    
    # 4. 初始化ONNX推理器（仅加载一次模型）
    inferencer = ONNXInferencer(args.onnx_path, device=args.device)
    
    # 5. 批量推理每个初始时间
    all_rmse_results = []
    for init_time in init_times:
        step_rmse_df = inferencer.infer_single_init_time(
            init_time=init_time,
            data=data,
            channel=channel,
            infer_steps=args.infer_steps,
            output_root=args.output_root
        )
        if step_rmse_df is not None:
            all_rmse_results.append(step_rmse_df)
    
    # 6. 聚合所有初始时间的RMSE结果
    if all_rmse_results:
        # 合并所有结果
        combined_df = pd.concat(all_rmse_results, ignore_index=True)
        
        # 按step分组计算平均值（或保留所有init_time）
        agg_df = combined_df.groupby("step").agg({c: "mean" for c in channel[:13]}).round(2)
        agg_df.reset_index(inplace=True)
        
        # 保存聚合结果
        agg_output_path = Path(args.output_root) / "aggregated_rmse_results.csv"
        agg_df.to_csv(agg_output_path, index=False)
        logger.success(f"所有初始时间RMSE聚合结果已保存至: {agg_output_path}")
        
        # 保存原始合并结果
        raw_combined_path = Path(args.output_root) / "raw_rmse_results.csv"
        combined_df.to_csv(raw_combined_path, index=False)
        logger.info(f"所有初始时间原始RMSE结果已保存至: {raw_combined_path}")
        
        # 打印聚合结果
        logger.info("\n===== 按Step聚合的RMSE结果 =====")
        print(agg_df)
    else:
        logger.warning("无有效推理结果，未生成聚合CSV")

if __name__ == "__main__":
    main()