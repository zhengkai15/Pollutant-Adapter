# /bin/bash 
set -x
# onnxruntime-gpu-1.19.0 
python inference.py \
  --start_time "2022-06-01 00:00:00" \
  --end_time "2022-11-30 23:59:59" \
  --infer_steps 10 \
  --onnx_path "./model/model.onnx" \
  --zarr_path "./data/cams_fc.zarr" \
  --output_root "./inference_results" \
  --device cuda