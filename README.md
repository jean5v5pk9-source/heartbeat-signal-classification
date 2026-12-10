# Heartbeat Signal Classification

本仓库用于四分类心跳信号实验与团队协作。最终方案为轻量级1D CNN与LightGBM的概率融合；固定验证集Macro F1为`0.98353`。

## 主要输出

- `实验结果摘要.md`：简洁实验和结果说明；
- `results/submission.csv`：20,000条测试样本的四类别概率；
- `figures/`：三张结果图；
- `models/cnn_full.pt`与`models/lightgbm.joblib`：最终模型；
- `src/`：数据审计、特征、筛选、训练、验证、推理和绘图代码。

## 运行顺序

已有模型可直接生成最终提交：

```bash
python src/finalize.py
```

完整复现实验和训练：

```bash
python src/audit_data.py
python src/screen_representations.py
python src/screen_models.py
python src/train_cnn.py
python src/validate_blend.py
python src/train_full_cnn.py
python src/predict_lightgbm.py
python src/predict_cnn.py
python src/blend_submission.py
python src/plot_results.py
```

`finalize.py`会在独立进程中运行LightGBM和CNN推理，避免macOS下OpenMP与MPS原生运行库在同一进程中的冲突。

macOS运行LightGBM需要OpenMP：

```bash
brew install libomp
```

核心Python依赖：`numpy scipy scikit-learn PyWavelets torch lightgbm joblib matplotlib`。

## 数据说明

GitHub普通仓库不允许单文件超过100 MB，因此原始`train.csv`、`testA.csv`和可重建的`data/cache/`不纳入版本控制。团队成员应将课程提供的数据放入`data/`；具体见[`data/README.md`](data/README.md)。

模型、实验JSON、最终提交、图表和完整代码均保留在仓库中。大型原始数据的完整离线交付包另行共享。
