# 视觉模型微调课程实验

必做数据集为 Oxford-IIIT Pet，选做小样本数据集为 Oxford Flowers-102。当前阶段完成 V1、V2 和 V4。项目结果见 [阶段实验报告](report.md)。

- `src/` 包含下载、校验解压与训练代码。
- `configs/` 记录实测配置。运行脚本通过命令行参数和训练代码的默认值复现这些配置。
- `splits/` 保存训练、验证和测试划分。
- `outputs/` 保存 27 次实验的训练日志、测试指标与混淆矩阵。

## 复现

使用 Python 3.12 和支持 CUDA 的 PyTorch。安装 `requirements.txt` 中的依赖，确认 `torch.cuda.is_available()` 为真。在 Linux 或 Windows 的 Git Bash 中运行：

```bash
bash scripts/01_prepare_data.sh
bash scripts/02_run_all.sh
```

可将本地 ViT-B/16 的 `model.safetensors` 路径作为第二个脚本的第一个参数。模型为 [timm 的 ViT-B/16 AugReg](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k)。若要重新训练仓库内已有结果的配置，先把该配置对应的 `outputs` 子目录移走备份。训练代码会跳过已有 `test.json` 的实验。

数据与权重由运行者下载，并保存在本地。现有实验曲线可以直接从各次运行的 `history.csv` 绘制。

## 待完成

V3 全量微调、V3 数据增强消融、曲线图与注意力可视化、错分分析以及正式报告结论。
