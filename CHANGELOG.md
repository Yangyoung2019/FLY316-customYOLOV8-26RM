# Changelog

## v1.0.0

首个公开发布版本，仅保留当前有效模型 `Fly316_armordet`。

- 废弃并移除已验证失败的 V1（投影矫正 / 角点热图）路线及其权重、文档与代码，只保留唯一版本。
- 源码目录重命名为合法 Python 包 `Fly316_armordet/`（去掉连字符别名转换脚本 `fly316_armordect.py`），模型类更名为 `Fly316Armordet`，checkpoint 格式名更新为 `Fly316_armordet`（同时兼容读取旧权重中的 `fly316-v2` 元数据）。
- 开源权重 `weights/Fly316_armordet_best.pt` 与 `weights/Fly316_armordet_best.onnx`。
- 精简测试工程：移除 66 项单元测试与双画面播放器，改为单一测试程序 `test.py`，直接使用 `demo.avi` 逐帧推理并输出标注视频。
- README 增加当前训练数据集分布表，并明确说明当前视频效果不佳来自数据集单一、样本不足。
