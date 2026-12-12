# Latent Lab · Windows 便携版

将整个文件夹解压到可写目录，保留 `_internal`，双击 `LatentLab.exe` 打开桌面工作台。桌面窗口需要 WebView2。也可在本目录用 PowerShell 运行 `.\LatentLab.exe --browser`。

GitHub 发布的 Windows 包内置 CPU 版 PyTorch。小型训练、字符快照探针和历史回放可离线使用。外部推理需另行启动 Ollama 或兼容服务。使用 Hugging Face 模型须另备模型文件或联网下载。

首次启动会在程序旁创建 `data`。升级前先退出运行中的程序并备份整个数据目录。可设置环境变量 `LATENTLAB_DATA` 指定其他位置。同一数据目录同时只有一个任务调度者。

分享实验结果建议使用指标摘要。完整 ZIP 和完整报告可能包含输入原文、模型路径、笔记及日志。导入第三方实验包前请核对来源。
