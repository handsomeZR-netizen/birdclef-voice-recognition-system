# 基于声音的鸟类识别系统

> 一个面向“智慧语音识别技术”课程展示的自然声景识别项目：从 BirdCLEF 2026 数据出发，把鸟鸣与动物声识别拆解为语音信号处理、声学特征工程、传统机器学习、轻量深度学习、泛化验证和网页端可解释演示。

本仓库不是单纯堆一个分类器，而是做了一条完整的声音识别链路：**原始音频 → 预处理 → STFT / Mel / MFCC → 161 维声学特征 → 传统 ML 与 CNN / CRNN 对比 → GroupKFold 泛化分析 → Gradio 网页展示**。  
项目适合作为课程大作业、答辩展示、语音特征工程案例和小样本多标签声音识别实验参考。

![系统演示界面](report/figures/ui/ui_mockup.png)

## 项目亮点

- **课程技术覆盖完整**：包含预加重、分帧加窗、短时傅里叶变换、Mel 滤波器组、log-Mel 频谱、MFCC、Delta、Delta-Delta、基音、RMS 能量、音色与节奏特征。
- **不是只报高分**：随机 KFold 下的高指标会被 GroupKFold 重新检验，报告中明确讨论同源窗口泄露和跨录音环境泛化。
- **传统机器学习与深度学习并行**：比较 Logistic Regression、Linear SVM、Random Forest、KNN、CNN、CRNN，并给出消融和增强实验。
- **网页端可演示**：Gradio 页面支持上传音频、点击验证样例、查看 Top-3 模型分数、波形、log-Mel、MFCC、基音、RMS、起音事件和语音识别流程图。
- **报告和答辩材料完整**：包含课程报告 PDF、答辩 PPT、答辩大纲和实验产物，方便老师检查“代码、结果、演示、文档”四个维度。

## 技术路线

```text
BirdCLEF 2026 音频
        │
        ├─ 数据读取与标签统计
        │
        ├─ 5 秒窗口切分与音频预处理
        │      ├─ 单声道化
        │      ├─ 重采样到 32 kHz
        │      └─ 幅度归一化
        │
        ├─ 声学特征构造
        │      ├─ MFCC / Delta / Delta-Delta
        │      ├─ pitch / RMS / onset
        │      └─ spectral centroid / bandwidth / rolloff / ZCR
        │
        ├─ 模型训练与验证
        │      ├─ Logistic Regression / Linear SVM / Random Forest / KNN
        │      ├─ CNN log-Mel
        │      ├─ CRNN log-Mel
        │      └─ GroupKFold 与 SpecAugment 对照
        │
        └─ Gradio 网页端演示
               ├─ Top-3 模型分数
               ├─ 声学特征可视化
               └─ 语音识别流程可视化
```

## 关键结果

| 实验模块 | 方法 | macro ROC-AUC | mAP | 说明 |
|---|---:|---:|---:|---|
| 传统机器学习 | Random Forest | 0.9722 | 0.8366 | 随机 KFold 下排序指标最高 |
| 分组验证 | Random Forest + GroupKFold | 0.7944 | 0.4951 | 更接近跨录音环境泛化 |
| 深度学习 | CNN log-Mel | 0.9027 | 0.4027 | 频谱图基线 |
| 深度学习 | CRNN log-Mel | 0.9228 | 0.5053 | 相比 CNN 更适合 5 秒声音事件 |
| 增强实验 | CRNN + SpecAugment | 0.8688 | 0.3176 | 当前强掩蔽配置下性能下降 |

最值得答辩时强调的一点是：**随机 KFold 的高分说明特征有效，但不能直接代表真实泛化能力；GroupKFold 的下降说明同一录音环境切出的窗口会造成乐观估计。**  
因此，本项目的主线不是“模型分数越高越好”，而是“声音特征是否有效、验证协议是否可信、模型输出是否可解释”。

## 网页端演示

启动后，系统会打开一个本地 Gradio 页面，支持上传 WAV 音频或点击仓库内置验证音频。

```powershell
python app.py
```

浏览器访问：

```text
http://127.0.0.1:7860/
```

网页端包含三个主要标签页：

- **识别结果**：上传音频、播放音频、查看 Top-3 标签、学名、类别和模型分数。
- **语音特征分析**：展示波形、log-Mel、MFCC、基音 f0、RMS 能量、起音事件和特征摘要。
- **语音识别流程**：把预加重、STFT、Mel 滤波器组、MFCC、一阶差分、二阶差分、音色与节奏特征串成可观察流程。

![声学特征总览](report/figures/ui/feature_inspector.png)

## 快速开始

### 1. 克隆仓库

```powershell
git clone <你的仓库地址>
cd <仓库目录>
```

### 2. 创建环境

推荐使用 Python 3.10 或 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果使用 Conda：

```powershell
conda create -n birdclef_voice python=3.10 -y
conda activate birdclef_voice
pip install -r requirements.txt
```

### 3. 准备数据

本仓库不提交完整 BirdCLEF 2026 原始音频。请从 Kaggle 下载数据后放入：

```text
birdclef-2026/
  train.csv
  taxonomy.csv
  train_audio/
  train_soundscapes/
  train_soundscapes_labels.csv
```

为了方便老师直接验证网页端，仓库保留了少量 `web_test_audio/` 样例音频，可直接在页面中点击测试。

### 4. 启动网页端

```powershell
python app.py
```

### 5. 运行烟测

```powershell
python scripts/run_ui_smoke_test.py
```

该脚本会加载 UI 模型，读取一段验证音频，跑完整推理与可视化生成流程，并输出 Top-3 结果。

## 复现实验命令

完整复现实验需要先准备 BirdCLEF 2026 数据集。

```powershell
# Step 1: 数据读取、结构校验与 EDA
python scripts/run_step1_eda.py

# Step 2: 5 秒窗口与 161 维声学特征
python scripts/run_step2_features.py

# Step 3: 传统机器学习模型
python scripts/run_step3_ml.py

# Step 3b: 特征消融实验
python scripts/run_step3b_ablation.py

# Step 3c: GroupKFold 同源泄露分析
python scripts/run_step3c_groupcv.py

# Step 4: CNN log-Mel
python scripts/run_step4_mel_cache.py
python scripts/run_step4_cnn.py

# Step 4b: CRNN
python scripts/run_step4b_crnn.py

# Step 4c: SpecAugment 对照实验
python scripts/run_step4c_crnn_specaug.py
```

## 目录结构

```text
.
├─ app.py                         # Gradio 网页入口
├─ src/
│  ├─ birdclef_step1/             # 数据读取、校验和 EDA
│  ├─ birdclef_step2/             # 窗口切分、预处理和特征提取
│  ├─ birdclef_step3/             # 传统机器学习模型与指标
│  ├─ birdclef_step4/             # CNN / CRNN 频谱模型
│  ├─ birdclef_shared/            # 进度记录、绘图主题、运行环境
│  └─ birdclef_ui/                # UI 推理与语音特征可视化
├─ scripts/                       # 分步骤实验脚本
├─ artifacts/                     # 关键实验结果、图表、模型权重
├─ report/                        # 课程报告、答辩 PPT 与可视化材料
├─ web_test_audio/                # 网页端验证音频
├─ requirements.txt
└─ README.md
```

## 证明材料

- 课程报告：[`report/19230444徐子锐基于声音的鸟类识别系统_课程报告_JCIP.pdf`](report/19230444徐子锐基于声音的鸟类识别系统_课程报告_JCIP.pdf)
- 答辩 PPT：[`report/答辩ppt/基于声音的鸟类识别系统_答辩PPT.pptx`](report/答辩ppt/基于声音的鸟类识别系统_答辩PPT.pptx)
- 答辩大纲：[`report/答辩大纲.md`](report/答辩大纲.md)
- 网页测试音频：[`web_test_audio/`](web_test_audio/)
- 关键实验结果：[`artifacts/`](artifacts/)

## 数据与模型说明

本项目使用 BirdCLEF 2026 数据组织实验。由于原始训练音频体积较大，且数据来源属于 Kaggle 竞赛数据，本仓库只保留必要的元数据、实验产物、小型验证音频和模型权重。完整数据请从 Kaggle 官方页面下载后放入 `birdclef-2026/`。

网页端默认加载：

```text
artifacts/step4/models/best_model_fold1.pt
artifacts/step4/models/model_config.json
artifacts/step4/models/label_columns.json
artifacts/step2/tables/active_labels.csv
```

## 项目标签

`birdclef` · `audio-classification` · `bioacoustics` · `speech-processing` · `mfcc` · `log-mel` · `crnn` · `machine-learning` · `gradio` · `course-project`

## 作者

徐子锐  
南京师范大学 计算机与电子信息学院 / 人工智能学院  
课程项目：智慧语音识别技术
