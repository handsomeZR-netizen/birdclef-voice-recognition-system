# 基于声音的鸟类识别系统：课程大作业实施指导（面向 Codex / 工程实现）

> 项目名称：基于声音的鸟类识别系统  
> 数据集：BirdCLEF 2026  
> 目标定位：**以语音识别/音频信号处理知识链路为主线**完成课程项目，而不是一味追求重型深度学习刷榜方案。  
> 适用对象：想快速把项目做出来、讲清楚、写清楚、展示清楚，并方便交给 Codex 继续落地实现。

---

## 0. 先讲结论：这门课应该怎么做最稳

这个题目表面上是“鸟类识别”，但从技术本质看，它更接近：

- **环境音频 / 生物声学识别**
- **多标签音频分类**
- **短时窗声学特征分析**
- **传统特征工程 + 轻量深度学习的组合项目**

因此，**最适合课程大作业的路线**不是直接卷 Transformer / Mamba / LLM，而是采用“三层结构”：

### 推荐三层路线

#### 第 1 层：语音信号处理与特征工程
围绕这些知识点展开：

- 重采样（resample）
- 归一化（normalize）
- 分帧（framing）
- 时频分析（STFT / Mel 频谱）
- MFCC
- pitch（音高）
- volume / RMS（音量）
- timbre（音色：频谱质心、带宽、平坦度、对比度等）
- audio rate（鸣叫节奏/事件密度/起伏速率）

这是你项目最应该讲透的部分，因为这正是“语音识别技术”的核心基础。

#### 第 2 层：传统机器学习模型
用手工特征构建：

- KNN
- SVM
- Random Forest
- Logistic Regression / One-vs-Rest
- XGBoost（可选，不是必须）

这样能很好满足“传统机器学习”要求，而且非常适合课程答辩。

#### 第 3 层：轻量深度学习模型
做一个**不重但能体现深度学习**的版本即可：

- 2D CNN + log-Mel 频谱图
- CNN + BiLSTM / GRU（可选）
- 小型 CRNN（可选）

> 不推荐把主要精力放在 Transformer / Mamba / LLM。  
> 原因：课程项目会更看重“你是否真正理解音频识别链路”，而不是“你是否堆了最复杂的模型”。

---

# 1. 对 BirdCLEF 2026 的正确理解

## 1.1 它不是普通单标签分类

BirdCLEF 2026 官方任务不是“给一段音频输出唯一类别”，而是：

- 对**声景录音（soundscape）**进行识别
- **每一行提交对应一个 5 秒时间窗口**
- 需要输出**每个物种出现的概率**
- 本质是**多标签分类 / 排序问题**

这点很重要。  
因此在课程项目中，建议你也采用：

- **5 秒窗口切分**
- 一个窗口内可能存在多个物种
- 输出各类别概率，再取 Top-K 或最大概率类别展示

这样你的项目会和官方任务形式一致，答辩时很加分。

---

## 1.2 这个比赛有明显工程约束

BirdCLEF 2026 官方还有一些关键现实约束：

- 官方评测是 **macro ROC-AUC**
- 会**跳过没有正样本的类别**
- 提交是 **CPU Notebook**
- **90 分钟运行限制**
- GPU 提交受限

这说明：  
**BirdCLEF 2026 本身就不鼓励无脑堆超大模型**。  
对于课程项目来说，这反而是好事——你完全可以理直气壮地选择：

- 轻量特征工程
- 小模型
- 强调可解释性
- 强调工程效率
- 强调用户界面可部署性

---

## 1.3 BirdCLEF 2026 的数据特点

官方信息显示，本届任务基于巴西 Pantanal 湿地录音，目标不只包含鸟类，也包含：

- birds
- amphibians
- mammals
- reptiles
- insects

所以严格说，这更像**多物种声学识别**。  
但你的课程项目题目写的是“鸟类识别系统”，你完全可以在报告里这样处理：

### 推荐写法
> 本项目基于 BirdCLEF 2026 数据集构建，以“鸟类声音识别”为主体研究目标，同时承认原始数据中可能包含其他野生动物声源和复杂背景噪声，因此在工程实现中将其视作真实自然声景下的生物声学识别任务。

这样写很稳，既不偏离题目，又尊重数据集事实。

---

# 2. 课程项目的最佳目标设定

你的最终目标，不应该是“复现 Kaggle 冠军”，而应该是：

## 2.1 课程版目标
1. 使用 BirdCLEF 2026 数据构建鸟类/生物声学分类系统  
2. 展示完整音频识别流程：预处理 → 特征提取 → 建模 → 评估 → 展示  
3. 对比传统机器学习与深度学习  
4. 给出可解释的实验分析  
5. 实现一个可演示的可视化界面  

## 2.2 最佳答辩关键词
你答辩时应该反复强调：

- “本项目重点突出音频信号处理基础”
- “采用 MFCC、pitch、RMS、谱特征等语音识别常用特征”
- “传统机器学习模型用于验证特征有效性”
- “轻量深度学习模型进一步提升性能”
- “在真实自然声景中考虑噪声、重叠声源与泛化问题”
- “兼顾识别性能、解释性与系统可部署性”

---

# 3. 技术路线总览（推荐直接照此实施）

## 3.1 总体架构

```text
原始音频
  ↓
数据清洗 / 预处理
  ↓
5秒窗口切分
  ↓
特征提取
  ├─ 传统特征：MFCC / Pitch / RMS / 谱特征 / 节奏特征
  └─ 深度特征：Log-Mel Spectrogram
  ↓
模型训练
  ├─ 传统机器学习：KNN / SVM / RF / LR
  └─ 深度学习：CNN / CRNN
  ↓
交叉验证与评估
  ↓
误差分析
  ↓
前端展示（Gradio / Streamlit）
```

---

# 4. 环境与数据下载

## 4.1 你本地已有 Kaggle CLI，可以直接这样做

先确保你已经：

- 安装好 `kaggle`
- 放好了 `kaggle.json`
- 在网页端加入 BirdCLEF 2026 竞赛并接受规则

### 常用命令

```bash
kaggle competitions list -s birdclef
kaggle competitions files -c birdclef-2026
kaggle competitions download -c birdclef-2026 -p data/raw
```

下载后解压：

```bash
cd data/raw
unzip birdclef-2026.zip -d birdclef2026
```

如果是分卷或多个压缩包，逐个解压即可。

---

## 4.2 建议的项目目录

```text
bird-audio-project/
├─ data/
│  ├─ raw/
│  │  └─ birdclef2026/
│  ├─ interim/
│  │  ├─ windows_5s/
│  │  ├─ features_tabular/
│  │  └─ spectrograms/
│  └─ processed/
│     ├─ train_metadata.csv
│     ├─ ml_features.csv
│     └─ dl_index.csv
├─ notebooks/
│  ├─ 01_eda.ipynb
│  ├─ 02_feature_engineering.ipynb
│  ├─ 03_ml_baselines.ipynb
│  ├─ 04_cnn_baseline.ipynb
│  └─ 05_error_analysis.ipynb
├─ src/
│  ├─ config.py
│  ├─ utils/
│  ├─ data/
│  ├─ features/
│  ├─ models/
│  ├─ training/
│  ├─ evaluation/
│  └─ ui/
├─ app.py
├─ requirements.txt
└─ README.md
```

---

# 5. 数据理解与采样策略

## 5.1 先不要急着训练

第一步必须做 EDA（探索性分析）：

- 查看类别数量与长尾分布
- 查看每个类别样本数
- 查看音频时长分布
- 查看采样率分布
- 查看单标签/多标签情况
- 查看不同数据源（train_audio / soundscapes）的差异
- 随机听一些样本，建立直觉

### 你应该特别关注的问题
1. 类别是否严重不平衡  
2. 某些类别是否非常少  
3. 声景数据是否比单一录音更难  
4. 背景噪声、风声、虫鸣、人声是否明显  
5. 同一段音频是否存在多个物种重叠  

---

## 5.2 推荐采用 5 秒窗口切分

因为官方提交本身就是 5 秒窗口，所以课程项目也推荐统一采用：

- **window length = 5.0 s**
- overlap 可选：0% 或 50%

### 为什么 5 秒合适
- 与官方任务一致
- 足够覆盖大多数短时鸟鸣模式
- 便于统一特征长度
- 便于传统机器学习构造固定维度特征向量
- 便于 UI 展示和时间轴预测

---

# 6. 预处理：项目真正的“语音识别核心”

这是你答辩最值得展开的地方。

## 6.1 标准预处理流程

推荐统一做：

1. 读取音频  
2. 转单声道  
3. 重采样到统一采样率（16k 或 32k）  
4. 幅度归一化  
5. 切分成 5 秒窗口  
6. 对静音过多窗口进行过滤（可选）  
7. 提取特征

### 推荐采样率
- **16k**：更轻，更适合课程项目
- **32k**：保留更多高频信息，更适合鸟鸣
- 若机器可承受，建议优先 **32k**

---

## 6.2 可选增强项
为了突出“音频识别知识”而不是“纯调参”：

- 去直流偏置
- 预加重（pre-emphasis）
- 噪声门限
- 简单频段滤波
- 能量归一化
- 静音检测

但注意：  
课程项目里不要把预处理做得过于花哨，否则会分散重点。

---

# 7. 特征提取：这是本项目最重要的部分

题目明确要求：

- MFCCs
- pitch
- volume
- timbre
- rate of audio

所以你完全可以围绕这 5 类做主线。

---

## 7.1 MFCC（梅尔频率倒谱系数）

### 作用
MFCC 是语音识别中最经典的特征之一，本质上是对音频频谱包络的压缩表达，能较好反映声音的音色结构。

### 在鸟鸣识别中的意义
- 表征频谱分布形态
- 区分不同物种叫声的谐波结构与共振峰风格
- 对传统机器学习很友好

### 推荐提取方案
- `n_mfcc = 13` 或 `20`
- 提取：
  - MFCC 均值
  - MFCC 标准差
  - Delta
  - Delta-Delta

### 最终特征
如果用 20 维 MFCC：
- MFCC mean: 20
- MFCC std: 20
- delta mean: 20
- delta std: 20
- delta2 mean: 20
- delta2 std: 20

合计 120 维，很实用。

---

## 7.2 Pitch（音高）

### 作用
音高对应主频或基频变化，对区分高频、低频、滑音、鸣唱模式很有帮助。

### 推荐做法
用 `librosa.yin` 或 `librosa.pyin` 提取：

- 平均音高
- 最大音高
- 最小音高
- 音高标准差
- 有声帧比例（voiced ratio）

### 注意
自然声景里的鸟鸣并不像人声那么稳定，所以 pitch 会有噪声。  
因此建议把它作为**辅助特征**，不要单独依赖。

---

## 7.3 Volume（音量）

### 推荐指标
- RMS energy（均方根能量）
- dB 均值
- dB 峰值
- 动态范围

### 用处
- 区分强叫 / 弱叫
- 区分近距离与远距离录音
- 对检测静音窗口很有帮助

---

## 7.4 Timbre（音色）

音色是一个综合概念，建议用频谱统计特征来表示。

### 推荐特征
- Spectral Centroid（频谱质心）
- Spectral Bandwidth（频谱带宽）
- Spectral Contrast（频谱对比度）
- Spectral Rolloff（滚降频率）
- Spectral Flatness（频谱平坦度）
- Zero Crossing Rate（过零率）

### 为什么重要
不同鸟种的鸣声在“尖锐程度、浑浊程度、噪声性、集中频带位置”上常有明显区别，这类谱特征非常适合表达音色差异。

---

## 7.5 Rate of audio（语速/节奏）

鸟鸣里通常不叫“语速”，但你可以合理解释为：

- 单位时间鸣叫事件数
- 起音次数 / onset count
- 鸣唱节奏密度
- 短时能量峰值数量
- 估计 tempo / event rate

### 推荐工程化定义
把“rate of audio”定义为以下指标之一或组合：
- onset count per second
- onset strength mean/std
- peak count per second
- syllable density proxy

这样既满足题目，又比较科学。

---

## 7.6 建议增加的辅助特征
虽然题目没明确要求，但非常建议加：

- Mel-spectrogram stats
- Chroma（可选）
- Harmonic / Percussive ratio（可选）
- 帧级统计量的 mean / std / min / max / median

---

# 8. 传统机器学习方案（课程项目最稳主线）

这是你最应该做扎实的部分。

## 8.1 数据形式

每个 5 秒窗口 → 提取一个固定长度的特征向量

```text
5秒音频片段
→ MFCC / pitch / RMS / 谱特征 / 节奏特征
→ 拼接成 tabular feature vector
→ 输入传统机器学习模型
```

---

## 8.2 推荐模型组合

### 模型 1：KNN
优点：
- 最简单
- 易于理解
- 适合作为基线

缺点：
- 高维特征效果一般
- 大数据下预测慢

### 模型 2：SVM
优点：
- 对中小规模高维特征很强
- 适合做基准模型

缺点：
- 类别多时训练慢
- 多标签时要做 One-vs-Rest

### 模型 3：Random Forest
优点：
- 易解释
- 对非线性关系友好
- 不太敏感于特征尺度

缺点：
- 对超高维连续特征未必最强

### 模型 4：Logistic Regression（One-vs-Rest）
优点：
- 稳定
- 概率输出自然
- 非常适合作为多标签基线

### 模型 5：XGBoost / LightGBM（可选）
优点：
- tabular 特征常常很强
- 训练高效

如果老师只要求 KNN / SVM / RF 这些，那你不加也没问题。

---

## 8.3 多标签怎么做
因为一个窗口可能含多个物种，推荐：

- `OneVsRestClassifier`
- 每个类别一个二分类器
- 输出 Sigmoid / Probability
- 最终得到 `[n_classes]` 概率向量

这和官方 BirdCLEF 的思路是一致的。

---

## 8.4 传统机器学习推荐主方案

### 最推荐的 ML 主线
1. 先提取完整手工特征  
2. 标准化 `StandardScaler`
3. 训练：
   - Logistic Regression (OvR)
   - SVM (OvR)
   - Random Forest
4. 做 5 折交叉验证
5. 比较：
   - Macro ROC-AUC
   - mAP
   - Top-1 accuracy（课程展示可加）
   - 每类 AUC

### 为什么这条线最适合你
- 突出语音特征工程
- 可解释
- 答辩友好
- 实现难度低于重型深度学习
- 和“传统机器学习模型必须包含”完美匹配

---

# 9. 深度学习方案（轻量即可）

## 9.1 不要上来就大模型

课程项目里，你的深度学习模块只需要完成两件事：

1. 证明“深度学习确实能从时频图中学到更强表征”
2. 与传统机器学习形成对比

所以，**一个小而完整的 CNN 就够了**。

---

## 9.2 最推荐的 DL 方案：2D CNN + Log-Mel Spectrogram

### 输入
- 5 秒音频
- 变成 log-Mel spectrogram
- 例如：
  - `n_mels = 128`
  - `hop_length = 512`
  - `n_fft = 1024 or 2048`

### 模型
一个简单 CNN 即可：

```text
Conv2D → BN → ReLU → MaxPool
Conv2D → BN → ReLU → MaxPool
Conv2D → BN → ReLU → GlobalAvgPool
FC → Sigmoid
```

### 优点
- 结构简单
- 容易解释
- 时频图可视化直观
- 很适合课程演示

---

## 9.3 可选增强：CRNN
如果你还想稍微“高级一点”，可以做：

- CNN 提取局部时频特征
- BiLSTM / GRU 建模时间依赖
- 输出多标签概率

但是这只是“加分项”，不是必须项。

---

## 9.4 为什么不推荐 Transformer / Mamba / LLM 作为主线
1. 训练成本大  
2. 调参复杂  
3. 不利于突出你对音频基础的理解  
4. 课程项目时间通常不够  
5. 很容易变成“用了高级名词，但实验不扎实”

### 正确表达方式
你可以在报告里写：
> 本项目将 Transformer、Mamba 等结构作为后续拓展方向进行讨论，但考虑课程项目的可实现性、可解释性与计算成本，本文主要采用轻量 CNN / CRNN 作为深度学习方案。

这就足够了。

---

# 10. 推荐特征集合（可直接实现）

下面给你一套非常适合课程项目的最终特征表。

## 10.1 基础表征
- duration
- sample_rate
- zero_crossing_rate mean/std
- rms mean/std/max
- spectral_centroid mean/std
- spectral_bandwidth mean/std
- spectral_rolloff mean/std
- spectral_flatness mean/std
- spectral_contrast mean/std

## 10.2 MFCC 家族
- mfcc_1~20 mean
- mfcc_1~20 std
- delta_mfcc_1~20 mean
- delta_mfcc_1~20 std
- delta2_mfcc_1~20 mean
- delta2_mfcc_1~20 std

## 10.3 pitch 家族
- f0_mean
- f0_std
- f0_min
- f0_max
- voiced_ratio

## 10.4 节奏/语速代理
- onset_count
- onset_rate
- onset_strength_mean
- onset_strength_std
- peak_count
- peak_rate

### 这样拼起来后
你最终会得到一个：
- 100 ~ 250 维左右的表格特征

这是传统机器学习非常舒服的输入规模。

---

# 11. 特征提取实现建议

## 11.1 推荐库
- `librosa`
- `numpy`
- `scipy`
- `pandas`

## 11.2 推荐做法
对每个 5 秒窗口：

1. 提取帧级特征  
2. 做统计汇总：
   - mean
   - std
   - min
   - max
   - median（可选）
3. 拼成一行特征

这样你就把变长时间序列映射成定长向量了。

---

# 12. 数据增强建议

## 12.1 对传统机器学习
传统 ML 不太依赖增强，但你可以在数据预处理阶段做一些扩充：

- 加少量高斯噪声
- 随机增益
- 轻微 time shift
- 背景噪声混合（可选）

## 12.2 对深度学习
建议做轻量增强：

- time shift
- gain
- Gaussian noise
- SpecAugment（频率遮挡 / 时间遮挡）

### 原则
增强要模拟真实自然环境，但不要做得太夸张，否则会破坏鸟鸣特征。

---

# 13. 标签与建模策略

## 13.1 单标签还是多标签？
**推荐多标签建模**。  
原因：

- 官方任务本身就是多标签概率输出
- 自然声景中多个物种可同时出现
- 逻辑更严谨

## 13.2 如果课程展示想简单一点
可以在 UI 层展示：
- Top-1 类别
- Top-3 类别及概率

这样用户体验更直观。

---

# 14. 交叉验证与数据划分

## 14.1 不建议简单随机切分
BirdCLEF 这类任务往往存在：

- 来源差异
- 环境差异
- 录音设备差异
- 场景差异
- 长尾类别问题

因此建议：

### 推荐优先级
1. **GroupKFold**：按录音源、地点、soundscape id 分组  
2. 如果没有合适分组键，再退而求其次使用：
   - Stratified split（近似）
   - Random split（仅基线）

## 14.2 为什么要分组
如果同一录音环境被同时切到训练集和验证集，很可能造成“看起来准确率很高，但实际泛化一般”的问题。

---

# 15. 评价指标：课程项目该怎么汇报

## 15.1 与官方一致的核心指标
推荐主指标：

- **Macro ROC-AUC**

因为它和 BirdCLEF 官方评测一致。

## 15.2 建议同时补充
为了让报告更完整，你还可以汇报：

- Precision
- Recall
- F1-score
- mAP
- Top-1 accuracy（单标签化展示时）
- Top-3 accuracy（展示友好）
- 每类 AUC

---

## 15.3 最终评估建议
### 传统机器学习
- 5-fold CV 的平均 Macro ROC-AUC
- 标准差
- 各模型对比

### 深度学习
- 验证集 Loss / AUC 曲线
- 最优 epoch 结果
- 与传统 ML 比较

---

# 16. 你最应该做的实验设计

## 16.1 基础对比实验
### 实验 A：只用 MFCC
目的：
- 验证经典语音特征有效性

### 实验 B：MFCC + pitch + volume
目的：
- 验证加入基础声学特征后的提升

### 实验 C：完整特征集
- MFCC + pitch + RMS + 谱特征 + 节奏特征

目的：
- 证明多种语音特征融合更优

---

## 16.2 模型对比实验
- KNN
- SVM
- Random Forest
- Logistic Regression (OvR)
- CNN

目的：
- 对比传统机器学习与深度学习的优缺点

---

## 16.3 消融实验
你至少做 2 组消融：

1. 去掉 pitch 后性能变化  
2. 去掉节奏特征后性能变化  
3. 去掉音色特征后性能变化  

这样报告会更像真正的研究项目。

---

# 17. 错误分析怎么写才像样

错误分析非常重要，建议专门写一节。

## 17.1 分析方向
1. 哪些类别容易混淆  
2. 高频/低频类别谁更好识别  
3. 背景噪声是否导致误判  
4. 多物种重叠是否降低性能  
5. 传统特征在哪些类别上优于 CNN  
6. CNN 在哪些复杂模式上更占优势  

## 17.2 很加分的可视化
- 类别分布柱状图
- 音频时长分布图
- MFCC 热力图
- log-Mel 频谱图
- 训练曲线
- 混淆矩阵（若做单标签化展示）
- 每类 AUC 条形图
- Top-K 预测示例图

---

# 18. UI：怎么做最省事又好看

## 18.1 最推荐：Gradio
因为：
- 开发最快
- 演示友好
- 支持音频输入
- 直接展示 Top-K 概率

### 页面建议
- 上传音频
- 播放音频
- 显示波形图
- 显示 Mel 频谱图
- 显示预测 Top-3 类别
- 显示概率条形图

## 18.2 次推荐：Streamlit
如果你更想做“网页感”，可以用 Streamlit。  
但为了省时间，Gradio 更适合大作业。

---

# 19. 项目报告怎么写

下面是一份非常适合提交的结构。

## 19.1 摘要
- 研究背景
- 方法概述
- 模型概述
- 结果概述
- 结论

## 19.2 引言
- 鸟类声音识别的意义
- 生物多样性监测背景
- 自动化声学识别的价值
- 本项目研究内容与贡献

## 19.3 相关技术基础
建议重点写：
- 音频信号处理基础
- STFT
- Mel 频谱
- MFCC
- Pitch
- 音量与音色特征
- 多标签分类
- 传统机器学习与深度学习对比

## 19.4 数据集与预处理
- BirdCLEF 2026 数据介绍
- 数据清洗
- 采样率统一
- 5 秒窗口切分
- 数据增强策略

## 19.5 特征提取方法
- MFCC
- pitch
- volume
- timbre
- audio rate
- 特征融合方式

## 19.6 模型设计
- 传统机器学习模型
- CNN 模型
- 损失函数
- 训练策略

## 19.7 实验与结果分析
- 实验设置
- 指标
- 模型对比
- 消融实验
- 错误分析

## 19.8 系统实现与界面展示
- 前端框架
- 输入输出流程
- 界面截图

## 19.9 结论与展望
- 项目结论
- 现有不足
- 后续可改进方向

---

# 20. 最值得写进“创新点”的内容

如果你怕项目显得“普通”，创新点可以这样写：

## 20.1 创新点建议
1. **将经典语音识别特征工程迁移到鸟鸣识别任务中**  
2. **构建传统机器学习与轻量深度学习双路线对比框架**  
3. **针对自然声景的多标签短时窗识别方案**  
4. **设计可视化交互界面，实现从音频输入到类别展示的一体化流程**  
5. **从可解释性角度分析不同声学特征对识别性能的影响**

这类创新点非常适合课程项目，不夸张，也不空泛。

---

# 21. 实施优先级：按这个顺序做最稳

## 第一阶段：先跑通数据
- 下载数据
- 读 metadata
- 随机试听
- 画几个波形和谱图

## 第二阶段：先做传统特征
- 实现 MFCC / pitch / RMS / 谱特征 / 节奏特征
- 导出 tabular CSV

## 第三阶段：先做传统模型
- Logistic Regression
- SVM
- RF
- 跑出 baseline

## 第四阶段：做 CNN
- log-Mel
- 小型 CNN
- 跑一个可比较的结果

## 第五阶段：做 UI
- Gradio 页面
- 上传音频
- 显示结果

## 第六阶段：写报告和 PPT
- 图表整理
- 错误案例整理
- 提炼结论

---

# 22. 时间不够时的最小可交付版本

如果时间紧，你至少要保证这些：

## 必做
- BirdCLEF 2026 数据下载与简单 EDA
- 5 秒切分
- MFCC + pitch + RMS + 谱特征
- 传统机器学习至少 3 个模型
- 1 个 CNN
- 1 个可用的 Gradio 界面
- 1 份完整报告

## 可以砍掉
- 复杂 CRNN
- Transformer / Mamba
- 高级增强
- 复杂后处理
- 复杂集成学习

---

# 23. 你可以直接交给 Codex 的实现目标

下面这段可以直接复制给 Codex。

---

## 给 Codex 的项目说明（可直接粘贴）

你现在要实现一个课程大作业项目，名称为“基于声音的鸟类识别系统”。项目数据集使用 BirdCLEF 2026。请不要按 Kaggle 冲榜思路实现，而是按“语音识别技术课程项目”的思路实现，重点突出音频预处理、特征工程、传统机器学习与轻量深度学习对比。

### 总体要求
1. 以 5 秒音频窗口作为基本识别单元。
2. 构建完整流水线：数据读取 → 预处理 → 特征提取 → 传统机器学习 → 深度学习 → 评估 → UI。
3. 传统机器学习部分至少包含：
   - KNN
   - SVM
   - Random Forest
   - Logistic Regression（One-vs-Rest）
4. 深度学习部分至少包含：
   - 基于 log-Mel spectrogram 的 2D CNN 多标签分类模型
5. 特征工程必须包含：
   - MFCC
   - pitch
   - volume（RMS）
   - timbre（频谱质心、带宽、平坦度、对比度、滚降频率等）
   - audio rate（onset rate / peak rate 等）
6. 评估指标以 Macro ROC-AUC 为主，同时补充 F1、Precision、Recall、mAP。
7. 使用 5 折交叉验证；若元数据支持，优先 GroupKFold。
8. 提供 Gradio 界面，支持上传音频并展示 Top-3 预测结果及概率。
9. 输出清晰的项目目录、requirements.txt、训练脚本、推理脚本、UI 脚本、README。
10. 代码风格要求模块化、可读、便于课程演示。

### 推荐技术栈
- Python
- librosa
- numpy
- pandas
- scikit-learn
- matplotlib
- pytorch
- gradio

### 建议目录
- `src/data`: 数据读取与切片
- `src/features`: 特征提取
- `src/models`: ML 与 DL 模型
- `src/training`: 训练逻辑
- `src/evaluation`: 评估与可视化
- `src/ui`: 界面
- `notebooks`: EDA 与实验
- `app.py`: Gradio 入口

### 特征提取细节
对每个 5 秒窗口提取：
- MFCC 20 维及其 delta / delta2
- pitch 统计量
- RMS 统计量
- spectral centroid / bandwidth / contrast / flatness / rolloff
- zero crossing rate
- onset_count / onset_rate / onset_strength

并对帧级特征做 mean/std 聚合，生成定长表格特征。

### 模型细节
#### ML
- 使用 `StandardScaler + OneVsRestClassifier`
- 对比 KNN、SVM、RF、LogisticRegression
- 输出交叉验证结果与每类指标

#### DL
- 对 5 秒音频提取 log-Mel spectrogram
- 构建一个小型 CNN 多标签分类器
- 损失函数使用 `BCEWithLogitsLoss`
- 输出训练曲线、验证 AUC、样例预测结果

### UI
Gradio 页面需要：
- 上传音频
- 播放音频
- 显示波形图
- 显示 Mel 频谱图
- 显示 Top-3 预测类别及概率条形图

### 报告支持
请同时生成：
- 适合课程报告的实验表格
- 消融实验接口
- 错误分析图表
- README 中给出项目说明、运行方式、实验说明

---

# 24. 推荐依赖

```txt
numpy
pandas
scipy
matplotlib
seaborn
librosa
soundfile
scikit-learn
xgboost
torch
torchaudio
gradio
tqdm
joblib
```

如果你想更轻一点，`xgboost` 可以不要。

---

# 25. 你最后应该拿出哪些成果

## 最终提交建议包含
1. **项目报告**
2. **完整源代码**
3. **训练结果图表**
4. **系统演示视频**
5. **Gradio 界面截图**
6. **实验结果对比表**
7. **README**

---

# 26. 最后的路线建议（非常关键）

## 最推荐的最终实现版本
### 版本 A：最稳课程版
- MFCC + pitch + RMS + 谱特征 + 节奏特征
- KNN / SVM / RF / LR
- 小型 CNN
- Gradio

这是最推荐版本。

### 版本 B：稍微更强版
- 版本 A 全部内容
- 再加一个 CRNN
- 再做 1~2 个消融实验

### 不推荐版本
- 把主要精力用在 Transformer / Mamba / LLM 上
- UI 没做完
- 传统机器学习没做扎实
- 特征工程写得很薄弱

因为这样会偏离“语音识别课程项目”的最佳得分点。

---

# 27. 一句话总结

这个项目最优解不是“拼最难模型”，而是：

> **用 BirdCLEF 2026 数据，把“音频预处理 + 语音特征工程 + 传统机器学习 + 轻量 CNN + 可视化界面”完整做出来。**

只要你把这条线做扎实，课程项目会非常完整，答辩也会很好讲。

---

# 28. 调研锁定的关键事实（供你写报告时参考）

以下内容是我根据公开资料整理的、用于锁定项目方向的关键事实：

1. BirdCLEF 2026 基于 Pantanal 湿地录音，任务是从野外声景中识别物种。  
2. 提交形式按 **5 秒窗口**输出每个物种的出现概率。  
3. 官方评测是 **跳过无正样本类别的 Macro ROC-AUC**。  
4. 官方提交环境强调 **CPU-only**，并有 **90 分钟运行限制**。  
5. 数据中除了鸟类，也涉及 amphibians、mammals、reptiles、insects 等声源，因此真实环境噪声与多声源重叠是关键难点。  

---

# 29. 建议你下一步立刻做什么

1. 用 Kaggle CLI 下载 BirdCLEF 2026  
2. 做 EDA 和试听  
3. 先写 `feature_extractor.py`
4. 先把 ML baseline 跑通  
5. 再写 CNN baseline  
6. 最后做 Gradio 与报告

只要顺序别乱，这个项目会做得很稳。
