# LLM 回答偏好预测项目 Technical Report

## 1. 比赛说明

本项目基于 Kaggle 比赛 **LLM Classification Finetuning**。比赛任务是判断在同一个用户问题下，两个大语言模型生成的回答中，哪一个更符合人类偏好，或者两者是否打平。

每条样本包含一个用户输入 `prompt`，以及两个候选回答 `response_a` 和 `response_b`。模型需要输出三个类别的概率：

```text
winner_model_a
winner_model_b
winner_tie
```

分别表示人类更偏好回答 A、更偏好回答 B，或认为两者打平。该任务本质上是一个三分类文本分类任务，也可以理解为 LLM response ranking 或 preference modeling 的基础形式。它与 LLM 评估、Reward Model、RLHF 和回答重排序等方向有直接关系。

比赛评价指标为 **Multiclass Log Loss**。因此，模型不仅需要判断哪个类别最可能正确，还需要输出较合理的概率分布。如果模型对错误类别过度自信，Log Loss 会明显变差。

---

## 2. 数据说明

数据主要由以下字段组成：

| 字段             | 含义                 |
| ---------------- | -------------------- |
| `prompt`         | 用户输入的问题或指令 |
| `response_a`     | 模型 A 生成的回答    |
| `response_b`     | 模型 B 生成的回答    |
| `winner_model_a` | 回答 A 被人类选择    |
| `winner_model_b` | 回答 B 被人类选择    |
| `winner_tie`     | 两个回答被认为打平   |

训练集中包含真实标签，测试集中只包含 `prompt`、`response_a` 和 `response_b`。最终提交文件需要包含每条测试样本对应的三个预测概率。

在预处理阶段，我将 `prompt`、`response_a` 和 `response_b` 拼接成统一输入格式：

```text
Prompt:
{prompt}

Response A:
{response_a}

Response B:
{response_b}

Task:
Predict which response is preferred by human annotators.
```

同时，针对数据中可能出现的列表形式文本、缺失值、异常 Unicode 字符和多余空格，进行了文本清洗和格式统一，保证后续模型能够稳定读取和训练。

---

## 3. 实验过程

本项目包含两个主要实验：一个传统机器学习 baseline 和一个基于 Transformer 的深度学习模型。

### 3.1 TF-IDF + Logistic Regression Baseline

首先，我实现了一个传统机器学习 baseline。该方法将 `prompt + response_a + response_b` 拼接成一个文本序列，然后使用 TF-IDF 提取 unigram 和 bigram 特征，最后使用 Logistic Regression 进行三分类预测。

该实验的作用是建立一个简单可复现的基准结果，用于和后续 DeBERTa 深度学习模型进行对比。它不需要 GPU，在本地 CPU 上即可完成。

### 3.2 DeBERTa-v3-base Cross-Encoder

主要模型采用 **DeBERTa-v3-base cross-encoder**。Cross-encoder 的特点是将 prompt、回答 A 和回答 B 一起输入模型，让模型在同一个上下文中比较两个回答的质量。

训练过程中使用了以下策略：

| 技术                       | 作用                                                 |
| -------------------------- | ---------------------------------------------------- |
| A/B swap augmentation      | 交换回答 A 和 B，减少位置偏置                        |
| handcrafted feature fusion | 融合长度、代码块、Markdown、拒答、overlap 等手工特征 |
| mixed precision training   | 降低显存占用，提高训练效率                           |
| gradient accumulation      | 在小 batch size 下模拟更大的有效 batch               |
| gradient checkpointing     | 减少 DeBERTa 训练时的显存占用                        |
| temperature scaling        | 对输出概率进行校准，优化 Log Loss                    |

正式训练在远程 GPU 服务器上完成，环境如下：

| 项目              | 配置                      |
| ----------------- | ------------------------- |
| GPU               | NVIDIA GeForce RTX 3090   |
| 平台              | GPUSShare 远程 GPU 服务器 |
| 远程连接          | MobaXterm SSH             |
| 框架              | PyTorch                   |
| 模型库            | Hugging Face Transformers |
| PyTorch 版本      | 2.3.1+cu121               |
| Transformers 版本 | 4.44.2                    |
| 模型              | microsoft/deberta-v3-base |

主要训练参数如下：

| 参数             | 设置 |
| ---------------- | ---- |
| max_length       | 512  |
| epochs           | 2    |
| batch_size       | 1    |
| valid_batch_size | 2    |
| grad_accum_steps | 16   |
| learning rate    | 2e-5 |

训练完成后，使用保存的模型 checkpoint 对测试集进行推理，并生成 `submission.csv`。

---

## 4. 实验结果

实验结果如下：

| 模型                         | Validation Log Loss | Calibrated Log Loss | Best Calibrated Log Loss | Accuracy |
| ---------------------------- | ------------------: | ------------------: | -----------------------: | -------: |
| TF-IDF + Logistic Regression |              1.1502 |                 N/A |                      N/A |   0.3790 |
| DeBERTa-v3-base              |              1.0858 |              1.0531 |                   1.0378 |      N/A |

从结果可以看出，DeBERTa-v3-base 的验证集 Log Loss 明显低于 TF-IDF baseline。经过 temperature scaling 概率校准后，DeBERTa 的 Log Loss 从 1.0858 进一步降低到 1.0531，最佳校准结果达到 1.0378。

这说明 Transformer 模型能够比传统词频特征方法更好地建模 prompt 与两个回答之间的语义关系，也说明概率校准对该比赛的 Log Loss 指标有实际帮助。

---

## 5. 按比赛要求进行评测

比赛要求提交文件包含以下列：

```text
id,winner_model_a,winner_model_b,winner_tie
```

其中，后三列分别是三个类别的预测概率。我的模型最终生成了符合格式要求的 `submission.csv`。对生成文件进行检查后，每一行的三个概率之和均为 1，说明提交格式正确。

比赛采用 Multiclass Log Loss 作为评价指标，因此本项目主要关注验证集上的 Log Loss，而不是只看 Accuracy。TF-IDF baseline 的 Validation Log Loss 为 1.1502，DeBERTa-v3-base 经过校准后的 Best Calibrated Validation Log Loss 为 1.0378。按照比赛指标，DeBERTa 结果优于 baseline。

---

## 6. 分析

### 6.1 DeBERTa 优于 TF-IDF 的原因

TF-IDF 方法主要依赖词频和 n-gram 特征，只能捕捉表层词汇信息。它能够判断某些关键词或短语是否出现，但难以理解回答是否真正回应了 prompt，也难以比较两个回答在语义完整性、逻辑性和有用性上的差异。

DeBERTa 作为 Transformer 模型，可以联合编码 prompt、回答 A 和回答 B，因此能够学习更复杂的语义关系。例如，模型可以更好地判断回答是否贴合用户问题、两个回答是否语义接近、某个回答是否更完整，以及是否存在明显拒答或格式优势。因此，DeBERTa 在验证集 Log Loss 上优于传统 baseline。

### 6.2 概率校准的重要性

本比赛使用 Log Loss 作为评价指标。Log Loss 不只关心模型最终选了哪个类别，还关心模型给每个类别分配的概率是否合理。如果模型对错误类别给出过高置信度，得分会受到较大惩罚。

本项目中，DeBERTa 原始验证集 Log Loss 为 1.0858，经过 temperature scaling 后下降到 1.0531，最佳校准结果为 1.0378。这说明概率校准能够有效改善输出概率质量。

### 6.3 项目的局限性

本项目仍有一些不足。第一，目前只训练了一个 DeBERTa-v3-base 模型。第二，输入长度设置为 512，部分长回答可能被截断，导致模型无法看到完整上下文。最后，tie 类别本身较难判断，因为两个回答在语义上可能非常接近，人类偏好也可能存在主观性。

后续可以尝试更长的输入长度、更大的 DeBERTa 模型、多模型集成，以及针对 tie 样本的错误分析。

---

## 7. 总结

本项目完成了一个完整的 LLM 回答偏好预测流程。首先使用 TF-IDF + Logistic Regression 构建传统机器学习 baseline，然后使用 PyTorch 和 Hugging Face Transformers 在远程 RTX 3090 GPU 上微调 DeBERTa-v3-base cross-encoder。实验中加入了 A/B 交换增强、手工特征融合、混合精度训练、梯度累积、梯度检查点和 temperature scaling 概率校准。

最终，DeBERTa 模型取得了 1.0378 的最佳校准验证集 Log Loss，优于 TF-IDF baseline 的 1.1502。项目同时生成了符合比赛格式要求的 `submission.csv`，并保留了训练日志、实验结果表、截图、README 和 technical report，形成了一个完整、可复现、可验证的深度学习项目。
