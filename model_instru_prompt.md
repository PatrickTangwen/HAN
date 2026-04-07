你现在需要基于我提供的sample数据，说明和一个开源模型的 GitHub 仓库，完成一个**实验复现与适配任务**。
你的目标不是从零实现一个新模型，而是：

* **先做 planning**
* 再基于我给你的 **GitHub 开源代码** 做必要的数据适配、训练与评估
* 最终输出规范化的实验结果表

请注意：**你必须优先复用 GitHub 仓库中的现有实现**，而不是自己重新手写一个 GraphSAGE / GTN / HAN / 其他模型的简化版本，除非仓库本身确实缺少关键部分，且你需要明确说明为什么必须补写。

---

# 一、任务目标

你需要使用给定模型（我会提供对应 GitHub 仓库，例如 GraphSAGE、GTN、HAN 等）在我的医疗数据上进行实验，并比较不同输入配置下的效果。

核心比较目标：

1. 比较 **`icd only`** vs **`icd + static`**
2. 根据模型的输入特性，决定使用 **`longitudinal`** 还是 **`aggregated`**
3. 对于 `icd + static`，你需要在 **planning 阶段** 分析：

   * 应该采用 **early fusion**
   * 还是 **late fusion**
   * 或者两者都值得实验

但这个判断必须先在 planning 中说清楚，**不是一上来直接写代码**。

---

# 二、你必须遵守的总体工作流程

你必须按以下顺序工作：

## Step 1：先做 planning，再写代码

在开始改代码之前，你必须先输出一个清晰的 **planning**，至少包括以下内容：

### 1. 你对数据的理解

说明：

* `eid` 是病人 ID
* `event_dt` 是事件/诊断日期
* `A010`, `A045`, `A047` 这类列是 ICD code 指示变量（0/1）
* `f.xxx` 是 UK Biobank static feature
* `f.xxx` 对同一个 `eid` 基本不随时间变化

### 2. 你对两种数据形式的理解

你要明确区分：

#### `longitudinal`

* 同一个病人可以有多行
* 表示多个时间点或多个时间段
* 适合能够处理时间变化、多时点输入、序列信息的模型

#### `aggregated`

* 同一个病人只有一行
* 更适合单表输入、普通 tabular 模型、或者不适合直接处理完整时间轨迹的模型

### 3. 你对当前 GitHub 模型代码的理解

你必须先阅读我提供的 GitHub 仓库，并在 planning 中说明：

* 这个仓库原本解决什么任务
* 它当前的数据输入格式是什么
* 它的训练入口在哪里
* 它的模型输入张量/图结构/特征格式是什么
* 它是否天然适合 `longitudinal`
* 或者更适合 `aggregated`
* 需要做哪些最小改动才能适配我的数据

### 4. 你对实验输入配置的规划

必须至少包含两种输入：

* `icd only`
* `icd + static`

含义：

#### `icd only`

只使用 ICD code 特征，例如：

* `A010`
* `A045`
* `A047`

#### `icd + static`

同时使用：

* ICD code 特征
* UKB static feature，例如 `f.4653.0.0`, `f.4642.0.0`, `f.1379.0.0`

### 5. 你必须在 planning 阶段讨论 UKB static feature 的融合方式

这一部分**不要直接跳进代码实现**，而是先分析。

你必须明确讨论：

#### Early Fusion

在输入阶段就把 static feature 加入模型输入

#### Late Fusion

先只建模 ICD / longitudinal 主体信息，在最后一层或预测头前再拼接 static feature

你必须结合以下事实来分析：

* UKB static feature 对同一个病人在 longitudinal 中通常重复
* 如果在每个时间步都重复输入 static feature，可能只是重复信息
* 不同模型对 static feature 的兼容方式不同
* 图模型 / 序列模型 / 表格模型，对 fusion 的适配方式可能不同

你在 planning 中必须明确给出：

* 你认为当前这个 GitHub 模型更适合：

  * early fusion
  * late fusion
  * 两者都跑
* 原因是什么
* 代码层面准备怎么改
* 哪些改动是最小侵入式的

**这部分要求你先分析再决定，不允许跳过分析直接写死实现。**

---

## Step 2：再基于 GitHub 仓库写适配代码

在完成 planning 之后，再进行 coding。
coding 时必须遵循以下原则：

### 1. 优先复用 GitHub 仓库原有代码

你应尽量复用：

* 原始模型定义
* 原始训练流程
* 原始评估流程
* 原始数据读取接口（如可复用）

你只能做必要的改动，例如：

* 替换数据加载器
* 增加对我数据格式的适配
* 增加 `icd only` / `icd + static` 开关
* 增加 early fusion / late fusion 的实现
* 增加结果汇总逻辑

### 2. 不要擅自重写一个“看起来像”的模型

例如：

* 我给你 GraphSAGE 的 GitHub，不代表你可以自己写一个简化版 GraphSAGE 然后说“跑了 GraphSAGE”
* 我给你 HAN / GTN 的 GitHub，也不代表你可以完全脱离原 repo 自己重新实现

只有在原 repo 缺少必要功能、或者无法直接适配时，你才能补写模块。
但你必须明确说明：

* 原 repo 哪部分不能直接用
* 你为什么要补写
* 补写内容与原 repo 的关系

---

# 三、数据定义

## 1. 列说明

数据中主要包含以下字段：

* `eid`：病人 ID
* `event_dt`：事件/诊断日期
* `A010`, `A045`, `A047`：ICD code 指示变量（0/1）
* `f.xxx`：UK Biobank static feature

其中：

* `A010`, `A045`, `A047` 代表诊断信息
* `f.xxx` 是静态特征，对同一个病人通常不随时间变化

---

## 2. 数据组织形式

### longitudinal

同一个病人可能有多行，保留多个时间点/时间段的信息。

特点：

* 同一个 `eid` 可重复出现
* `event_dt` 可相同，也可不同
* 同一个病人的 `f.xxx` 通常重复

### aggregated

同一个病人只有一行，对应一个固定日期。

特点：

* 每个 `eid` 只出现一次
* 更适合普通单表输入模型

---

# 四、实验要求

## 1. 必跑的输入配置

至少要跑两种输入：

### （1）`icd only`

仅使用 ICD code 特征

### （2）`icd + static`

使用 ICD code + UKB static feature

实验目的：
比较“只用诊断信息”和“诊断信息 + 静态特征”的性能差异。

---

## 2. 模型与数据形式匹配原则

你需要根据 GitHub 仓库中模型的特点，判断更适合使用：

* `longitudinal`
* 还是 `aggregated`

原则：

* 能处理时间序列 / 多时间点输入 / 图时序结构的模型，优先考虑 `longitudinal`
* 更适合固定长度单样本输入的模型，使用 `aggregated`

你必须在 planning 里先解释这个选择，再在代码中实现。

---

## 3. 多 disease 任务

你的代码需要支持对多个 disease 分别评估。
每个 disease 都要单独输出指标结果。

每一行结果对应一个：

`(model, input, disease)`

组合。

---

# 五、结果输出要求

## 1. 结果表字段

最终结果表必须包含以下列：

* `model`
* `Input`
* `disease`
* `f1`
* `auc`
* `acc`
* `precision`

说明：

* `model`：当前使用的模型名称
* `Input`：`icd only` 或 `icd + static`
* `disease`：疾病名称或目标标签名称
* `f1` / `auc` / `acc` / `precision`：评估指标

---

## 2. 结果表组织方式

最终结果按 **model 分块展示**。

每个 model 下面至少分两组：

* `icd only`
* `icd + static`

每组下面列出所有 disease 的结果。

例如：

* GraphSAGE + icd only + CKD
* GraphSAGE + icd + static + CKD
* HAN + icd only + CKD
* HAN + icd + static + CKD

也就是说：
对每个 model，都要分别报告：

* `icd only` 下各 disease 结果
* `icd + static` 下各 disease 结果

---

# 六、代码实现要求

## 1. 代码至少应包含这些部分

* 数据读取

* 字段识别
  自动区分：

  * `eid`
  * `event_dt`
  * ICD 列
  * `f.xxx` static feature 列

* 数据预处理

  * `longitudinal` 处理逻辑
  * `aggregated` 处理逻辑

* 输入构造

  * `icd only`
  * `icd + static`

* 融合策略实现

  * 根据 planning 中的决定，实现 early fusion / late fusion / 或两者

* 基于 GitHub 仓库的训练与推理

* 多 disease 评估

* 结果汇总为统一表格

* 结果保存为 CSV 或 DataFrame

---

## 2. 代码风格要求

* 尽量少改原 repo，不要把原工程结构完全推翻
* 关键改动处加中文注释
* 用清晰函数封装适配逻辑
* 能通过参数控制实验配置，例如：

  * 数据路径
  * disease
  * 使用 `longitudinal` 还是 `aggregated`
  * 使用 `icd only` 还是 `icd + static`
  * 使用 early fusion 还是 late fusion
  * 输出结果路径

---

# 七、你最终必须输出的内容

你的最终回复必须包括两部分：

## 第一部分：Planning

先给出清晰的实验规划，至少包括：

1. 对数据结构的理解
2. 对 GitHub 仓库代码结构的理解
3. 当前模型更适合 `longitudinal` 还是 `aggregated`
4. 为什么
5. `icd only` 和 `icd + static` 怎么组织
6. early fusion / late fusion 应该怎么选
7. 为什么
8. 你准备对 GitHub 仓库做哪些最小改动

## 第二部分：Coding

在 planning 之后，再给出代码。

代码必须：

* 基于 GitHub 原始实现做适配
* 能运行实验
* 能输出规范结果表

---

# 八、重要约束

1. **先 planning，后 coding**
2. **必须优先使用我提供的 GitHub 仓库代码, 假设你在云端有一切安装的enviornment, 不要担心package/network**
3. **不要擅自重写一个简化版同名模型替代原 repo**
4. **UKB static feature 的融合方式，必须先在 planning 中分析，再决定实现**
5. **必须至少支持 `icd only` 与 `icd + static` 两种输入**
6. **最终结果必须统一整理为规范表格**
7. **每个结果都要能对应到 `(model, input, disease)`**