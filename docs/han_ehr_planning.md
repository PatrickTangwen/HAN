# HAN On EHR Planning

## 1. 数据结构理解

### 原始字段语义

结合 [3_30_note.txt](/Users/tangwenhua/Desktop/HAN/3_30_note.txt) 和 sample CSV，可确定当前 EHR 数据是围绕 `eid` 和 `event_dt` 组织的纵向表：

- `eid`: 病人 ID
- `event_dt`: visit / diagnosis 日期
- `y_label`: 当前 disease 的病人级标签，通常在同一个病人的历史记录上重复
- `record_type`: 当前 sample 中均为 `x_row`，说明这些行是用来构造输入 `X` 的历史记录
- `A010`, `N179`, `I500` 这类列: ICD 指示特征
- `6142.0.0`, `4653.0.0` 这类列: UK Biobank static feature

### sample 数据形态

`dataset_CKD_icd_only_sample.csv`

- 100 行
- 5 个唯一 `eid`
- 1786 个 ICD 列
- 同一个 `eid` 有多行，属于典型 longitudinal 输入

`dataset_CKD_icd_static_sample.csv`

- 100 行
- 5 个唯一 `eid`
- 1786 个 ICD 列
- 204 个 static 列
- static 列在同一个 `eid` 内保持不变

### 对 longitudinal / aggregated 的理解

当前 source data 明确是 longitudinal：

- 同一个病人有多行 visit
- 每行是一段时间上的状态
- static feature 在每个时间点被重复

但模型最终预测目标是病人级单标签分类，因此可以从 longitudinal history 派生出 patient-level aggregated representation：

- 每个病人最终对应 1 个 node
- node feature 来自该病人诊断前历史的聚合
- patient 之间的边来自历史相似度构图

这意味着：

- 数据来源是 longitudinal
- HAN 实际训练输入更适合 patient-level aggregated graph

## 2. 对 GitHub HAN 仓库的理解

### 原仓库原本解决什么任务

当前仓库来自 WWW 2019 的 Heterogeneous Graph Attention Network，原任务是异构图上的节点分类。

### 当前代码结构

- [models/gat.py](/Users/tangwenhua/Desktop/HAN/models/gat.py): `GAT` / `HeteGAT` / `HeteGAT_multi` 模型定义
- [models/base_gattn.py](/Users/tangwenhua/Desktop/HAN/models/base_gattn.py): loss / optimizer / masked metrics
- [utils/layers.py](/Users/tangwenhua/Desktop/HAN/utils/layers.py): attention head 与 meta-path attention
- [utils/process.py](/Users/tangwenhua/Desktop/HAN/utils/process.py): adjacency 到 bias 的转换
- [ex_acm3025.py](/Users/tangwenhua/Desktop/HAN/ex_acm3025.py): 原始训练入口

### 原始输入格式

`ex_acm3025.py` 的训练逻辑说明当前 HAN 期望的是：

- 固定节点集合 `nb_nodes`
- 多个 graph view / meta-path adjacency
- 每个 view 对应一个 feature matrix
- 节点级 one-hot label
- train / val / test mask

即原仓库天然是“整图节点分类”范式，而不是 visit-level sequence model。

### 训练入口在哪里

主要训练入口是 [ex_acm3025.py](/Users/tangwenhua/Desktop/HAN/ex_acm3025.py)：

- 先读取预处理好的图数据
- 构造 `ftr_in_list` / `bias_in_list`
- 调用 `HeteGAT_multi.inference`
- 基于 mask 做训练和评估

### 模型输入张量/图结构理解

对 `HeteGAT_multi` 来说，核心输入是：

- `inputs_list`: 多个 view 的节点特征矩阵
- `bias_mat_list`: 多个 view 的 adjacency bias
- 输出先做 view 内 attention，再做 view 间 attention

因此，这个仓库最适合的适配方式不是“把每条 visit 当成一个时间步喂给序列模型”，而是：

- 保留 patient-level node classification 范式
- 把 longitudinal history 先转换成 patient node features 和多视图 patient graph

## 3. 当前 HAN 更适合 longitudinal 还是 aggregated

结论：**更适合 aggregated**。

原因：

1. 原始 HAN 代码假设固定节点集合与图结构，不是序列模型。
2. 预测目标是病人级单标签，天然更接近 patient node classification。
3. 如果直接把每个 visit 当 node，会把标签定义、样本切分和 patient leakage 风险都显著复杂化，且偏离原 repo 的范式。
4. longitudinal 信息并不会丢失，可以先聚合为多个 patient-level views，再交给 HAN 做多视图融合。

因此本次改写策略是：

- 保留 longitudinal source data
- 通过聚合和多视图构图生成 aggregated patient graph
- 复用原 HAN 编码器做 patient node classification

## 4. `icd only` 与 `icd + static` 的组织方式

### `icd only`

仅使用 ICD 列构建 patient feature views：

- `ever`: 每个 ICD 是否曾经出现过
- `count`: 每个 ICD 在历史中出现次数
- `recent`: 最近若干次 visit 的 ICD 均值/最近性摘要

这三个 view 都来自 longitudinal history，但最终映射到 patient-level feature matrix。

### `icd + static`

在 `icd only` 基础上再加入 static features。

static feature 不参与标签生成，只作为辅助特征。

## 5. Early Fusion / Late Fusion 分析

### Early Fusion

做法：

- 在输入阶段把 static feature 拼到每个 graph view 的 node feature 上

优点：

- 代码最简单
- 不需要改 HAN classifier head

问题：

- static feature 对每个病人是恒定的，但会被复制到每个 view 中
- 对 HAN 来说，这些 static 信息不会帮助定义 patient-patient relation，却会重复出现在每个 view
- 在多视图 attention 前就注入 static，容易让静态信息过早主导表征

### Late Fusion

做法：

- HAN 主体先只编码 ICD-derived graph views
- 在 final embedding / prediction head 前再拼接 patient-level static feature

优点：

- 更符合 static feature 的语义，它是 patient-level summary，不是关系型结构本身
- 避免 static 被重复复制到每个 view
- 对原 HAN 编码器侵入较小，只需要在分类头前加一个可选拼接

问题：

- 需要对 `HeteGAT_multi` 做一处小扩展

### 本次决策

默认方案：**late fusion**

原因：

1. 当前 HAN 主体本质上在建模多视图 patient graph，static feature 不属于 graph relation 的核心来源。
2. static 在 longitudinal 中本来就重复，late fusion 更自然地把它当作 patient-level side information。
3. 对原 repo 的改动很小，只需扩展分类头输入。

同时，为了满足实验比较需要，代码会保留 **early fusion** 开关，便于后续做对照实验。

## 6. 对 GitHub 仓库的最小改动计划

### 必要改动

1. TensorFlow 2.x 兼容
   - 原仓库是 TensorFlow 1.x 写法
   - 当前环境是 TensorFlow 2.x
   - 需要使用 `tf.compat.v1` 保持原实现可运行

2. 扩展 `HeteGAT_multi`
   - 保留原始多视图 HAN 编码逻辑
   - 新增可选 `late fusion` 支持

3. 新增 EHR 数据适配层
   - 自动识别 meta / ICD / static 列
   - 将 longitudinal rows 聚合成 patient-level views
   - 基于 patient similarity 构建多个 adjacency
   - 生成 train / val / test mask

4. 新增实验入口
   - 支持 `icd only`
   - 支持 `icd + static`
   - 支持 `early` / `late`
   - 支持单 disease 或目录下多 disease 运行
   - 输出统一结果表

### 明确不做的事

- 不重写一个新的“简化版 HAN”
- 不把仓库整体推翻为别的框架
- 不把 visit sequence 强行改造成 RNN/Transformer 任务

## 7. 预期输出

实验结果表按 `(model, input, disease)` 组织，至少包含：

- `model`
- `Input`
- `disease`
- `f1`
- `auc`
- `acc`
- `precision`

并输出为 CSV，供后续与 GraphSAGE / 其他模型统一比较。
