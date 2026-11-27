# cMedQA2 数据卡

## 来源与许可

- 数据集：cMedQA2
- 来源：https://github.com/zhangsheng93/cMedQA2
- 版本：2.0
- 使用范围：非商业研究
- 数据状态：公开数据，原始说明称已匿名化处理
- 论文：Zhang et al., *Multi-Scale Attentive Interaction Networks for Chinese Medical Question Answer Selection*, IEEE Access, 2018
- DOI：10.1109/ACCESS.2018.2883637

原始数据只保存在本机 `data/cMedQA2/`，不进入 Git。

## 实际文件统计

| 文件 | 行数 |
|---|---:|
| question.csv | 120,000 |
| answer.csv | 226,266 |
| train_candidates.txt | 5,000,000 |
| dev_candidates.txt | 400,000 |
| test_candidates.txt | 400,000 |

训练候选文件中包含：

- 100,000 个唯一问题
- 188,490 个唯一“问题-正回答”对

## 数据处理

- 移除 HTML 标签、控制字符并统一 Unicode。
- 删除空问题、空回答和问题回答完全相同的记录。
- 基于规范化问题与回答去除完全重复 QA。
- 索引来源只使用训练集正样本。
- dev/test 候选标签单独导出，不混入生产索引。
- 生产索引包含全部有效训练 QA。
- 使用 cMedQA2 官方 dev/test 候选标签进行评估。
- 全回答评测索引包含全部 226,266 条回答，不截断候选语料。
- 中文分块参数为 500 字符、80 字符 overlap。

## 不提交内容

以下内容不进入 Git：

```text
data/cMedQA2/
data/processed/
artifacts/
```

仅提交数据卡、处理脚本、索引配置和小型统计结果。

