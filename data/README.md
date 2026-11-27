# 数据目录

原始数据和可重建产物不进入 Git：

```text
data/
├── cMedQA2/            # 原始 compress 文件
├── processed/cMedQA2/  # 清洗、分块、候选标签和 SQLite metadata
├── manifests/          # 可提交的数据来源与处理配置
└── samples/            # 可提交的小型测试样例
```

全量处理命令：

```powershell
$env:PYTHONPATH = "D:\Medical_QA"
D:\Anconda\envs\medical_qa\python.exe .\scripts\prepare_cmedqa.py
```

输出文件可以随时通过脚本重建。cMedQA2 仅允许非商业研究使用，详见
`data/cMedQA2/README.md` 和 `docs/cmedqa2-data-card.md`。

