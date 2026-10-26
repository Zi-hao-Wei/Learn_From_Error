Learning from Error Cascades - 匿名化完整研究项目

入口：双击 index.html。最新结果在 outputs/error-cascade-pilot24/report.html。

内容
  work/pdf/                 匿名化 proposal PDF、提取文本及四页预览图
  work/smoke/               实验、选题、分析、报告与复现代码
  work/smoke/dev.parquet    原始公开 2WikiMultihopQA dev 数据
  work/smoke/camel_run/     初始两题实验的模型调用、消息与结果
  work/smoke/pilot24/       24 题实验的冻结数据、搜索记录、调用与结果
  outputs/                 两轮报告、图表、统计与匿名化复现 ZIP
  privacy-audit.json        匿名化扫描及完整性检查
  MANIFEST.sha256           所有交付文件的 SHA-256 校验值

实验摘要
  CAMEL 0.2.90；GPT-6-luna；low reasoning effort。
  24 题：8 开发、4 验证、12 留出测试；581 次真实模型调用。
  留出集注入错误条件：Base 4/12，Score-only 4/12，Score+Trace 11/12，Manual 11/12。
  共同的 Reader 失败计入分母。只有一次搜索、一个窄任务子集，结论是探索性信号。

复现（建议 Python 3.12）
  cd work/smoke
  python setup_camel.py
  python run_pilot24.py
  已有缓存完整时，重放保存结果，不产生独立的新模型样本。
  全新推理需已认证 Codex CLI；用 CODEX_EXECUTABLE 指定可执行文件或把 codex 加入 PATH。
  报告重建：python -m pip install -r requirements-plot.txt
             python report_pilot24.py
  重选数据另需：python -m pip install -r requirements-data.txt
  不要覆盖冻结数据来声称新的独立实验；新实验应使用新的运行目录。

隐私与整理范围
  proposal 的三位成员姓名、邮箱和课程标识已删除，PDF 元数据已清除。
  代码和日志中的个人路径、原始会话 ID 已匿名化；压缩包由匿名化文件重新构建。
  保留所有独立的研究内容及必要数据。未复制可重新安装的依赖库、字节码、临时目录、
  重复解压验证副本、Git 历史或内部服务指令模板。模型目录仅保留研究所需元数据。
  模型凭据不在本项目中。原始下载文件和原工作区没有被删除。
