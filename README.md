# AI 学术写作助手（`aipolish`）

一个本地运行的中英文学术文本 **「AIGC 风险检测 + 深度降 AI 改写 + 论文润色 + Word 排版保真导出」** 工具。支持多格式文档导入、对标主流学术检测平台的三路融合预检、两步「语义脱壳冷启动」降 AI 重构，以及对照/纯净双版式 `.docx` 导出。

配置 OpenAI 兼容协议的大模型 API Key 后即可启用高质量 LLM 重构；未配置 Key 或网络异常时，自动降级为离线本地规则引擎兜底。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)

---

## 界面预览


主界面（上传 / 粘贴 / 预检） 
![主界面](docs/screenshot-main.png) 
预检结果（疑似 AI 率染色）
![检测结果](docs/screenshot-result.png) 
优化结果
![优化结果](docs/screenshot-optimization-results.png)


---

## 核心特性

### 1.  三路融合 AIGC 检测引擎
- **第一路：重构统计模型 + 防同源偏见 LLM 复核**
  - 采用 **Noisy-OR 主导特征竞争机制** 替代线性平均稀释，精准捕获 AI 提纲分点定义体、顺序步骤串联、长定语低困惑度词链及 `A、B 与 C` 顿号三连并列；
  - 对常规数字、年份与引用实施**突发度门控抵扣**，防止 AI 编造数据或假引用“洗白”；
  - 篇章级引入**全篇低方差一致性上浮**，识别无显性套话但整篇风格高度均质的现代大模型直出稿（DeepSeek / Qwen / Kimi / GLM / GPT-4o）。
- **第二路：语义分类路（可选即插即用，`chinese-roberta-wwm-ext`）**
  - 支持加载基于 `chinese-roberta-wwm-ext` 的中文 AIGC 二分类检测头（约 400MB），内置 512-token 重叠滑窗与自动 `id2label` 解析；未部署权重时零报错优雅降级。
- **第三路：六维可解释诊断路**
  - 从句长突发度、困惑度代理、话语衔接词、论证模板、提纲结构、高频词特征 6 个维度输出人类可读的段落病因；
  - 支持 **综合 / 知网 / 维普 / 万方** 四视角实时切换，并将诊断病因前馈注入改写管线。（仅通过参考了知网、维普、万方的公开检测维度来进行对比，与实际检测结果可能产生出入）
- **非正文自动隔离**：自动跳过主标题、破折号副标题、中文二级标题 `（一）（二）`、封面院系学号元数据、目录行、图表题注、独立公式、数据表格及文末参考文献条目（`参考文献` / `参考资料` / `References`）。

### 2. 深度降 AI 改写与三轮闭环攻坚管线
- **两步「语义脱壳冷启动」重构**（中高风险段 `≥ 18%` 自动触发）：
  - **阶段 1（脱壳）**：低温提取纯客观事实原子清单，彻底剥离 `第一/其一/方向一/三条底线/全方位` 等结构编号与 AI 套话外壳，同时 100% 锁定年份、数值与 `[n]` 引用角标；
  - **阶段 2（冷启动）**：隔离原句、仅依据事实清单与高熵采样（`temperature` + `frequency_penalty` / `presence_penalty`）以非对称叙事与偏态长短句重新成段，从根源打破 Transformer 注意力拷贝。
- **上下文只读衔接 + 异构角色轮换**：保持严格的单段对齐排版，同时为模型注入前后段只读语境摘要，并为连续平行段落轮换分配「演绎转归纳 / 偏态长短句 / 去提纲非对称叙事」策略。
- **防幻觉熔断与三轮闭环门控**：
  - 强制校验改写字数区间（长段 `[65%, 136%]`，短段上限 `+28` 字）与 `[n]` 角标 / 关键数值完整性，严禁口语俚语漂移；
  - 高危段（`≥ 42%`）支持自适应 **Best-of-2** 双策略择优；
  - 整篇批量复检后，对反向劣化段与顽固残留段（原段 `≥ 20%` 且首轮仍 `≥ 18%`）自动触发**二轮高熵靶向精修**，二轮后仍 `≥ 22%` 的顽固段自动进入**三轮跨语言结构中转（中→英→中回译破壳）**。

### 3. 多格式输入与双版式 Word 导出
- **输入格式**：`.txt`、`.md` / `.markdown`、`.docx`、`.pdf` 及网页文本直接粘贴（单文件上限 20 MB），自动保留 `.docx` 原生表格不送入改写。
- **导出模式**：
  - `compare`（对照版）：原文（灰字）+ 改写（黑字，`difflib` 逐字差异红字加粗）+ 保留原因标注；
  - `clean`（纯净版）：源文档为 `.docx` 时采用安全原地写回，保留原文档字体样式、标题层级、表格、图片、公式及文献引用域代码。

---

## 目录结构

```text
aipolish/
├── app.py                        # FastAPI 服务入口与路由定义
├── config.py                     # .env 加载、LLM/RoBERTa/处理参数配置
├── 启动.bat                      # Windows 一键启动脚本（自动加载 .deps 离线依赖）
├── requirements.txt              # Python 依赖清单
├── .env.example                  # 环境变量配置模板
├── prompts/                      # LLM 系统提示词（润色 / 降AI / 学术优化 / 24项自查清单）
│   ├── academic.txt
│   ├── de_ai_modes.txt
│   ├── enhance.txt
│   └── polish.txt
├── services/                     # 核心业务模块
│   ├── ai_metrics.py             # 方案一统计模型、三路融合、三平台口径映射与非正文过滤
│   ├── document_io.py            # 多格式文档解析与 .docx 原地保真写回/对照导出
│   ├── llm.py                    # OpenAI 兼容接口封装、两步语义脱壳、SQLite 检测缓存
│   ├── local_rules.py            # 离线本地降重/降AI规则引擎与 5 候选择优
│   ├── pipeline.py               # 文档级并发调度、熔断校验与三轮闭环门控
│   ├── roberta_detector.py       # 第二路 chinese-roberta-wwm-ext 滑窗推理封装
│   ├── synonym_dict.py           # 学术同义词替换词典
│   └── vocabulary_blacklist.py   # AI 高频黑名单、隐蔽套路正则与保护术语表
├── scripts/                      # 第二路 RoBERTa 权重准备与微调脚本
│   ├── setup_roberta.py          # 一键拉取开源中文 AIGC 二分类权重
│   └── finetune_roberta_aigc.py  # 基于自建语料微调专属检测头
├── static/
│   └── index.html                # 单页 Web 控制台
└── tests/
    └── test_aipolish.py          # 单元测试与回归基准套件
```

---

## 快速开始

### 环境要求

- **Python 3.10+**（本项目 `.deps/` 预装环境为 Python 3.12，Windows 一键启动直接使用它即可）
- 可选：启用第二路 RoBERTa 语义检测需额外安装 `torch` / `transformers` / `safetensors`（见下方配置说明）

> 🔒 **数据隐私**：文档在本地解析处理，除你自行配置的第三方 LLM API 外，内容不离开本机。

### 方式一：Windows 一键启动（推荐，离线可用）

> 项目根目录 `.deps/` 已预装对应 Python 3.12 的运行依赖，**无需再执行 `pip install`**。

1. 复制 `.env.example` 为 `.env`，填入你的大模型 API Key（详见下方配置说明）。
2. 双击根目录下的 `启动.bat`。
3. 浏览器打开 `http://127.0.0.1:8000`。
4. 上传文档或粘贴文本 → 点击 **「先测 AI 风险」**（建议勾选「AI 语义深度复核」）→ 选择处理模式 → 点击 **「开始优化处理」** → 下载 `.docx` 结果。

### 方式二：命令行手动启动

```powershell
cd A:\aipolish
$env:PYTHONPATH = ".;.deps"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

若使用系统全局环境而非 `.deps/`，可先安装依赖：`pip install -r requirements.txt`。

---

## 配置说明

### 1. LLM API Key 配置（`.env`）

在 `.env` 中配置兼容 OpenAI `/chat/completions` 接口的服务商即可。**只填一组（例如仅填 `ENHANCE_API_KEY`）时，`POLISH_*` 与 `ENHANCE_*` 会自动同步复用对应的 Key、`BASE_URL` 和 `MODEL`**：

```ini
# 示例 1：DeepSeek 官方（默认 BASE_URL 已配好）
ENHANCE_API_KEY=sk-你的DeepSeekKey
ENHANCE_MODEL=deepseek-chat

# 示例 2：SiliconFlow 等第三方兼容平台
ENHANCE_API_KEY=sk-你的SiliconFlowKey
ENHANCE_BASE_URL=https://api.siliconflow.cn/v1
ENHANCE_MODEL=deepseek-ai/DeepSeek-V3

# 可选：单独指定回译/低成本模型（用于「多引擎回译降AI」与三轮跨语言攻坚）
COMPRESSION_API_KEY=sk-你的Key
COMPRESSION_BASE_URL=https://api.siliconflow.cn/v1
COMPRESSION_MODEL=deepseek-ai/DeepSeek-V3.2
```

其他常用开关：
- `FORCE_LOCAL=true`：强制离线运行，不发起任何 LLM API 请求；
- `SEGMENT_SIZE=1200`：超长段落拆分上限（字符数）；
- `SEGMENT_SKIP_THRESHOLD=15`：低于该字数的短行视为标题跳过；
- `SYNONYM_PROB=0.6`：本地规则同义词替换概率（`0.0 ~ 1.0`）。

### 2. 部署第二路 `chinese-roberta-wwm-ext` 语义分类头（可选，约 400MB）

未部署时系统默认以「第一路 + 第三路」运行；如需启用三路完整融合：

```powershell
# 1. 安装推理依赖（如已安装可跳过）
pip install torch transformers safetensors

# 2. 拉取开源中文 AIGC 二分类权重到 ./models/roberta-aigc-zh（默认支持 hf-mirror 镜像）
python scripts/setup_roberta.py

# 或使用自建「中文人类论文 + 国产大模型生成语料」微调专属检测头：
python scripts/finetune_roberta_aigc.py --data data/zh_academic_aigc.jsonl --epochs 3
```

部署完成后重启服务，页面顶部状态栏会自动显示 **`第二路 RoBERTa 已就绪`**。

---

## 处理模式说明

| 模式标识 | 界面名称 | 适用场景与机制 |
| --- | --- | --- |
| `full` | **全面优化（润色+降AI）** | `≥20%` 段落直接走语义脱壳重构，`＜20%` 先润色再轻量降AI，兼顾表达与低 AI 率 |
| `enhance` | **仅降AI** | 主力降 AI 模式：高风险段语义脱壳重构 + Best-of-2 + 二三轮闭环攻坚 |
| `academic` | **学术优化（三维协同）** | 保持严谨期刊学术书面语的同时执行语义脱壳重构与句法突发度优化 |
| `polish` | **仅润色** | 侧重语病修正与学术流畅度提升，不触发降 AI 回滚门控 |
| `back_translate` | **多引擎回译降AI** | 通过中→英→中双语跨语言转写彻底打散原生中文 AI 句法结构 |
| `reduce_dup` | **仅降重（本地规则）** | 离线同义词与句式重组，零 API 消耗 |
| `reduce_ai` | **仅降AI（本地规则）** | 离线拆解 AI 套话、分点提纲与顿号三连，作为无 Key 兜底或快速初筛 |

---

## AI 风险评分与分级标准

全文输出 **综合疑似 AI 率（`0% ~ 100%`）**（按有效正文段落字符数加权汇总）：

| 疑似 AI 率区间 | 等级 | 参考含义 |
| --- | --- | --- |
| `0% ~ 19.9%` | **轻度**（绿色） | 人类写作与实证特征明显，处于多数高校/期刊 `<20%` 安全线内 |
| `20% ~ 39.9%` | **中度**（黄色） | 局部段落存在规整模板或过渡惯性，建议针对性降 AI |
| `40% ~ 59.9%` | **重度**（橙色） | 大面积符合大模型输出分布，建议使用「仅降AI」或「学术优化」重构 |
| `60% ~ 100%` | **高危**（红色） | 强 AI 套话、提纲排比与均质句式特征密集，需深度脱壳重构 |

段落级染色分级：`< 25%` **安全** / `25% ~ 44.9%` **轻度疑似** / `45% ~ 69.9%` **中度疑似** / `≥ 70%` **重度疑似**（非正文自动标记为 **已排除**）。

---

## API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 单页 Web 控制台 |
| `GET` | `/api/status` | 查询 LLM 可用状态与第二路 RoBERTa 检测头就绪状态 |
| `POST` | `/api/detect` | 导入预检：支持 `file` / `text` 与 `deep_detect`，返回全文评分、三平台参考值与逐段诊断 |
| `POST` | `/api/process` | 执行改写并导出 `.docx`：支持 `mode`、`output_mode`（`compare` / `clean`）、`skip_low_risk`、`deep_detect` |
| `GET` | `/downloads/{name}` | 下载生成的 `.docx` 文件（仅允许 `result_<8位hex>.docx`，防路径穿越；产物自动保留 24 小时） |

---

## 运行测试

```powershell
cd A:\aipolish
$env:PYTHONPATH = ".;.deps"
python -m unittest discover -s tests -v
```

> 注：`.deps/` 中的 `lxml` 与 `pydantic_core` 编译扩展对应 **Python 3.12**；若使用其他版本 Python 运行测试，`TestDocumentIOAndAPI` 中依赖这两项的 2 个集成用例会自动跳过，其余 47 项核心单元与管线测试均正常运行。

---

## 使用提示与声明

1. **热更新生效**：修改 `.env` 或后端代码后，请关闭原有控制台窗口并重新运行 `启动.bat`，浏览器建议按 `Ctrl+F5` 强制刷新。
2. **检测结果参考声明**：内置检测模型综合参考了知网、维普、万方的公开检测维度，适合本地自查与改写前后同口径对比；因各商业平台采用闭源专有权重并持续更新，定稿提交前仍请以学校或期刊指定官方系统的最终检测结果为准，不承诺通过任何特定平台的检测。
3. **本地引擎定位**：离线本地规则引擎主要承担兜底与表层结构拆解职责，正式学位论文或期刊投稿建议配置大模型 API Key 以获得最佳降 AI 与学术表达效果。
4. **用途边界声明**：本项目仅供个人自查、写作辅助与算法研究使用，检测结果仅供同口径参考；请勿用于规避学术诚信规范或其他不当用途，由此产生的后果由使用者自行承担。

---

## 常见问题（FAQ）

| 问题 | 解答 |
| --- | --- |
| **不配置 API Key 能用吗？** | 能。未配置 Key 或网络异常时自动降级为本地规则引擎（`reduce_dup` / `reduce_ai`），功能可用但降 AI 效果弱于 LLM 重构。 |
| **RoBERTa 检测头不装会怎样？** | 默认只跑「第一路 + 第三路」，零报错优雅降级；装上第二路后顶部状态栏显示「第二路 RoBERTa 已就绪」。 |
| **上传 `.docx` 会丢排版吗？** | `clean` 模式对 `.docx` 原地写回，保留字体、标题层级、表格、图片、公式与引用域代码；其他格式导出为纯净版 Word。 |
| **本地运行数据会上传吗？** | 不会。文档只在本地解析，仅向你自己配置的 LLM API 发送文本；未配置 API 时全程离线。 |

---

## 致谢

第二路语义检测基于以下公开权重与开源工作：

- [yuchuantian/AIGC_detector_zhv2](https://huggingface.co/yuchuantian/AIGC_detector_zhv2)
- [Hello-SimpleAI/chatgpt-detector-roberta-chinese](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta-chinese)

---

## 许可证

本项目采用 [MIT License](LICENSE) 开源。使用前请阅读仓库根目录的 `LICENSE` 文件。
