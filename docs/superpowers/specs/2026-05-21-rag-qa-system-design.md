# RAG 问答系统设计

## 背景与目标

本项目第一版要实现一个本地优先的 RAG 问答系统。核心需求是：用户通过 Web 页面上传或导入文档后，可以在页面中提问，系统基于已导入文档内容回答，并返回答案来源。

第一版面向 100 个以内的小型文本文档集合，后续需要能扩展到 1 万个以上文档。文档语言以中文为主，也可能包含中英混合内容。初期访问方式是 Gradio Web UI，后续可以复用核心模块增加 FastAPI 服务、Streamlit 页面或命令行工具。

第一版不包含用户账号、权限管理、多租户、复杂 Web UI、OCR、生产级监控和自动化评估平台。

## 技术选择

第一版采用 Python 实现。原始文档保存在本地目录，文档元数据使用 SQLite，向量库使用 Chroma。embedding 使用本地中文或多语言 embedding 模型。LLM provider 设计为可切换，支持 OpenAI 和 Ollama；默认可以先使用 OpenAI，若需要全免费本地运行，可以切换到 Ollama。

推荐存储布局如下：

```text
data/documents/       原始文档
data/chroma/          Chroma 向量库持久化目录
data/app.db           SQLite 元数据数据库
```

## 系统架构

系统分为四条清晰边界：文档加载、索引构建、检索、问答生成。

`document_loader` 负责读取 `.txt`、`.md` 和 `.pdf` 文件并提取纯文本。`indexer` 负责文本分块、计算 embedding、写入 Chroma，并将文档导入记录写入 SQLite。`retriever` 负责将用户问题转为 embedding，并从 Chroma 检索最相关的 top 4 文档片段。`qa_chain` 负责将用户问题、检索片段和提示词组合后调用 LLM，输出答案和来源。

LLM 调用通过 provider 接口封装。第一版实现 OpenAI 和 Ollama 两个 provider，业务逻辑不直接依赖具体模型服务。向量库第一版只实现 Chroma，但检索逻辑通过 `vector_store` 模块隔离，方便后续替换为 Qdrant。

## 项目结构

```text
rag_qa/
  app.py                 Gradio Web UI 入口
  config.py              配置读取
  document_loader.py     加载 txt、md、pdf
  splitter.py            文本分块
  embeddings.py          embedding 模型封装
  vector_store.py        Chroma 封装
  metadata_store.py      SQLite 元数据封装
  retriever.py           检索逻辑
  llm.py                 OpenAI/Ollama provider 封装
  qa_chain.py            组装 prompt 并生成答案
data/
  documents/
  chroma/
  app.db
eval/
  questions.yaml         简单验收问题集
```

## Web 界面

第一版使用 Gradio 提供 Web 页面。页面包含三个核心区域：文档上传区、文档列表区和问答区。

文档上传区支持上传单个或多个 `.txt`、`.md`、`.pdf` 文件。用户点击“导入文档”后，系统保存原始文件、提取文本、分块、计算 embedding，并写入 Chroma。导入结果在页面显示，包括成功数量、跳过数量和失败原因。

文档列表区展示已导入文档，包括文件名、导入时间、chunk 数量和状态。第一版只要求展示列表，不实现复杂的文档编辑和权限管理。

问答区提供输入框和回答展示区域。用户提交问题后，系统检索 top 4 相关片段，调用 LLM 生成答案，并在答案下方显示来源文件和片段摘要。

底层 RAG 模块不依赖 Gradio。后续如果需要命令行工具、Streamlit 页面或 FastAPI 服务，可以复用同一套 `indexer`、`retriever` 和 `qa_chain`。

## 导入与索引流程

导入流程如下：

```text
[PDF/TXT/MD] → 加载 → 分块 → 嵌入 → Chroma
                              ↓
                           SQLite 元数据
```

系统读取文档后先提取文本，再按固定大小和重叠区域分块。默认 chunk size 为 500 到 800 个中文字符，overlap 为 80 到 120 个字符，具体值通过配置调整。每个 chunk 写入 Chroma 时保存 metadata，包括 `doc_id`、文件名、页码或段落位置、chunk 序号和原始路径。

SQLite 保存文档级元数据，包括文件名、原始路径、文件 hash、导入时间、chunk 数量和导入状态。只有当文档成功写入 Chroma 后，才将文档状态标记为成功。

PDF 第一版使用 `pypdf` 解析。扫描版 PDF 和 OCR 不进入第一版范围。

## 问答流程

问答流程如下：

```text
用户问题 → 嵌入 → Chroma 检索 top_4 → 拼接提示词 + 上下文 → LLM → 答案 + 来源
```

用户提问时，系统使用与导入阶段相同的 embedding 模型对问题向量化，然后在 Chroma 中检索 top 4 个最相关 chunk。系统将这些 chunk 与用户问题拼接成 prompt，并要求 LLM 只依据给定上下文回答。

如果上下文不足以回答问题，系统应明确回答“根据已导入文档无法确定”。最终输出包括答案、来源文件和对应片段摘要。

## 配置

配置项包括：

```text
embedding_model        本地 embedding 模型名称或路径
llm_provider           openai 或 ollama
openai_api_key         OpenAI API key
openai_model           OpenAI 模型名称
ollama_base_url        Ollama 地址
ollama_model           Ollama 模型名称
chunk_size             文本块大小
overlap_size           文本块重叠大小
top_k                  检索数量，默认 4
chroma_path            Chroma 持久化目录
sqlite_path            SQLite 数据库路径
documents_path         原始文档保存目录
```

配置可以通过 `.env` 或配置文件读取。敏感信息只放本地环境变量或 `.env`，不写入代码。

## 错误处理

导入阶段遇到不支持的文件类型时，系统跳过并提示。PDF 解析失败时，记录失败原因，但不中断整个目录导入。文件 hash 未变化时，提示已跳过。embedding 或 Chroma 写入失败时，当前文档标记为失败，不写入成功状态，避免出现元数据与向量库不一致。

问答阶段如果 Chroma 为空，提示先导入文档。如果没有检索到相关片段，或检索结果不足以回答问题，系统回答“根据已导入文档无法确定”。如果 LLM provider 未配置或调用失败，系统显示明确错误，例如缺少 OpenAI API key 或 Ollama 服务未启动。

为了降低幻觉，prompt 必须明确要求模型只依据上下文回答，并在答案中显示来源。

## 测试与验收

测试分三层：单元测试、集成测试和手工验收。

单元测试覆盖文档加载、文本分块、文件 hash 去重和 SQLite 元数据写入。集成测试使用小型 `.txt` 和 `.md` 示例文档跑完整导入与检索流程，确认相关问题能检索到相关 chunk。手工验收使用 5 到 10 个问题验证答案是否忠实于文档，并检查来源输出是否正确。

第一版验收标准如下：

1. 可以通过 Web 页面上传并导入单个 `.txt`、`.md` 或 `.pdf` 文件。
2. 可以通过 Web 页面一次上传并导入多个文档。
3. 重复导入相同文件不会重复入库。
4. 用户可以通过 Web 页面提问。
5. 答案基于 top 4 检索片段生成。
6. 答案显示来源文件。
7. 文档没有相关内容时，系统能回答无法确定。
8. 支持通过配置切换 OpenAI 或 Ollama LLM provider。

为了靠近“至少 80% 的答案忠实于文档”的目标，第一版保留 `eval/questions.yaml`，用于记录问题、期望依据和相关文档名。每次调整分块、embedding 或模型后，可以用该文件进行手工或半自动验收。
