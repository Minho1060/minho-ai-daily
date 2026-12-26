# Minho AI Daily

聚焦 **Agent & Harness · Agent Eval · RSI · Training & Post-Training · AI Infra · Diffusion & Multimodal · Frontier · 人文思考** 的自动化多源 AI 工程日报系统。整个流水线使用纯 Python 3.9+ 标准库实现，产出唯一真相源归档、零构建静态网页、按月分片检索索引与 Atom 1.0 RSS 订阅源。

- 线上站点：https://minho1060.github.io/minho-ai-daily/
- Atom RSS：https://minho1060.github.io/minho-ai-daily/feed/atom.xml

---

## 端到端处理链路（从拉取到最终发布）

从并发拉取 16 个信源到发布静态站点与 RSS，数据按以下 7 个阶段顺序流转：

```text
[阶段 1] 16 源并发拉取 (src/daily/sources/)
         SSRF 防护 · 三态缓存 (live/cached/failed) · 保留最长正文 full_text (<=1800 字)
            │
            ▼
[阶段 2] 过滤、热度归一化与跨源去重 (src/daily/dedup.py)
         垃圾词拦截 · 源内 ln(1+heat)+MinMax 归一化 · URL / arXiv / GitHub / Jaccard 并查集聚类 · 近 4 日旧闻打标
            │
            ▼
[阶段 3] 五因子公平预排序与全量入池 (src/daily/rank.py)
         相关度 + 分档半衰期新鲜度 + 中性热度基线 + 共振加分 - 旧闻扣分 → 全量编号 E001..E2xx (上限 250)
            │
            ▼
[阶段 4] Stage 1 · LLM 全量标题扫描 (src/daily/curate.py)
         通览当日全部 ~220 簇紧凑索引 (无 URL / 无预分类) → 挑出 35-45 条 shortlist_ids + 3-5 条全盘 macro_signals
            │
            ▼
[阶段 5] 按需深文本补全 (src/daily/enrich.py)
         仅对入围 35-45 条中正文 <400 字的条目并发补抓 (GitHub README / 公开网页正文 / HN 原帖与热评)
            │
            ▼
[阶段 6] Stage 2 · LLM 深读精编与门禁校验 (curate.py + validate.py)
         宏观信号 + 8 条主线边界 + 编辑品位 + 1600 字正文 → 机械规范化 + 确定性反幻觉门禁 ──┐
            │                                                                                │ 校验失败
            │ 门禁通过                                                                       │ (最多 2 轮定长修复)
            ▼                                                                                └─► 回到 Stage 2
[阶段 7] 短 ID 确定性回填与静态编译 (src/daily/build.py)
         按短 ID 回填真实 URL 与热度 → data/daily/YYYY-MM-DD.json + site/ 静态站 + 月分片索引 + Atom RSS
```

### 阶段 1：声明式多源并发拉取与三态健康监控

由 [sources/__init__.py](src/daily/sources/__init__.py) 读取 [site.config.json](site.config.json) 中所有 `enabled: true` 的信源，使用 8 线程并发抓取，并为每个信源记录 `live` / `cached` / `failed` 三态遥测（延迟、条数、回退原因）。

当前内置 8 类适配器、16 个启用信源：

| 档位 (`tier`) | 信源 | 采集方式与正文保留策略 |
| :--- | :--- | :--- |
| `papers` | HF Daily Papers、arXiv (`cs.AI`/`cs.CL`/`cs.LG`/`cs.CV`) | 官方 API，保留完整 Abstract（最高 1800 字）并提取 `arxiv:<id>` 与关联 GitHub 仓库键 |
| `official` | OpenAI News、Hugging Face Blog、Google DeepMind、Google Research、GitHub Blog | 标准 RSS/Atom，解析 `description` 与 `content:encoded` 取最长去标签正文（最高 1800 字） |
| `engineering` | Simon Willison、Lil'Log、Latent Space | 标准 RSS/Atom，保留最长去标签正文（最高 1800 字） |
| `opensource` | GitHub Hot AI | 双路组合：GitHub Trending（无真实发布日，日期置 `None` 走中性新鲜度）+ 近 30 天新建高星 API（保留真实 `created_at`） |
| `community` | Hacker News | Algolia 首页高分讨论（AI 关键词过滤），记录 `hn_id` 供阶段 5 按需补拉原帖与热评 |
| `builders` | X Builders、AI Podcasts | 对接 `follow-builders` 公开源；播客自动跳过前约 200 字片头寒暄并保留核心讨论摘录（最高 1800 字） |
| `media` | 量子位、微信公众号（腾讯技术工程、阿里技术、海外独角兽、Z Finance） | RSS / Atom / JSON 桥接拉取，保留 Feed 内最长正文（最高 1800 字），不预设固定主线或强制保底 |

网络层（[net.py](src/daily/net.py)）统一执行公网主机 SSRF 防护（拦截环回、私网及非 HTTP(S) 协议）、gzip/deflate 自动解压、响应大小上限、HTML `<script>`/`<style>` 清洗，以及单源磁盘缓存（上游异常时自动降级为 `cached`）。

### 阶段 2：垃圾词过滤、源内热度归一化与跨源去重聚类

由 [dedup.py](src/daily/dedup.py) 与 [rank.py](src/daily/rank.py) 执行：

1. **垃圾词过滤**：标题或摘要命中 `ranking.blocked_words`（广告、优惠券、抽奖等）直接剔除。
2. **源内热度归一化**：按 `source_id` 分组，对具备数值热度的源（HF upvotes、HN pts、GitHub stars、X likes）先做 `ln(1 + heat)` 压缩，再在同源内部 Min-Max 归一化到 `[0, 1]`；无热度字段的源保留为 `None`，后续使用中性基线。
3. **三信号并查集（Union-Find）去重合并**：满足以下任一条件合并为同一事件簇（Cluster）：
   - 归一化 URL（去除 `utm_*`、`spm`、`ref` 等追踪参数）完全一致；
   - 命中相同规范实体键（`arxiv:<id>` 或 `github:<owner>/<repo>`），实现中英文跨源合并；
   - 标题分词 Jaccard 相似度 ≥ `0.45` 且至少共享 2 个词元（若两条分别携带互不交叠的规范实体键则禁止合并）。
4. **簇代表选举与跨日去重**：每个簇综合摘要完整度、档位优先级、归一化热度与原排位选出主代表，合并所有来源列表形成跨源共振数 `resonance_count`，保留簇内最长 `full_text` 与首个有效日期；同时比对过去 4 天归档 `data/daily/*.json`，出现过的 URL 或实体键打标 `seen_recently = True`。

### 阶段 3：五因子公平预排序与全量入池

由 [rank.py](src/daily/rank.py) 对每个去重事件簇计算综合得分并按 `(score, resonance_count)` 降序排列：

```text
score = max(0, 0.55 * rel + 0.25 * fresh + 0.12 * heat + resonance_bonus - penalty)
```

- **主线相关度 `rel`（0.55）**：按 8 条主线关键词匹配得分（命中 1/2/≥3 词分别得 `0.50` / `0.75` / `1.00`，零命中为 `0.15`）。
- **分档位时效新鲜度 `fresh`（0.25）**：指数衰减 `0.5 ** (age_hours / half_life)`；常规信源半衰期 `36h`，低频深度信源（`official`、`engineering`）放宽至 `96h`；缺少真实发布日期（如 GitHub Trending）取中性值 `0.45`。
- **热度分 `heat`（0.12）**：取簇内最大归一化热度；无热度字段的源统一取中性基线 `0.45`。
- **跨源共振加分 `resonance_bonus`**：`min(0.27, 0.09 * (resonance_count - 1))`，4 源及以上封顶 `+0.27`。
- **跨日旧闻惩罚 `penalty`**：`seen_recently = True` 扣除 `0.35`。

候选池上限为 `candidate_pool_max = 250`（当日去重事件通常约 180–230 簇，全量进入阶段 4；超出时按单源上限 `max_candidates_per_source = 25` 均衡截断），最终顺序编号为 `E001`..`E2xx`。

### 阶段 4：Stage 1 · LLM 全量扫描初筛

当候选簇数量大于 `stage1_min_trigger`（默认 `45`）时，[curate.py](src/daily/curate.py) 先执行全量扫描：

- **输入**：全部去重事件簇的单行紧凑索引（`ID | 档位 | 来源(热度) | 日期 | 共振/近几日标记 :: 标题`），省略原始 URL 与规则猜测标签，总长度约 25k–35k 字符。
- **输出**：
  1. `shortlist_ids`：挑选 **35–45 条**值得进入深读阶段的高信噪比候选，兼顾多信源均衡与个人编辑品位；
  2. `macro_signals`：基于当日**全部**事件提炼的 **3–5 条**纯文本全盘宏观观察（自动剥离短 ID 引用，避免下游产生跨池误引）。
- **容错**：对 Stage 1 输出做确定性校验（最多 1 轮修复），若仍不足或异常则自动按预排序补齐至目标规模。

### 阶段 5：按需深文本补全（Enrich）

由 [enrich.py](src/daily/enrich.py) 仅针对 Stage 1 入围的 **35–45 条**候选检查正文厚度（8 线程并发、单请求 6 秒超时、512 KB 体积上限、严格走 SSRF 防护）：

- 采集期 `full_text` 已达 **400 字以上**（如 arXiv、HF Papers、GitHub Blog、Latent Space、Lil'Log、AI Podcasts 及带全文的微信公众号）直接复用，零额外请求；
- **GitHub 仓库**：拉取仓库 `README.md`（优先 GitHub API raw，回退 `raw.githubusercontent.com`），清除徽章、图片与大段代码块，提炼前 1600 字说明与基准；
- **摘要极短的公开博客/媒体**（如 Hugging Face Blog、Google DeepMind、Google Research、量子位）：抓取文章页面并剔除 `<nav>`/`<footer>`/`<script>`/`<style>`，从所有 `<article>`/`<main>` 块中择优提取段落最丰富的正文前 1600 字；
- **Hacker News**：优先提取外链文章首段；若外链不可抓取或为自发讨论帖，则拉取 Algolia Item API 原帖说明与前 3 条高赞评论；
- **边界保护**：跳过微信正文页、X/Twitter、Reddit、YouTube 及二进制/PDF 链接；任意单条抓取失败均静默降级回原摘要。

### 阶段 6：Stage 2 · LLM 深读精编、机械归一与反幻觉门禁

由 [curate.py](src/daily/curate.py) 与 [validate.py](src/daily/validate.py) 完成最终成稿与校验：

- **输入**：Stage 1 的全盘 `macro_signals`、8 条主线的互斥边界说明、`editorial_preferences` 编辑品位、禁用套话词表，以及入围 35–45 条的深文本摘录（每条最高 1600 字，不含 URL 与规则预分类标签）。
- **输出**：单份严格 JSON，包含 `date`、`daily_take`（当日主线总结）、`top_picks`（4 条头版重点 ID）、`trends`（3–5 条结合全盘信号与深读正文的跨事件趋势判断）与 `items`（15–35 条精选条目，每条含 `id`/`kind`/`tracks`/`title`/`summary`/`note`）。
- **轻量机械规范化**：在校验前自动修正无害的格式瑕疵（缺失日期补齐、重复项去重、枚举大小写归一化、`tracks` 上限截断、轻微超出 `max_items` 时优先保留 `top_picks` 与趋势证据并裁剪末尾项），减少无意义的整轮重写；同时严格保留对幻觉 ID、禁用套话与内容缺失的拦截。
- **确定性门禁与定长修复环**：校验所有短 ID 必须存在于入围深读子集、`kind`/`tracks` 合法、头版 4 条均带工程点评且排除近几日旧闻且首主线至少覆盖 2 个方向、每条趋势至少有 2 个站内有效 `evidence_ids`、全文零禁用套话。未通过时仅携带基础提示与**最新一轮**失败结果进入定向修复（最多 2 轮），避免多轮失败 JSON 堆叠膨胀上下文。

### 阶段 7：短 ID 确定性回填、静态编译与发布校验

由 [build.py](src/daily/build.py) 与 [validate.py](src/daily/validate.py) 收尾：

1. **防幻觉回填**：大模型输出全程不含 URL 与热度数据，构建器按短 ID 从候选池确定性回填规范化 `primary_url`、多源共振链接数组 `sources`、`heat_badge`、`entity_keys` 与三态信源遥测，写入唯一真相源 `data/daily/YYYY-MM-DD.json`。
2. **静态站点与 RSS 编译**：读取全部 `data/daily/*.json`，生成：
   - `site/data/daily/YYYY-MM-DD.json`（单日账本）
   - `site/data/manifest.json`（全站日期索引与统计）
   - `site/data/site_meta.json`（站点元信息、主线与信源目录）
   - `site/data/search/index.json` + `site/data/search/YYYY-MM.json`（按月分片检索与 Track 时间线数据）
   - `site/feed/atom.xml`（近 20 期 Atom 1.0 RSS）
3. **发布前完整性校验（`validate`）**：核对前端必需文件、`manifest` 与每日 JSON 完整性、每条 URL 协议合法性、趋势 `evidence_ids` 闭环、按月分片文件与 `atom.xml` XML 结构。

---

## 仓库结构

| 路径 | 职责 |
| :--- | :--- |
| [site.config.json](site.config.json) | 声明式总配置（信源清单、8 条主线关键词与边界描述、排序参数、两阶段与补全阈值、编辑品位、禁用套话、默认 LLM 端点） |
| [scripts/daily.py](scripts/daily.py) | CLI 入口（`sources` / `collect` / `curate` / `build` / `validate` / `eval` / `run`） |
| [src/daily/sources/](src/daily/sources) | 8 类信源适配器与并发调度器 |
| [src/daily/net.py](src/daily/net.py) | SSRF 防护抓取、URL 规范化、实体键提取、HTML 清洗与磁盘缓存 |
| [src/daily/dedup.py](src/daily/dedup.py) | 源内热度归一化、跨语言并查集聚类与近 4 日历史去重 |
| [src/daily/rank.py](src/daily/rank.py) | 五因子公平预排序、单源上限控制与 Stage 1 / Stage 2 无锚定格式化 |
| [src/daily/enrich.py](src/daily/enrich.py) | 按需并发深文本补全（GitHub README / 公开网页正文 / HN 讨论） |
| [src/daily/curate.py](src/daily/curate.py) | OpenAI 兼容客户端、两阶段策展、机械规范化、定长修复环与离线启发式降级 |
| [src/daily/validate.py](src/daily/validate.py) | 入库前策展门禁校验与构建后静态站/RSS 完整性校验 |
| [src/daily/build.py](src/daily/build.py) | 短 ID 回填、SSOT 归档写入、月分片编译与 Atom RSS 生成 |
| [src/daily/eval.py](src/daily/eval.py) | 基于 `evals/golden/` 的离线 `--mock` 与多模型 `--models` 评测引擎 |
| [site/](site) | 原生 HTML / CSS / JS 极简静态前端（双主题、信源筛选浮窗、趋势证据跳转高亮、按月分片 Track 时间线） |
| [data/daily/](data/daily) | 每日归档唯一真相源（`YYYY-MM-DD.json`） |
| [tests/](tests) | 覆盖网络/去重/排序、按需补全、两阶段策展/评测、回填/构建的单元测试 |

---

## 本地运行与评测

无需安装第三方包，Python 3.9+ 直接运行：

```bash
# 查看已配置信源与开关状态
python3 scripts/daily.py sources

# 运行单元测试、离线评测与静态站校验
python3 -m unittest discover -s tests -v
python3 scripts/daily.py eval --mock
python3 scripts/daily.py validate
```

### 模式 A：API 全自动运行（兼容 Gemini / DeepSeek / OpenAI）

```bash
export LLM_API_KEY="your-api-key"
# 默认即指向 Gemini OpenAI 兼容端点与 gemini-3.8-flash，可按需覆盖：
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_MODEL="gemini-3.8-flash"

# 完整运行（两阶段策展 + 按需正文补全 + 构建 + 校验）
python3 scripts/daily.py run --force

# 可选调试参数：--no-enrich（跳过外链补抓）、--single-stage（跳过 Stage 1）
```

多模型横评（基于 `evals/golden/` 样本）：

```bash
python3 scripts/daily.py eval --models gemini-3.8-flash,gemini-3.5-flash-lite
```

### 模式 B：本地 Agent 交互策展（零额外 API 费用）

```bash
# 1. 采集去重并输出无 URL、无预分类锚定的候选摘要
python3 scripts/daily.py collect --out out/candidates.json --dump-for-agent

# 2. 由当前 Agent 按契约写出 out/curated.json 后回填编译并校验
python3 scripts/daily.py build --candidates out/candidates.json --curated out/curated.json --curation-mode agent
python3 scripts/daily.py validate

# 3. 本地静态预览
python3 -m http.server 8080 --directory site
```

---

## GitHub Actions 自动日更与自定义配置

### 自动发布与 Pages 部署

1. 在仓库 **Settings → Pages → Build and deployment** 中将 Source 设为 **GitHub Actions**。
2. 在 **Settings → Secrets and variables → Actions** 中配置：
   - Secret：`LLM_API_KEY`（或 `GEMINI_API_KEY`）；未配置时 `daily.yml` 会安全跳过，保持现有归档不变。
   - 可选 Secret：`WECHAT_RSS_BASE_URL`、`WECHAT_RSS_AUTH_TOKEN`（用于自建微信公众号 RSS 网关）。
   - 可选 Variables：`LLM_BASE_URL`、`LLM_MODEL`。
3. [.github/workflows/daily.yml](.github/workflows/daily.yml) 每天北京时间 `09:00` 自动执行采集、两阶段策展、构建、校验、提交并部署至 GitHub Pages，也支持 `workflow_dispatch` 手动指定 `date`、`model`、`sources` 或开启 `dry_run` 做试跑验证。

### 自定义信源与微信公众号接入

编辑 [site.config.json](site.config.json)（或创建不入库的 `site.config.local.json` 做本地深度合并覆写）：

- **增减信源**：调整 `sources[*].enabled`，或直接追加 `"type": "rss"` 节点接入任意标准 RSS / Atom 源；
- **调整主线与品味**：在 `tracks` 中维护关键词与边界说明，在 `curation.editorial_preferences` 中维护优先与降权偏好，在 `curation.banned_cliches` 中维护禁用词表；
- **微信公众号（`wechat_mp`）**：通过标准 RSS / Atom / JSON 桥接服务（如自建 `we-mp-rss` / `WeWe-RSS` 或公开 `wechat2rss` 源）接入。单号公开链接可直接写入 `accounts[*].feed_url`；自建私有网关可将服务基址写入环境变量 / Secret `WECHAT_RSS_BASE_URL`，配置中只需填 `name` 与 `feed_id`。

## License

[MIT](./LICENSE)
