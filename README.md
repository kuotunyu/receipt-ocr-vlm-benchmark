# receipt-ocr-vlm-benchmark

[![CI](https://github.com/kuotunyu/receipt-ocr-vlm-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/kuotunyu/receipt-ocr-vlm-benchmark/actions/workflows/tests.yml)
![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
[![Release](https://img.shields.io/badge/release-v0.2.0-blue.svg)](https://github.com/kuotunyu/receipt-ocr-vlm-benchmark/releases/tag/v0.2.0)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-yellow.svg)](LICENSE)

一個可重現的文件 AI 評測 repository，包含兩條彼此隔離的研究軌：

1. **Receipt extraction**：比較傳統 OCR／規則管線與本機或 API VLM 的結構化欄位擷取。
2. **Complex-document parsing**：追蹤 parser 錯誤如何經由 Spatial Document IR、chunking、
   retrieval 傳到下游答案與 citation。

這不是發票 SaaS、ChatPDF 或 production deployment。Repository 的重點是公平比較、可重建
artifact、失敗歸因，以及在候選方案沒有通過 frozen gate 時保留 **NO-GO** 結論。

## 兩條評測軌

```mermaid
flowchart LR
    subgraph R["Receipt extraction track"]
        RI["Receipt images"] --> A["Pipeline A<br/>OpenCV + PaddleOCR + rules"]
        RI --> B["Pipeline B<br/>VLM + optional OCR hint"]
        A --> S["Shared schema + normalization"]
        B --> S
        S --> M["Exact / fuzzy / items / latency / cost"]
        M --> RA["Privacy-safe aggregate artifacts"]
    end

    subgraph D["Complex-document parsing track"]
        PDF["Checksum-pinned public PDFs"] --> P["Parser adapters"]
        P --> IR["Spatial Document IR"]
        IR --> C["Chunking + retrieval"]
        C --> Q["Deterministic QA + citations"]
        Q --> G["Frozen promotion gates"]
    end
```

兩條軌共用 repository 的測試與 release discipline，但 complex-document 程式不覆寫 receipt
schema、正式結果或原始實驗資料。

## Track A：Receipt extraction

### 設計

- **Pipeline A**：OpenCV deskew／denoise／可選二值化 → PaddleOCR 3.x → 座標分行與規則擷取；
  只有規則完全抓不到品項時，才可選用本機 Qwen 補漏。
- **Pipeline B**：Qwen3-VL（Ollama）或 API backend → JSON 解析 → 共用 schema 驗證；格式或
  schema 失敗時帶回錯誤重試，連線／認證錯誤則直接停止，避免浪費 API 額度。
- 兩條管線使用同一份 [`invoice_schema.json`](schema/invoice_schema.json) 與正規化規則，避免
  evaluator 偏向任一管線。
- OCR hint 是待驗證介入，不預設一定有益；正式結果同時保留有／無 hint 與有／無前處理配置。

### 公開結果邊界

| Dataset | 規模 | 用途 | 主要限制 |
|---|---:|---|---|
| 合成繁中發票／收據 | 45 | 固定 seed 的 controlled benchmark | 手寫、印章與紙張劣化都是工程化模擬 |
| SROIE 英文真實收據 | 45 | 語言／版面轉移測試 | 沒有品項標註，不能評估 items |
| Wikimedia 繁中真實收據 | 5 | external failure probe | 樣本太小，不是第三組正式 benchmark |

以下為兩個 45 張資料集的七欄平均精確比對率（評分 v2）。整張抽取失敗一律零分，有效紀錄中的雙方空欄仍可得分。
[評分勘誤與離線重算](results/official/README.md) 列出新舊分數與分母。[原始報告](EVAL_REPORT.md) 保留 v1 及當時的延遲、成本與品項分析。

| Configuration | 合成繁中 Avg Exact | SROIE Avg Exact |
|---|---:|---:|
| Pipeline A，有前處理 | 0.917 | 0.390 |
| Pipeline A，無前處理 | 0.965 | 0.416 |
| Qwen3-VL-8B | 0.965 | 0.810 |
| Qwen3-VL-8B + OCR hint | **0.975** | 0.803 |
| GPT-5.4-nano | 0.660 | **0.857** |
| GPT-5.4-nano + OCR hint | 0.908 | 0.838 |

SROIE 的 GPT-5.4-nano 未加 OCR 提示時命中 270/315 欄，加上提示後為 264/315 欄。原本的並列來自兩張抽取失敗仍取得六個空欄分數。合成繁中資料的 Qwen3-VL-8B 無提示組則與無前處理的 Pipeline A 同為 304/315 欄。

SROIE 有三欄固定為空，文件類型也固定。若只看店名、日期與總額，GPT-5.4-nano 無提示時命中 93/135 欄，有提示時命中 110/135 欄。七欄總分與實際欄位的比較方向不同，不能據此斷定 OCR 提示一定有害。[分欄結果與品項修正](results/official/README.md) 同時保留兩種觀點。

這些數字支持「規則管線在分布轉移下明顯退化」的案例分析，但不證明任何模型在一般收據、
所有語言或 production 流量下全面優越。公開 aggregate artifacts 位於
[`results/official/`](results/official/README.md)，不含逐張預測、原始圖片、OCR 文字或 API
錯誤內容。

## Track B：Complex-document parsing

這條獨立研究軌比較 PyMuPDF、PaddleOCR + layout、LiteParse、table reconstruction、hybrid
router、Qwen3-VL 與 targeted-VLM routing。共同 IR 保存 page、bbox、reading order、section
path、parser version 與 source provenance，再量測 parser、retrieval、answer 與 citation 的錯誤鏈。

目前最重要的結論不是「VLM 一定更好」，而是：

- 5 份開發文件／26 頁／37 個人工 hard cases 上，全域 Qwen3-VL parser 與多個 enrichment
  方案沒有通過 frozen promotion gates。
- 2 份 untouched targeted-VLM promotion 文件／26 題上，candidate 的 MRR 下降，因此正式
  決策仍是 **NO-GO**。
- 3 份 source-assisted scale-validation 文件／24 頁／39 題支持 targeted candidate，但該批
  annotation 參考過 embedded text layer，所以只能記為 `SUPPORTS-CANDIDATE`，不能覆寫 untouched
  holdout 的 NO-GO。

完整資料設計、parser matrix、external holdout、promotion gate 與 scale-validation 結果見
[Complex-document benchmark](docs/COMPLEX_DOCUMENT_BENCHMARK.md)；compact 結果與重建指令位於
[`results/complex_document/`](results/complex_document/README.md)。

## 快速驗證（不呼叫模型、不使用網路）

CI 使用 Python 3.10 與最小離線依賴：

```powershell
uv venv --python 3.10
uv pip install --python .venv\Scripts\python.exe -r requirements-test.txt
.venv\Scripts\python.exe -m pytest -p no:cacheprovider
```

驗證公開結果契約：

```powershell
.venv\Scripts\python.exe scripts/export_official_results.py --check
.venv\Scripts\python.exe scripts/verify_complex_results.py
```

這些命令只讀取已存在的 JSON／IR artifacts，不讀 `.env`、不下載模型，也不呼叫付費 API。

## 執行單張收據

完整 receipt pipeline 需安裝 [`requirements.txt`](requirements.txt) 中的 OCR／backend 依賴；
本機 VLM 另需 Ollama 與對應模型。API backend 必須先複製 [`.env.example`](.env.example) 並填入
自己的 key。單張推論入口是 [`scripts/run_pipeline.py`](scripts/run_pipeline.py)。

```powershell
# Pipeline A：傳統 OCR／規則；關閉可選 LLM 補漏
.venv\Scripts\python.exe scripts/run_pipeline.py --pipeline a --image <receipt.jpg> --no-llm

# Pipeline B：本機 Qwen3-VL，可選 OCR hint
.venv\Scripts\python.exe scripts/run_pipeline.py --pipeline b --image <receipt.jpg> --backend qwen3-vl --ocr-hint
```

正式批次評測入口是 [`scripts/run_eval.py`](scripts/run_eval.py)。它可能啟動本機模型或呼叫 API；
先執行 `--help` 並確認 dataset、backend、output 與費用邊界，不應把它當成 CI smoke test。

## Repository 導覽

| 路徑 | 職責 |
|---|---|
| [`src/pipeline_a/`](src/pipeline_a/) | OpenCV、PaddleOCR、layout、規則抽取與可選本機 LLM 補漏 |
| [`src/pipeline_b/`](src/pipeline_b/) | VLM backends、prompt、JSON/schema 驗證與 retry boundary |
| [`src/eval/`](src/eval/) | exact/fuzzy/items、latency、stability 與 cost metrics |
| [`src/complex_document/`](src/complex_document/) | parser adapters、Spatial IR、chunking、routing、retrieval 與 downstream eval |
| [`schema/`](schema/) | Receipt schema 與 Spatial Document IR schema |
| [`scripts/`](scripts/) | 下載、執行、匯出與 fail-closed verifier |
| [`results/official/`](results/official/) | Receipt privacy-safe aggregate results |
| [`results/complex_document/`](results/complex_document/) | Complex-document compact results與 promotion evidence |
| [`tests/`](tests/) | 離線 unit、contract 與 artifact verification tests |

工程選型與失敗分析另見 [DESIGN.md](DESIGN.md)。

## Release、資料與授權

`v0.2.0` 是 code + privacy-safe aggregate results 的 GitHub release。Repository 不發布 API keys、
模型權重、SROIE/raw receipt images、官方 PDF、逐頁 screenshot/crop，或含原始內容的本機 artifacts。

- 作者原創程式碼： [MIT License](LICENSE)。
- SROIE 衍生範例、Wikimedia receipts 與官方 PDF：沿用各自上游條款；不會被根目錄 MIT
  License 重新授權。
- 來源、修改、checksum 與再散布邊界： [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

這個 release 尚未宣稱 Zenodo archival package；第三方資料與 download-only PDF 的授權邊界必須
先保持分離。
