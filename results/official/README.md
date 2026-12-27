# 正式評估摘要

## 評分 v2 勘誤

整張沒有抽取結果時，舊版先填入七個空欄，再與標準答案比對。標準答案也空白的欄位因此得分。v2 讓整張失敗的七欄皆為零，保留有效結果中雙方空欄相符的規則。每組的分母固定為圖片數乘七。本次只重算既有分數。下方另列品項更正，歷史延遲、成本和 JSON 有效率沿用原始紀錄。

| 資料集 | 設定 | 完全失敗張數 | Exact 命中 v1 → v2 | Fuzzy 命中 v1 → v2 | 分母 |
|---|---|---:|---:|---:|---:|
| 合成繁中 | Qwen3-VL-8B | 1 | 306 → 304 | 309 → 307 | 315 |
| 合成繁中 | Qwen3-VL-8B ＋ OCR | 1 | 309 → 307 | 309 → 307 | 315 |
| SROIE | Qwen3-VL-8B | 2 | 261 → 255 | 268 → 262 | 315 |
| SROIE | GPT-5.4-nano ＋ OCR | 2 | 270 → 264 | 279 → 273 | 315 |
| 公開繁中探查 | Qwen3-VL-8B | 1 | 25 → 24 | 26 → 25 | 35 |

其餘 11 組不變。SROIE 的 GPT-5.4-nano 無提示組仍為 270/315，解除原本的並列。合成繁中的 Qwen3-VL-8B 無提示組和無前處理傳統管線同為 304/315。五張探查單獨列出，不併入兩組正式評估。

### 品項的分母與修正

整筆抽取失敗時，品項 precision、recall、F1 各記零。原版把這種情形視為成功抽出空清單，因此 precision 總得一分，若標註也空白，recall 與 F1 也各得一分。有效紀錄的空清單比對不變。

| Qwen3-VL-8B 設定 | 張數 | Precision v1 → v2 | Recall v1 → v2 | F1 v1 → v2 | 名稱比對有效張數 |
|---|---:|---:|---:|---:|---:|
| 合成繁中，無提示 | 45 | 0.992593 → 0.970370 | 0.970370 → 0.970370 | 0.970370 → 0.970370 | 44 |
| 合成繁中，有提示 | 45 | 0.994444 → 0.972222 | 0.972222 → 0.972222 | 0.972222 → 0.972222 | 44 |
| 公開繁中探查，無提示 | 5 | 1.0 → 0.8 | 1.0 → 0.8 | 1.0 → 0.8 | 3 |

品項指標為逐張平均。名稱完全相符率只平均有成功配對的圖片。清單中的 `name_n` 為這項分母，`failed_empty` 是整筆失敗且標註無品項的張數。SROIE 沒有品項標註，不計分。

### SROIE 的欄位組成

[轉換程式](../../scripts/download_sroie.py) 固定把發票號碼與兩個統編欄位設為空，將文件類型設為收據。已核對 45 份標註。有效字典若七欄都填空，仍命中 135/315。整筆失敗得零。下表列出七欄主指標外的兩個診斷，協助判讀這批樣本。

| 設定 | 非空四欄 / 180 | 店名、日期、總額 / 135 |
|---|---:|---:|
| Pipeline A，有前處理 | 85 | 57 |
| Pipeline A，無前處理 | 93 | 63 |
| Qwen3-VL-8B，無提示 | 131 | 109 |
| Qwen3-VL-8B，有提示 | 127 | 104 |
| GPT-5.4-nano，無提示 | 136 | 93 |
| GPT-5.4-nano，有提示 | 138 | 110 |

第四欄為文件類型。GPT-5.4-nano 在七欄與三欄的比較方向相反。同張收據的各欄相關，315 格僅來自 45 張收據。這是描述性比較，不做顯著性推論。

### 離線核對

[彙總扣分清單](failed_record_credits_v2.json) 以歷史來源摘要的 SHA-256 對應每個資料集。各欄數量只計入整張失敗卻獲得的命中。逐項核對原始紀錄後，這批失敗樣本的 exact 與 fuzzy 誤得分相同，兩者各自從原有命中數扣除，未列出的欄位扣零。只憑公開資料可以驗算算術，無法獨立確認哪些圖片抽取失敗。

```powershell
# 公開版可執行。只用 Python 標準庫，列出 16 組設定、純量分數、品項或 SROIE 分欄統計。
python scripts/verify_receipt_scores.py

# 持有原始三組本機 v1 檔案時，另驗證逐張分數與來源摘要。
python scripts/verify_receipt_scores.py --check-local
```

新評估的 summary 各組會寫入 `scalar_scoring_version: 2`。另記錄整筆失敗數、有效紀錄率、品項名稱分母、成本估算樣本數。API 成本只以同時有輸入和輸出 token 的文件估算，本機估算用有 GPU 秒數的文件。估算值不能代替實際帳單。後端例外計入等待時間，舊紀錄不追估。請使用新目錄。同一版本可以續跑，舊結果或缺少配對檔時停止。下列歷史匯出器只接受原始 v1 格式。

## 保留的 v1 摘要

這個資料夾收錄可公開查核的歷史評估摘要。

- [`synthetic_45_summary.json`](synthetic_45_summary.json)：固定種子 42 生成的 45 張合成繁體中文發票／收據。
- [`sroie_45_summary.json`](sroie_45_summary.json)：從 `rth/sroie-2019-v2` `test` split 以固定種子 42 抽出的 45 張收據。
- [`public_zh_receipts_5_summary.json`](public_zh_receipts_5_summary.json)：5 張 Wikimedia Commons
  公開臺灣繁中真實收據的小型 external failure probe；不是第三組正式 45 張 benchmark。

每份 artifact 都包含資料集識別、該資料集實際執行的配置、當時使用的 headline metrics、
完整聚合指標，以及來源 `summary.json` 的 SHA-256。兩個 45 張正式 benchmark 各有六個配置；
5 張 add-on 有四個本機配置。逐張預測、OCR 文字、圖片與執行期錯誤訊息不在公開 artifact 中。

## v1 產生與驗證

以下操作只讀取既有 JSON，不載入模型、不讀取 `.env`，也不發出網路請求：

```powershell
# 從本機正式結果重新匯出
.venv\Scripts\python scripts\export_official_results.py

# 不寫檔，只確認公開 artifact 與本機來源完全一致
.venv\Scripts\python scripts\export_official_results.py --check
```

預設來源為：

- `results/eval_synthetic_45/summary.json`
- `results/eval_sroie_45/summary.json`
- `results/eval_real_zh_receipts/summary.json`

這三個原始實驗資料夾刻意不進版控；保留評估工作區的人可以用 `--check` 重建查核。
Exporter 採欄位白名單，遇到未知欄位、配置缺漏、樣本數不符或非有限數字會直接停止，
輸出也不包含時間戳，因此相同來源會得到 byte-for-byte 相同的檔案。

SROIE 的來源、授權標示與論文引用見 [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)。
