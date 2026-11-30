# 正式結果（Formal results）

本頁是 2026-11-29/30 的全套重跑結果（decision 020）。事先登記的 10 月結果見 commit 61ceae1 的版本：
https://github.com/jingwenliu0113-afk/rust-hnsw/blob/61ceae1/docs/results.md

> English: this page shows the full re-run of 2026-11-29/30 (decision 020; the pre-registered October results are in the version at commit 61ceae1, linked above). It transcribes the key tables of the four formal benchmark reports, value for value, so that readers of the public repository can see every verdict. The reports themselves are generated locally and are not in Git; their SHA-256 digests are listed below. The page is in Traditional Chinese, like the decision logs.

本文件把四份正式報告的關鍵內容照原值轉錄，讓沒有 `results/` 的讀者也看得到完整的判定。表中的數字逐字取自報告（含報告的有效位數與 `median [min, max]（builds）` 的寫法）；除了明確標為「換算」的單位換算，沒有重新計算或四捨五入。需要精簡時只省略列或欄，並在表前註明。每一節都標明數字的來源報告。

- 判定規則都在看任何正式效能數字之前登記：比較規則 [010](decisions/010-comparison-rules.md)、Gate 的讀法 [015](decisions/015-gate-evidence.md)（寫於早期 GloVe formal 1–4 完成之後、看任何效能數字或報告之前，015 照實記錄）、Advanced C 的假設與判定 [019](decisions/019-advanced-c-vector-quantization.md)（在任何量化結果之前）。
- 本文件只轉錄，不改任何判定。報告與本文件不一致時，以報告為準，本文件是錯的（`tests/test_results_doc.py` 在本機有報告時逐項比對）。

## 1. 來源與核對（Sources）

- Core 的兩份報告由 `benchmarks/report.py`、Advanced C 的兩份由 `benchmarks/quant_report.py`，從正式（formal）run 產生。
- `results/` 不進版控（decision [008](decisions/008-benchmark-runner.md) §12；`.gitignore` 排除 `/results/`）。報告與原始 run（`run.json`、每個量測點的檔案）都不在 repo 中；其中 `run.json` 與 `report.json` 含有本機路徑與其他程序的命令列。因此只有 repo 的讀者無法重產這些報告，也無法重產正式數字（數字與機器相關）。
- 下表是本機報告檔的 SHA-256，供持有報告的人核對本文件轉錄的是哪一份。

<!-- check:sha256 -->
| 檔案 File | SHA-256 |
| --- | --- |
| `results/reports/glove-100-angular/report.md` | `ebed56df5ea66748e7debddf7bcb8880334fe61b1011b7ac087aa00565a0a8b4` |
| `results/reports/glove-100-angular/report.json` | `91b20afd60100c082cd4af6cf0f8885148589b67788808be36e3de33586f8373` |
| `results/reports/simplewiki-embeddinggemma2-100k/report.md` | `4cfb93503175f3dad8132b442299b82deb4cc375173d647e8141f75e10263e54` |
| `results/reports/simplewiki-embeddinggemma2-100k/report.json` | `ee419c2ef34985178102340eb0e7a8b75da7e4a0155b6391ce2b601834928398` |
| `results/reports/quant-glove/report.md` | `7ecf2da00961b263cdb9e734b9537043197a00aa6fb508da04475ada0c57cce1` |
| `results/reports/quant-glove/report.json` | `30e21913df4475cd67c5216e6f8bb292fd8ff4fa371886879a6169ffc9517bc6` |
| `results/reports/quant-text/report.md` | `0bfef3caac1d8a4d83b5653afb085bcdfa4a73e00fd5bd1b34971e1e0fcc7a26` |
| `results/reports/quant-text/report.json` | `9fcce7801d82287622c07636eae40bab62ad9402318c2b334ddf08e530900dae` |

### 1.1 產生報告的 run（取自各報告的「合併的 run」段）

commit 與協定取自各 run 的 `run.json`（metadata 的 git commit；git 狀態都是乾淨的）。全套 22 份正式 run（Core 12 份、Advanced C 10 份）都在同一個乾淨 commit `61ceae1`、協定 `008-v5` 下完成，沒有任何失敗或排除的 run。

<!-- check:runs -->
| 報告 Report | run | 狀態 Status | config | 協定 Protocol | commit |
| --- | --- | --- | --- | --- | --- |
| glove-100-angular | `20261129T164250Z-formal` | complete | `benchmarks/configs/glove-formal-1-m16-order.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T174135Z-formal` | complete | `benchmarks/configs/glove-formal-2-m16-seeds-efc400.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T183024Z-formal` | complete | `benchmarks/configs/glove-formal-3-m48-seeds-1-2.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T190700Z-formal` | complete | `benchmarks/configs/glove-formal-4-m48-seeds-3-4.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T194337Z-formal` | complete | `benchmarks/configs/glove-formal-5-m48-seed-5-efc100.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T201130Z-formal` | complete | `benchmarks/configs/glove-formal-6-m32-300k.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T205659Z-formal` | complete | `benchmarks/configs/glove-formal-7-m8.toml` | 008-v5 | `61ceae1` |
| glove-100-angular | `20261129T210859Z-formal` | complete | `benchmarks/configs/glove-formal-8-full.toml` | 008-v5 | `61ceae1` |
| simplewiki-embeddinggemma2-100k | `20261129T222531Z-formal` | complete | `benchmarks/configs/text-formal-1-m16-order.toml` | 008-v5 | `61ceae1` |
| simplewiki-embeddinggemma2-100k | `20261129T235809Z-formal` | complete | `benchmarks/configs/text-formal-2-m16-seeds-efc400.toml` | 008-v5 | `61ceae1` |
| simplewiki-embeddinggemma2-100k | `20261130T011828Z-formal` | complete | `benchmarks/configs/text-formal-3-m8-efc100.toml` | 008-v5 | `61ceae1` |
| simplewiki-embeddinggemma2-100k | `20261130T015140Z-formal` | complete | `benchmarks/configs/text-formal-4-highm-scaling.toml` | 008-v5 | `61ceae1` |
| quant-glove | `20261130T040442Z-formal` | complete | `benchmarks/configs/quant-glove-seed-1.toml` | 008-v5 | `61ceae1` |
| quant-glove | `20261130T043400Z-formal` | complete | `benchmarks/configs/quant-glove-seed-2.toml` | 008-v5 | `61ceae1` |
| quant-glove | `20261130T045627Z-formal` | complete | `benchmarks/configs/quant-glove-seed-3.toml` | 008-v5 | `61ceae1` |
| quant-glove | `20261130T051857Z-formal` | complete | `benchmarks/configs/quant-glove-seed-4.toml` | 008-v5 | `61ceae1` |
| quant-glove | `20261130T053133Z-formal` | complete | `benchmarks/configs/quant-glove-seed-5.toml` | 008-v5 | `61ceae1` |
| quant-text | `20261130T054403Z-formal` | complete | `benchmarks/configs/quant-text-seed-1.toml` | 008-v5 | `61ceae1` |
| quant-text | `20261130T060832Z-formal` | complete | `benchmarks/configs/quant-text-seed-2.toml` | 008-v5 | `61ceae1` |
| quant-text | `20261130T062630Z-formal` | complete | `benchmarks/configs/quant-text-seed-3.toml` | 008-v5 | `61ceae1` |
| quant-text | `20261130T064427Z-formal` | complete | `benchmarks/configs/quant-text-seed-4.toml` | 008-v5 | `61ceae1` |
| quant-text | `20261130T065715Z-formal` | complete | `benchmarks/configs/quant-text-seed-5.toml` | 008-v5 | `61ceae1` |

- Advanced C 的報告另外以 Core 的 4 個 run 作為 C6、C7 的對照：`20261129T164250Z-formal`、`20261129T174135Z-formal`（GloVe）、`20261129T222531Z-formal`、`20261129T235809Z-formal`（文字）。
- 所有正式 run 都在同一台機器上（`run.json`：Apple M4 Pro、macOS 27.2.1、高效能電力模式 `powermode 2`、Apple 原廠 140W USB-C 變壓器，decision 018、019）。比較用的 baseline 版本 pin 為 hnswlib 0.8.0、faiss-cpu 1.15.1（decision [007](decisions/007-third-party-adapters.md) §9）。

## 2. 讀法（Glossary）

- **Recall@10**：id-based，主要指標（003、010 §1）。讀值取跨 seed 的 median；不內插、不外推；frontier 讀值是 median Recall@10 ≥ 目標的點中 QPS 最高者（P50、P95、記憶體各自取最佳的點，所以 `@` 後的參數可能不同）。
- **`median [min, max]（N builds）`**：跨 seed 的 median 與範圍；frontier 表在只有一個 build 時不列範圍。
- **index memory**：`phys_footprint` 的增量（decision 014），是主要記憶體指標；Advanced C 稱為 M_014。
- **hygiene 標記**（被標記的點或 build 不進主要讀值，另列「包含被標記點」的讀值，010 §2、§3）：
  - `load`：量測點或 build 結束時，1 分鐘 load average 超過 4.0。
  - `background`：子 process 執行期間，runner 的背景取樣看到其他 process 的持續高 CPU（同一 pid 整段平均 ≥ 50%、同一 command 合計 ≥ 100%，或同一 pid 連續 4 個區間 ≥ 50%；decision 014 補記）。標記只說明「有不屬於本次 run 的負載」，不說明那是什麼工作。
- **Gate 的判讀代碼**（015 §1；Advanced C 的 quantization frontier 沿用同一套規則，019 §6）：
  - `gap`：QPS 範圍分開、hnswlib 較快，而且每個附上的 variance 格點的 seed 範圍都分開；`rust_faster`：方向相反。Advanced C（019 §6）的對應代碼為 `sq8_faster` / `fp32_faster`；`within_quantization`、`uncertain`、`undetermined` 沿用相同代碼。
  - `within_quantization`：兩者的 QPS 範圍重疊，在 **ef 梯子的量化**之內無法區分。這裡的 quantization 指 ef 只量了離散的幾個值，與 Advanced C 的 vector quantization（SQ8）無關。
  - `uncertain`：QPS 範圍分開，但某個 variance 格點的 seed 範圍沒有分開（或資料不足）。
  - `undetermined`：任一方沒有達到目標。
  - 015 明定：`within_quantization`、`uncertain`、`undetermined` 都**不**代表「很接近 hnswlib」。
- **QPS 範圍**（015 §1）：下界是 frontier 讀值；上界是各 (M, efC) 格點第一次達標的 ef 的**前一個** ef 的 QPS（取最大）。
- **Advanced C 的符號**（019 §2）：R = `rust-hnsw`（Core，錨點）、F = `rust-hnsw-fp32g`（FP32，新的搜尋路徑）、S = `rust-hnsw-sq8`（SQ8，與 F 同一張圖）、P = `faiss-hnsw`、Q = `faiss-hnsw-sq8`。e\* 是判定用的 ef（GloVe 304、文字 48）。ρ_eval = ρ_QPS × D_S / D_F，即 S 與 F 每秒完成的距離評估數之比。**乾淨配對**：F 與 S 的子 process、build 與該點都沒有 hygiene 標記。L_total = R_F − R_S、L_trav = T_F − T_S（走訪造成）、L_rank = T_S − R_S（排序造成）、δ_F = T_F − R_F。

## 3. Core：glove-100-angular（d = 100）

來源：`results/reports/glove-100-angular/report.md`（協定 008-v5；run 見 §1.1）。主要 n = 100,000。

### 3.1 Frontier（n = 100,000）

每列照抄報告的 frontier 表；省略輔助的 index RSS 欄。QPS 為每秒查詢數，P50 / P95 為單一查詢 latency。

<!-- check:core-frontier:glove-100-angular -->
| 實作 Implementation | 目標 Target | QPS | P50 (µs) | P95 (µs) | index memory，phys_footprint (MiB) | 排除標記點是否改變讀值 |
| --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 0.90 | 11070 [10997, 11078]（5 builds） @ M=48, efC=200, ef=64 | 97.0 [96.4, 97.9]（5 builds） @ M=48, efC=200, ef=64 | 118.9 [117.6, 119.5]（5 builds） @ M=48, efC=200, ef=64 | 53.7 @ M=8, efC=200, ef=512 | 否 |
| faiss-hnsw | 0.95 | 6390 @ M=32, efC=200, ef=128 | 165.0 @ M=32, efC=200, ef=128 | 194.6 @ M=32, efC=200, ef=128 | 58.4 @ M=16, efC=100, ef=384 | 否 |
| faiss-hnsw | 0.99 | 2087 @ M=32, efC=200, ef=384 | 499.5 @ M=32, efC=200, ef=384 | 571.7 @ M=32, efC=200, ef=384 | 71.8 @ M=32, efC=200, ef=384 | 否 |
| hnswlib | 0.90 | 7155 @ M=16, efC=400, ef=128 | 147.3 @ M=16, efC=400, ef=128 | 180.0 @ M=16, efC=400, ef=128 | 62.8 @ M=8, efC=200, ef=384 | 否 |
| hnswlib | 0.95 | 3859 @ M=16, efC=400, ef=256 | 264.6 @ M=16, efC=400, ef=256 | 321.1 @ M=16, efC=400, ef=256 | 62.8 @ M=8, efC=200, ef=1024 | 否 |
| hnswlib | 0.99 | 1630 @ M=32, efC=200, ef=384 | 637.0 @ M=32, efC=200, ef=384 | 780.2 @ M=32, efC=200, ef=384 | 80.6 @ M=32, efC=200, ef=384 | 否 |
| rust-hnsw | 0.90 | 5578 [5543, 5613]（5 builds） @ M=48, efC=200, ef=64 | 181.4 [181.1, 183.4]（5 builds） @ M=48, efC=200, ef=64 | 217.4 @ M=16, efC=400, ef=128 | 92.4 @ M=8, efC=200, ef=384 | 否 |
| rust-hnsw | 0.95 | 3048 [3034, 3084]（5 builds） @ M=48, efC=200, ef=128 | 341.5 [337.5, 345.5]（5 builds） @ M=48, efC=200, ef=128 | 405.1 [397.4, 410.0]（5 builds） @ M=48, efC=200, ef=128 | 92.4 @ M=8, efC=200, ef=1024 | 否 |
| rust-hnsw | 0.99 | 1301 @ M=32, efC=200, ef=384 | 796.6 @ M=32, efC=200, ef=384 | 910.6 @ M=32, efC=200, ef=384 | 117.1 @ M=32, efC=200, ef=384 | 否 |

包含被標記點的讀值（只列出與主要讀值不同者，010 §3；n = 100,000）：

<!-- check:core-frontier-flagged:glove-100-angular -->
（無：n = 100,000 沒有任何讀值因排除被標記點而改變。）

### 3.2 Frontier QPS 點的 Recall@10 與 Recall@1

取自報告的 seed variance 表（原始插入順序），對應上表 QPS 讀值的 (M, efC, ef)；recall 不受 hygiene 標記影響。

<!-- check:core-recall:glove-100-angular -->
| 實作 | 目標 | M | efC | ef | builds | Recall@10 | Recall@1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 0.90 | 48 | 200 | 64 | 5 | 0.9124 [0.9120, 0.9131] | 0.9465 [0.9447, 0.9477] |
| faiss-hnsw | 0.95 | 32 | 200 | 128 | 1 | 0.9505 [0.9505, 0.9505] | 0.9736 [0.9736, 0.9736] |
| faiss-hnsw | 0.99 | 32 | 200 | 384 | 1 | 0.9922 [0.9922, 0.9922] | 0.9970 [0.9970, 0.9970] |
| hnswlib | 0.90 | 16 | 400 | 128 | 1 | 0.9001 [0.9001, 0.9001] | 0.9316 [0.9316, 0.9316] |
| hnswlib | 0.95 | 16 | 400 | 256 | 1 | 0.9502 [0.9502, 0.9502] | 0.9700 [0.9700, 0.9700] |
| hnswlib | 0.99 | 32 | 200 | 384 | 1 | 0.9921 [0.9921, 0.9921] | 0.9958 [0.9958, 0.9958] |
| rust-hnsw | 0.90 | 48 | 200 | 64 | 5 | 0.9126 [0.9121, 0.9128] | 0.9472 [0.9467, 0.9481] |
| rust-hnsw | 0.95 | 48 | 200 | 128 | 5 | 0.9624 [0.9622, 0.9626] | 0.9828 [0.9824, 0.9832] |
| rust-hnsw | 0.99 | 32 | 200 | 384 | 1 | 0.9921 [0.9921, 0.9921] | 0.9958 [0.9958, 0.9958] |

### 3.3 QPS 比值（相對 rust-hnsw；兩者都達到目標才計算）

<!-- check:core-ratios:glove-100-angular -->
| n | 目標 | faiss-hnsw ÷ rust-hnsw | hnswlib ÷ rust-hnsw |
| --- | --- | --- | --- |
| 100000 | 0.90 | 1.98 | 1.28 |
| 100000 | 0.95 | 2.10 | 1.27 |
| 100000 | 0.99 | 1.60 | 1.25 |
| 300000 | 0.90 | 1.46 | 1.30 |
| 300000 | 0.95 | 1.34 | 1.33 |
| 300000 | 0.99 | — | — |
| 1183514 | 0.90 | 1.30 | 1.28 |
| 1183514 | 0.95 | 1.10 | 1.31 |
| 1183514 | 0.99 | — | — |

### 3.4 Gate 讀值（decision 015；n = 100,000）

照抄報告的 Gate 表。「主要」= 015 登記的主要目標 0.95；0.90、0.99 只作輔助。報告把這張表標為建議判讀；是否進 Advanced 由專案作者決定（015 §1）。

<!-- check:core-gate:glove-100-angular -->
| 目標 | 主要 | rust-hnsw QPS 範圍 | hnswlib QPS 範圍 | variance 格點的 seed 範圍 | 判讀 | 包含被標記 build 的判讀 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.90 | — | [5578, 7135] | [7155, 9113] | (16, 200)：hnswlib ef 152 6147（5 builds） vs rust-hnsw ef 128 5475（5 builds） → 分開；(48, 200)：hnswlib ef 64 6332（5 builds） vs rust-hnsw ef 48 7182（5 builds） → 未分開 | `uncertain`：不確定（seed 範圍未分開或資料不足） | 相同 |
| 0.95 | 是 | [3048, 3879] | [3859, 4990] | — | `within_quantization`：在 ef 梯子的量化範圍內，無法區分 | 相同 |
| 0.99 | — | [1301, 1958] | [1630, 2721] | — | `within_quantization`：在 ef 梯子的量化範圍內，無法區分 | 相同 |

### 3.5 seed variance：主要結論附上的 seed 範圍（013 §3）

n = 100,000，各實作在自己的最小達標 ef；排除被標記的 build；`median [min, max]`。完整的 seed variance 表（每個 ef）在報告中。

<!-- check:core-seed-ranges:glove-100-angular -->
| 目標 | (M, efC) | 實作 | ef | builds | Recall@10 | QPS | P50 (µs) | P95 (µs) | 與讀值同一 recall 區間 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.90 | (16, 200) | faiss-hnsw | 128 | 5 | 0.9028 [0.9003, 0.9030] | 9576 [8542, 9598] | 109.5 [108.6, 129.6] | 131.7 [130.8, 183.7] | 是 |
| 0.90 | (16, 200) | hnswlib | 152 | 5 | 0.9114 [0.9114, 0.9118] | 6209 [6147, 6248] | 165.5 [165.2, 166.2] | 202.9 [202.7, 203.5] | 是 |
| 0.90 | (16, 200) | rust-hnsw | 152 | 5 | 0.9117 [0.9114, 0.9122] | 4666 [4603, 4689] | 215.6 [215.0, 222.2] | 260.7 [259.7, 274.8] | 是 |
| 0.90 | (48, 200) | faiss-hnsw | 64 | 5 | 0.9124 [0.9120, 0.9131] | 11070 [10997, 11078] | 97.0 [96.4, 97.9] | 118.9 [117.6, 119.5] | 是 |
| 0.90 | (48, 200) | hnswlib | 64 | 5 | 0.9127 [0.9123, 0.9128] | 6432 [6332, 6461] | 162.1 [160.7, 163.6] | 205.7 [203.6, 208.8] | 是 |
| 0.90 | (48, 200) | rust-hnsw | 64 | 5 | 0.9126 [0.9121, 0.9128] | 5578 [5543, 5613] | 181.4 [181.1, 183.4] | 235.8 [233.6, 238.2] | 是 |
| 0.95 | (16, 200) | faiss-hnsw | 304 | 5 | 0.9584 [0.9576, 0.9588] | 3882 [3152, 3896] | 268.7 [266.7, 332.0] | 314.3 [311.8, 438.5] | 是 |
| 0.95 | (16, 200) | hnswlib | 304 | 5 | 0.9567 [0.9567, 0.9568] | 3351 [3315, 3382] | 305.9 [302.8, 311.0] | 373.3 [370.3, 379.7] | 是 |
| 0.95 | (16, 200) | rust-hnsw | 304 | 5 | 0.9567 [0.9565, 0.9570] | 2488 [2479, 2493] | 410.4 [409.9, 412.1] | 469.5 [469.0, 471.3] | 是 |
| 0.95 | (48, 200) | faiss-hnsw | 128 | 5 | 0.9620 [0.9619, 0.9628] | 5720 [5691, 5768] | 185.5 [184.7, 186.2] | 220.2 [219.0, 221.3] | 是 |
| 0.95 | (48, 200) | hnswlib | 128 | 5 | 0.9624 [0.9623, 0.9625] | 3570 [3536, 3576] | 293.6 [292.3, 296.1] | 365.8 [364.3, 368.5] | 是 |
| 0.95 | (48, 200) | rust-hnsw | 128 | 5 | 0.9624 [0.9622, 0.9626] | 3048 [3034, 3084] | 341.5 [337.5, 345.5] | 405.1 [397.4, 410.0] | 是 |
| 0.99 | (48, 200) | faiss-hnsw | 384 | 5 | 0.9951 [0.9950, 0.9954] | 1900 [1885, 1920] | 549.5 [543.8, 555.7] | 629.9 [624.0, 636.1] | 是 |
| 0.99 | (48, 200) | hnswlib | 384 | 5 | 0.9952 [0.9951, 0.9952] | 1370 [1367, 1386] | 762.5 [756.0, 768.0] | 938.1 [930.2, 942.1] | 是 |
| 0.99 | (48, 200) | rust-hnsw | 384 | 5 | 0.9952 [0.9951, 0.9952] | 1093 [1085, 1111] | 933.8 [921.1, 937.3] | 1134.2 [1116.0, 1139.4] | 是 |

包含被標記 build 的 seed 範圍（只列出與上表不同者）：

<!-- check:core-seed-ranges-flagged:glove-100-angular -->
（無：所有 variance 格點的原始順序 build 都沒有標記。）

### 3.6 insertion order variance（(16, 200)、seed 1）

原始順序加 shuffles 101–105，共 6 個 build 的 Recall@10 `median [min, max]`（省略報告中的 QPS 欄）。FAISS 的實際插入順序不是 row 順序（007 §5）：打亂 row 只改變 id 與 level 的對應，意義與另外兩者不同，不並列比較。

<!-- check:core-order:glove-100-angular -->
| ef | rust-hnsw Recall@10 | hnswlib Recall@10 | faiss-hnsw Recall@10（不並列比較） |
| --- | --- | --- | --- |
| 64 | 0.8289 [0.8276, 0.8302] | 0.8291 [0.8281, 0.8294] | 0.8351 [0.8340, 0.8358] |
| 96 | 0.8712 [0.8698, 0.8725] | 0.8711 [0.8695, 0.8716] | 0.8767 [0.8750, 0.8778] |
| 128 | 0.8973 [0.8966, 0.8980] | 0.8971 [0.8966, 0.8977] | 0.9021 [0.9006, 0.9034] |
| 152 | 0.9117 [0.9107, 0.9121] | 0.9113 [0.9101, 0.9121] | 0.9158 [0.9146, 0.9169] |
| 192 | 0.9284 [0.9282, 0.9300] | 0.9284 [0.9279, 0.9299] | 0.9325 [0.9317, 0.9333] |
| 256 | 0.9468 [0.9463, 0.9476] | 0.9469 [0.9462, 0.9476] | 0.9496 [0.9490, 0.9505] |
| 304 | 0.9563 [0.9557, 0.9570] | 0.9563 [0.9556, 0.9569] | 0.9584 [0.9579, 0.9589] |
| 384 | 0.9676 [0.9668, 0.9683] | 0.9678 [0.9667, 0.9684] | 0.9683 [0.9677, 0.9689] |

### 3.7 recall 隨 efSearch（010 §6）

<!-- check:core-recall-vs-ef:glove-100-angular -->
報告的表共 24 列（3 個實作 × 8 個 (n, M, efC)），**每一列都是「系統性惡化：否」、最大相鄰下降 0.0000**。(n, M, efC)：(100000, 8, 200)、(100000, 16, 100)、(100000, 16, 200)、(100000, 16, 400)、(100000, 32, 200)、(100000, 48, 200)、(300000, 16, 200)、(1183514, 16, 200)。

### 3.8 scaling：(M, efC) = (16, 200)

每個 build 計一次、排除被標記的 build。三者建出的 graph 不等價，同 (M, efC) 的 build time 只作描述，不能直接對照（007）。完整的 scaling 表（每個 (M, efC)）在報告中。

<!-- check:core-scaling:glove-100-angular -->
| 實作 | n | build (s) | peak RSS (MiB) | index memory，phys_footprint (MiB) | builds | 被標記的 build |
| --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 100000 | 13.390 [13.358, 13.526] | 159.1 [158.7, 159.6] | 59.2 [58.9, 59.9] | 5 | 0 |
| faiss-hnsw | 300000 | 63.664 [63.664, 63.664] | 358.8 [358.8, 358.8] | 159.3 [159.3, 159.3] | 1 | 0 |
| faiss-hnsw | 1183514 | 349.816 [349.816, 349.816] | 1213.7 [1213.7, 1213.7] | 657.1 [657.1, 657.1] | 1 | 0 |
| hnswlib | 100000 | 20.104 [20.027, 20.146] | 157.6 [156.9, 157.9] | 68.5 [68.1, 69.0] | 5 | 0 |
| hnswlib | 300000 | 86.496 [86.496, 86.496] | 368.1 [368.1, 368.1] | 190.5 [190.5, 190.5] | 1 | 0 |
| hnswlib | 1183514 | 448.999 [448.999, 448.999] | 1297.0 [1297.0, 1297.0] | 786.8 [786.8, 786.8] | 1 | 0 |
| rust-hnsw | 100000 | 25.875 [25.749, 34.662] | 186.1 [185.7, 187.4] | 102.5 [102.2, 103.0] | 5 | 0 |
| rust-hnsw | 300000 | 108.852 [108.852, 108.852] | 465.6 [465.6, 465.6] | 186.5 [186.5, 186.5] | 1 | 0 |
| rust-hnsw | 1183514 | 558.768 [558.768, 558.768] | 1723.6 [1723.6, 1723.6] | 778.5 [778.5, 778.5] | 1 | 0 |

### 3.9 其他 n 與被標記的點

n = 300,000 與 1,183,514 各有 seed 1、(16, 200) 的一個 build，三個實作都沒有 hygiene 標記，全部具有主要讀值（0.99 在這兩個 n 都超過本批設定的最大 ef，記為「未達到」）：

<!-- check:core-other-n:glove-100-angular -->
| 實作 | n | 目標 | 主要讀值 QPS | 排除標記點是否改變讀值 | 包含被標記點的 QPS |
| --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 300000 | 0.90 | 2953 @ M=16, efC=200, ef=256 | 否 | （與主要讀值相同） |
| faiss-hnsw | 300000 | 0.95 | 1426 @ M=16, efC=200, ef=512 | 否 | （與主要讀值相同） |
| faiss-hnsw | 300000 | 0.99 | 未達到 | 否 | （與主要讀值相同） |
| faiss-hnsw | 1183514 | 0.90 | 1546 @ M=16, efC=200, ef=384 | 否 | （與主要讀值相同） |
| faiss-hnsw | 1183514 | 0.95 | 533 @ M=16, efC=200, ef=1024 | 否 | （與主要讀值相同） |
| faiss-hnsw | 1183514 | 0.99 | 未達到 | 否 | （與主要讀值相同） |
| hnswlib | 300000 | 0.90 | 2623 @ M=16, efC=200, ef=256 | 否 | （與主要讀值相同） |
| hnswlib | 300000 | 0.95 | 1411 @ M=16, efC=200, ef=512 | 否 | （與主要讀值相同） |
| hnswlib | 300000 | 0.99 | 未達到 | 否 | （與主要讀值相同） |
| hnswlib | 1183514 | 0.90 | 1527 @ M=16, efC=200, ef=384 | 否 | （與主要讀值相同） |
| hnswlib | 1183514 | 0.95 | 635 @ M=16, efC=200, ef=1024 | 否 | （與主要讀值相同） |
| hnswlib | 1183514 | 0.99 | 未達到 | 否 | （與主要讀值相同） |
| rust-hnsw | 300000 | 0.90 | 2020 @ M=16, efC=200, ef=256 | 否 | （與主要讀值相同） |
| rust-hnsw | 300000 | 0.95 | 1061 @ M=16, efC=200, ef=512 | 否 | （與主要讀值相同） |
| rust-hnsw | 300000 | 0.99 | 未達到 | 否 | （與主要讀值相同） |
| rust-hnsw | 1183514 | 0.90 | 1191 @ M=16, efC=200, ef=384 | 否 | （與主要讀值相同） |
| rust-hnsw | 1183514 | 0.95 | 485 @ M=16, efC=200, ef=1024 | 否 | （與主要讀值相同） |
| rust-hnsw | 1183514 | 0.99 | 未達到 | 否 | （與主要讀值相同） |

被標記的點共 8 個（只出現在 insertion order variance 的打亂順序 build，不影響任何原始順序的 frontier 或 seed 範圍讀值；這些負載都是沒有取 lock 的其他工作，紀錄只證明它們不屬於本次 run），依 build 整理如下：

<!-- check:core-flagged:glove-100-angular -->
| 實作 | n | (M, efC) | seed | shuffle | 被標記的 ef 與標記 |
| --- | --- | --- | --- | --- | --- |
| rust-hnsw | 100000 | (16, 200) | 1 | 101 | ef 64、96、128、152、192、256、384：`background`；ef 304：`background`, `load` |

### 3.10 被排除的 run

<!-- check:core-excluded:glove-100-angular -->
（無：全部 formal config 一次完成，沒有 aborted、invalid 或作廢的 run。）

## 4. Core：simplewiki-embeddinggemma2-100k（d = 768）

來源：`results/reports/simplewiki-embeddinggemma2-100k/report.md`（協定 008-v5；run 見 §1.1）。主要 n = 100,000。

### 4.1 Frontier（n = 100,000）

每列照抄報告的 frontier 表；省略輔助的 index RSS 欄。QPS 為每秒查詢數，P50 / P95 為單一查詢 latency。

<!-- check:core-frontier:simplewiki-embeddinggemma2-100k -->
| 實作 Implementation | 目標 Target | QPS | P50 (µs) | P95 (µs) | index memory，phys_footprint (MiB) | 排除標記點是否改變讀值 |
| --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 0.90 | 10347 @ M=8, efC=200, ef=48 | 98.3 @ M=8, efC=200, ef=48 | 128.9 @ M=8, efC=200, ef=48 | 307.2 @ M=8, efC=200, ef=48 | 否 |
| faiss-hnsw | 0.95 | 6849 @ M=16, efC=100, ef=48 | 152.3 @ M=16, efC=100, ef=48 | 184.0 @ M=16, efC=100, ef=48 | 307.2 @ M=8, efC=200, ef=96 | 否 |
| faiss-hnsw | 0.99 | 2705 [2697, 2707]（5 builds） @ M=16, efC=200, ef=128 | 378.4 [378.3, 379.8]（5 builds） @ M=16, efC=200, ef=128 | 434.8 [434.2, 435.4]（5 builds） @ M=16, efC=200, ef=128 | 307.2 @ M=8, efC=200, ef=384 | 否 |
| hnswlib | 0.90 | 3536 @ M=8, efC=200, ef=64 | 282.4 @ M=8, efC=200, ef=64 | 358.5 @ M=8, efC=200, ef=64 | 318.0 @ M=8, efC=200, ef=64 | 否 |
| hnswlib | 0.95 | 2559 @ M=16, efC=100, ef=48 | 398.0 @ M=16, efC=100, ef=48 | 487.2 @ M=16, efC=100, ef=48 | 318.0 @ M=8, efC=200, ef=128 | 否 |
| hnswlib | 0.99 | 848 @ M=32, efC=200, ef=96 | 1199.2 @ M=32, efC=200, ef=96 | 1461.0 @ M=32, efC=200, ef=96 | 318.0 @ M=8, efC=200, ef=384 | 否 |
| rust-hnsw | 0.90 | 3226 @ M=16, efC=100, ef=32 | 308.1 @ M=16, efC=100, ef=32 | 394.2 @ M=8, efC=200, ef=64 | 309.9 @ M=8, efC=200, ef=64 | 否 |
| rust-hnsw | 0.95 | 2406 @ M=16, efC=100, ef=48 | 419.4 @ M=16, efC=100, ef=48 | 516.0 @ M=16, efC=100, ef=48 | 309.9 @ M=8, efC=200, ef=128 | 否 |
| rust-hnsw | 0.99 | 940 @ M=48, efC=200, ef=64 | 1075.0 @ M=48, efC=200, ef=64 | 1348.0 @ M=48, efC=200, ef=64 | 309.9 @ M=8, efC=200, ef=384 | 否 |

包含被標記點的讀值（只列出與主要讀值不同者，010 §3；n = 100,000）：

<!-- check:core-frontier-flagged:simplewiki-embeddinggemma2-100k -->
（無：n = 100,000 沒有任何讀值因排除被標記點而改變。）

### 4.2 Frontier QPS 點的 Recall@10 與 Recall@1

取自報告的 seed variance 表（原始插入順序），對應上表 QPS 讀值的 (M, efC, ef)；recall 不受 hygiene 標記影響。

<!-- check:core-recall:simplewiki-embeddinggemma2-100k -->
| 實作 | 目標 | M | efC | ef | builds | Recall@10 | Recall@1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 0.90 | 8 | 200 | 48 | 1 | 0.9057 [0.9057, 0.9057] | 0.9335 [0.9335, 0.9335] |
| faiss-hnsw | 0.95 | 16 | 100 | 48 | 1 | 0.9552 [0.9552, 0.9552] | 0.9740 [0.9740, 0.9740] |
| faiss-hnsw | 0.99 | 16 | 200 | 128 | 5 | 0.9906 [0.9900, 0.9909] | 0.9965 [0.9950, 0.9970] |
| hnswlib | 0.90 | 8 | 200 | 64 | 1 | 0.9225 [0.9225, 0.9225] | 0.9525 [0.9525, 0.9525] |
| hnswlib | 0.95 | 16 | 100 | 48 | 1 | 0.9519 [0.9519, 0.9519] | 0.9710 [0.9710, 0.9710] |
| hnswlib | 0.99 | 32 | 200 | 96 | 1 | 0.9932 [0.9932, 0.9932] | 0.9960 [0.9960, 0.9960] |
| rust-hnsw | 0.90 | 16 | 100 | 32 | 1 | 0.9221 [0.9221, 0.9221] | 0.9520 [0.9520, 0.9520] |
| rust-hnsw | 0.95 | 16 | 100 | 48 | 1 | 0.9516 [0.9516, 0.9516] | 0.9710 [0.9710, 0.9710] |
| rust-hnsw | 0.99 | 48 | 200 | 64 | 1 | 0.9902 [0.9902, 0.9902] | 0.9935 [0.9935, 0.9935] |

### 4.3 QPS 比值（相對 rust-hnsw；兩者都達到目標才計算）

<!-- check:core-ratios:simplewiki-embeddinggemma2-100k -->
| n | 目標 | faiss-hnsw ÷ rust-hnsw | hnswlib ÷ rust-hnsw |
| --- | --- | --- | --- |
| 10000 | 0.90 | 4.67 | 1.02 |
| 10000 | 0.95 | 4.40 | 1.03 |
| 10000 | 0.99 | 4.12 | 1.04 |
| 30000 | 0.90 | 3.07 | 1.06 |
| 30000 | 0.95 | 2.90 | 1.05 |
| 30000 | 0.99 | 3.50 | 1.06 |
| 100000 | 0.90 | 3.21 | 1.10 |
| 100000 | 0.95 | 2.85 | 1.06 |
| 100000 | 0.99 | 2.88 | 0.90 |

### 4.4 Gate 讀值（decision 015；n = 100,000）

照抄報告的 Gate 表。「主要」= 015 登記的主要目標 0.95；0.90、0.99 只作輔助。報告把這張表標為建議判讀；是否進 Advanced 由專案作者決定（015 §1）。

<!-- check:core-gate:simplewiki-embeddinggemma2-100k -->
| 目標 | 主要 | rust-hnsw QPS 範圍 | hnswlib QPS 範圍 | variance 格點的 seed 範圍 | 判讀 | 包含被標記 build 的判讀 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.90 | — | [3226, 3942] | [3536, 4337] | — | `within_quantization`：在 ef 梯子的量化範圍內，無法區分 | 相同 |
| 0.95 | 是 | [2406, 3226] | [2559, 3425] | — | `within_quantization`：在 ef 梯子的量化範圍內，無法區分 | 相同 |
| 0.99 | — | [940, 1177] | [848, 1178] | — | `within_quantization`：在 ef 梯子的量化範圍內，無法區分 | 相同 |

### 4.5 seed variance：主要結論附上的 seed 範圍（013 §3）

n = 100,000，各實作在自己的最小達標 ef；排除被標記的 build；`median [min, max]`。完整的 seed variance 表（每個 ef）在報告中。

<!-- check:core-seed-ranges:simplewiki-embeddinggemma2-100k -->
| 目標 | (M, efC) | 實作 | ef | builds | Recall@10 | QPS | P50 (µs) | P95 (µs) | 與讀值同一 recall 區間 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.90 | (16, 200) | faiss-hnsw | 32 | 5 | 0.9273 [0.9245, 0.9304] | 8745 [8668, 8773] | 117.4 [117.2, 117.9] | 145.0 [143.5, 147.2] | 是 |
| 0.90 | (16, 200) | hnswlib | 32 | 5 | 0.9244 [0.9236, 0.9254] | 3299 [3285, 3307] | 303.3 [302.3, 304.1] | 379.5 [378.0, 385.0] | 是 |
| 0.90 | (16, 200) | rust-hnsw | 32 | 5 | 0.9244 [0.9235, 0.9255] | 3126 [3105, 3127] | 318.9 [316.9, 319.5] | 401.5 [397.5, 408.2] | 是 |
| 0.95 | (16, 200) | faiss-hnsw | 48 | 5 | 0.9581 [0.9540, 0.9583] | 6314 [6268, 6320] | 162.5 [162.1, 162.9] | 191.0 [190.5, 191.8] | 是 |
| 0.95 | (16, 200) | hnswlib | 48 | 5 | 0.9538 [0.9528, 0.9546] | 2461 [2452, 2461] | 410.5 [409.6, 411.2] | 497.6 [495.3, 498.5] | 是 |
| 0.95 | (16, 200) | rust-hnsw | 48 | 5 | 0.9538 [0.9537, 0.9548] | 2315 [2304, 2319] | 435.8 [434.9, 437.5] | 526.2 [522.6, 529.4] | 是 |
| 0.99 | (16, 200) | faiss-hnsw | 128 | 5 | 0.9906 [0.9900, 0.9909] | 2705 [2697, 2707] | 378.4 [378.3, 379.8] | 434.8 [434.2, 435.4] | 是 |
| 0.99 | (16, 200) | hnswlib | 192 | 5 | 0.9929 [0.9929, 0.9930] | 802 [802, 802] | 1265.6 [1263.6, 1266.8] | 1525.4 [1523.9, 1528.0] | 是 |
| 0.99 | (16, 200) | rust-hnsw | 192 | 5 | 0.9930 [0.9929, 0.9930] | 750 [750, 751] | 1347.8 [1346.8, 1348.6] | 1626.9 [1620.0, 1627.8] | 是 |

包含被標記 build 的 seed 範圍（只列出與上表不同者）：

<!-- check:core-seed-ranges-flagged:simplewiki-embeddinggemma2-100k -->
（無：所有 variance 格點的原始順序 build 都沒有標記。）

### 4.6 insertion order variance（(16, 200)、seed 1）

原始順序加 shuffles 101–105，共 6 個 build 的 Recall@10 `median [min, max]`（省略報告中的 QPS 欄）。FAISS 的實際插入順序不是 row 順序（007 §5）：打亂 row 只改變 id 與 level 的對應，意義與另外兩者不同，不並列比較。

<!-- check:core-order:simplewiki-embeddinggemma2-100k -->
| ef | rust-hnsw Recall@10 | hnswlib Recall@10 | faiss-hnsw Recall@10（不並列比較） |
| --- | --- | --- | --- |
| 24 | 0.8960 [0.8917, 0.8983] | 0.8956 [0.8910, 0.8988] | 0.9002 [0.8985, 0.9029] |
| 32 | 0.9239 [0.9214, 0.9244] | 0.9233 [0.9215, 0.9251] | 0.9277 [0.9263, 0.9287] |
| 48 | 0.9534 [0.9503, 0.9548] | 0.9527 [0.9502, 0.9543] | 0.9568 [0.9549, 0.9577] |
| 64 | 0.9668 [0.9643, 0.9683] | 0.9673 [0.9647, 0.9676] | 0.9701 [0.9694, 0.9710] |
| 96 | 0.9817 [0.9809, 0.9827] | 0.9816 [0.9810, 0.9821] | 0.9839 [0.9834, 0.9842] |
| 128 | 0.9875 [0.9871, 0.9883] | 0.9872 [0.9866, 0.9882] | 0.9902 [0.9892, 0.9906] |
| 192 | 0.9934 [0.9930, 0.9941] | 0.9935 [0.9930, 0.9940] | 0.9954 [0.9941, 0.9956] |
| 256 | 0.9959 [0.9955, 0.9964] | 0.9959 [0.9957, 0.9964] | 0.9970 [0.9967, 0.9976] |
| 384 | 0.9981 [0.9979, 0.9982] | 0.9981 [0.9978, 0.9983] | 0.9987 [0.9983, 0.9990] |
| 512 | 0.9989 [0.9988, 0.9991] | 0.9989 [0.9987, 0.9991] | 0.9992 [0.9991, 0.9994] |

### 4.7 recall 隨 efSearch（010 §6）

<!-- check:core-recall-vs-ef:simplewiki-embeddinggemma2-100k -->
報告的表共 24 列（3 個實作 × 8 個 (n, M, efC)），**每一列都是「系統性惡化：否」、最大相鄰下降 0.0000**。(n, M, efC)：(10000, 16, 200)、(30000, 16, 200)、(100000, 8, 200)、(100000, 16, 100)、(100000, 16, 200)、(100000, 16, 400)、(100000, 32, 200)、(100000, 48, 200)。

### 4.8 scaling：(M, efC) = (16, 200)

每個 build 計一次、排除被標記的 build。三者建出的 graph 不等價，同 (M, efC) 的 build time 只作描述，不能直接對照（007）。完整的 scaling 表（每個 (M, efC)）在報告中。

<!-- check:core-scaling:simplewiki-embeddinggemma2-100k -->
| 實作 | n | build (s) | peak RSS (MiB) | index memory，phys_footprint (MiB) | builds | 被標記的 build |
| --- | --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 10000 | 2.182 [2.182, 2.182] | 121.1 [121.1, 121.1] | 31.4 [31.4, 31.4] | 1 | 0 |
| faiss-hnsw | 30000 | 11.912 [11.912, 11.912] | 243.9 [243.9, 243.9] | 96.4 [96.4, 96.4] | 1 | 0 |
| faiss-hnsw | 100000 | 56.375 [56.147, 56.569] | 670.3 [670.1, 670.5] | 314.3 [314.1, 316.2] | 5 | 0 |
| hnswlib | 10000 | 8.941 [8.941, 8.941] | 115.3 [115.3, 115.3] | 37.3 [37.3, 37.3] | 1 | 0 |
| hnswlib | 30000 | 36.044 [36.044, 36.044] | 238.6 [238.6, 238.6] | 102.0 [102.0, 102.0] | 1 | 0 |
| hnswlib | 100000 | 146.706 [146.542, 146.861] | 668.5 [668.0, 668.5] | 323.7 [323.5, 323.8] | 5 | 0 |
| rust-hnsw | 10000 | 9.339 [9.339, 9.339] | 136.6 [136.6, 136.6] | 62.6 [62.6, 62.6] | 1 | 0 |
| rust-hnsw | 30000 | 37.472 [37.472, 37.472] | 318.6 [318.6, 318.6] | 97.9 [97.9, 97.9] | 1 | 0 |
| rust-hnsw | 100000 | 153.098 [153.049, 153.256] | 951.7 [950.9, 952.0] | 319.3 [318.9, 320.2] | 5 | 0 |

### 4.9 其他 n 與被標記的點

文字資料集的每個格點都有主要讀值。n = 10,000 與 30,000 只有 seed 1、(16, 200)，frontier 讀值如下（沒有被標記的點）：

<!-- check:core-other-n:simplewiki-embeddinggemma2-100k -->
| 實作 | n | 目標 | 主要讀值 QPS | 排除標記點是否改變讀值 | 包含被標記點的 QPS |
| --- | --- | --- | --- | --- | --- |
| faiss-hnsw | 10000 | 0.90 | 25413 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| faiss-hnsw | 10000 | 0.95 | 14345 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| faiss-hnsw | 10000 | 0.99 | 7855 @ M=16, efC=200, ef=96 | 否 | （與主要讀值相同） |
| faiss-hnsw | 30000 | 0.90 | 13309 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| faiss-hnsw | 30000 | 0.95 | 7630 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| faiss-hnsw | 30000 | 0.99 | 4172 @ M=16, efC=200, ef=96 | 否 | （與主要讀值相同） |
| hnswlib | 10000 | 0.90 | 5555 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| hnswlib | 10000 | 0.95 | 3365 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| hnswlib | 10000 | 0.99 | 1981 @ M=16, efC=200, ef=96 | 否 | （與主要讀值相同） |
| hnswlib | 30000 | 0.90 | 4592 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| hnswlib | 30000 | 0.95 | 2773 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| hnswlib | 30000 | 0.99 | 1269 @ M=16, efC=200, ef=128 | 否 | （與主要讀值相同） |
| rust-hnsw | 10000 | 0.90 | 5436 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| rust-hnsw | 10000 | 0.95 | 3263 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| rust-hnsw | 10000 | 0.99 | 1905 @ M=16, efC=200, ef=96 | 否 | （與主要讀值相同） |
| rust-hnsw | 30000 | 0.90 | 4334 @ M=16, efC=200, ef=24 | 否 | （與主要讀值相同） |
| rust-hnsw | 30000 | 0.95 | 2630 @ M=16, efC=200, ef=48 | 否 | （與主要讀值相同） |
| rust-hnsw | 30000 | 0.99 | 1192 @ M=16, efC=200, ef=128 | 否 | （與主要讀值相同） |

被標記的點共 1 個（只出現在 insertion order variance 的打亂順序 build，不影響任何原始順序的 frontier 或 seed 範圍讀值；這些負載都是沒有取 lock 的其他工作，紀錄只證明它們不屬於本次 run），依 build 整理如下：

<!-- check:core-flagged:simplewiki-embeddinggemma2-100k -->
| 實作 | n | (M, efC) | seed | shuffle | 被標記的 ef 與標記 |
| --- | --- | --- | --- | --- | --- |
| rust-hnsw | 100000 | (16, 200) | 1 | 104 | ef 384：`load` |

### 4.10 被排除的 run

<!-- check:core-excluded:simplewiki-embeddinggemma2-100k -->
（無：全部 formal config 一次完成，沒有 aborted、invalid 或作廢的 run。）

## 5. Gate 四條件總表

來源：[SPEC.md](../SPEC.md) 的 Gate 條件與 decision 015 §1 的讀法；本表只轉錄，不改任何判定。條件 3 的讀值見 §3.4、§4.4。

<!-- check:gate-summary -->
| SPEC 的條件 | 讀值（015 §1） | 判定 |
| --- | --- | --- |
| 1. correctness 通過 | `./scripts/test.sh` 全部通過；真實資料的 correctness run 通過 | 成立 |
| 2. Recall 隨 efSearch 整體改善 / 飽和，沒有系統性惡化 | 兩個資料集、每個 (n, M, efC) 都沒有系統性惡化，最大相鄰下降 0.0000（§3.7、§4.7） | 成立 |
| 3. 同 recall 下與 hnswlib 有差距 | 主要目標 0.95：GloVe `within_quantization`、文字 `within_quantization`。輔助：GloVe 0.90 `uncertain`、0.99 `within_quantization`；文字 0.90、0.99 都是 `within_quantization`。沒有任何資料集是 `gap` | **不成立** |
| 4. profiler 已顯示時間主要花在哪 | 兩個資料集各 6 次取樣（3 個實作 × search / build），12 次全部通過 `gate_profile check`（在同一個 commit 的 Core binary 中，100 維 search 有 82.9% 在 `search_layer`〔同時把距離計算與 visited set 的 `HashMap::insert` inline 進來；另 8.6% 在 `RawTable::reserve_rehash`、7.7% 在 `binary_heap`；Advanced C 的 F 將距離 kernel 以 `#[inline(never)]` 拆出後可見 visited set 占 44.3%，程式中是 `std::collections::HashSet<u32>`，內部為 hashbrown 的 `HashMap`，004〕，768 維時距離計算占絕大部分；函式的分類是看過取樣之後的解讀，015 §2） | 成立 |

- **Gate 沒有通過**：依事先登記的 015，條件 3 不成立。「在 ef 梯子的量化範圍內無法區分」不等於「很接近 hnswlib」。
- **進入 Advanced C 是專案作者的決定**：2026-10-16，專案作者依 SPEC 的特例（「若 Core 已很接近 hnswlib：不必硬做 optimization attribution，Advanced 改聚焦 vector quantization frontier」）決定進入 Advanced C。這**不代表 Gate 通過**；Core 的正式結果、Gate 判讀與事先登記的比較規則都沒有修改（019 §1）。
- 看到結果之後的觀察（**不是**事先登記的判讀）：GloVe 的 variance 格點上，rust-hnsw 與 hnswlib 在同一個 ef 達到目標、recall 相同到小數第 3–4 位，hnswlib 的 seed 範圍都整段高於 rust-hnsw，median 比值 1.15–1.35；文字上 hnswlib 只快 6–7%。015 的 QPS 範圍規則刻意保守，所以沒有判為 `gap`。

## 6. Advanced C：vector quantization（decision 019）

來源：`results/reports/quant-glove/report.md` 與 `results/reports/quant-text/report.md`（協定 008-v5；run 見 §1.1）。

- 範圍：只限 Rust 的依序純量 kernel、搜尋期間的表示、n = 100,000、(M, efC) = (16, 200)、原始插入順序；build time 與 peak RSS 不會下降（SQ8 先建 FP32 的圖再轉換，019 §1）。
- seeds：F、S 為 1–5；P、Q 為 1–3；R 只有 seed 1（錨點）。10 份 formal config 全部 complete，沒有任何 run 被排除，也沒有任何 hygiene 標記（兩個資料集各有 5 個乾淨配對）。
- C 用了 3 個假設名額中的 2 個（H1、H2），之後封版；之後的實驗必須另寫 decision，不得取代 019 的判定。

### 6.1 完整判定表（兩個資料集共用，019 §6）

列出報告的全部 37 列。「狀態」逐字照報告；「數字」是報告「判定所用的數字」的精簡版，取報告中已經格式化的值（例如 §6.2 表的 4 位小數），沒有另外取位。

<!-- check:quant-judgement -->
| 列 Row | 狀態 Status | 說明 Note | 數字（精簡） Numbers |
| --- | --- | --- | --- |
| H1 前提（反組譯） | 成立 |  | FP32 kernel：累加暫存器 `s0`、累加 21 次、沒有 violation；SQ8 kernel：`s1`、69 次、沒有 violation（加總都是依序的純量相依鏈） |
| H1a 文字 | 成立 |  | e\* = 48，乾淨配對 5 個，ρ_eval 1.0884、1.0927、1.0881、1.0924、1.0962（seeds 1–5）；成立區 [0.90, 1.10] |
| H1b GloVe | 成立 |  | e\* = 304，乾淨配對 5 個，ρ_eval 1.2852、1.2575、1.2892、1.3081、1.2762（seeds 1–5）；成立區 min ≥ 1.05 |
| H1c 維度對比 | 成立 |  | GloVe ρ_eval 1.2852、1.2575、1.2892、1.3081、1.2762（min 1.2575）；文字 1.0884、1.0927、1.0881、1.0924、1.0962（max 1.0962）；GloVe 全段高於文字 |
| H1d profiler（seed 1） | 一致 |  | GloVe κ = 0.8162（< 0.95）、ν = 0.7634（沒有原因）；文字 κ = 0.9049（在 [0.90, 1.10] 內）、ν = 1.0077（沒有原因） |
| H1 整體 | 成立 |  | 前提 成立；H1a 成立；H1b 成立；H1c 成立；H1d 一致 |
| H2 GloVe | 成立 |  | 有效 seed [1, 2, 3, 4, 5]，median L_total 0.01379；每個有效 seed 的 L_trav ≤ thr、δ_F 都是 0（逐 seed 見 §6.3） |
| H2 文字 | 成立 |  | 有效 seed [1, 2, 3, 4, 5]，median L_total 0.0046；每個有效 seed 的 L_trav ≤ thr、δ_F 都是 0（逐 seed 見 §6.3） |
| H2 整體 | 成立 |  | GloVe 成立、文字 成立 |
| quantization frontier glove S 對 F 0.90 | sq8_faster |  | FP32 [4554, 5324]、SQ8 [5792, 6756]；seed 範圍：rust-hnsw-sq8 5691.426237397438 vs rust-hnsw-fp32g 5338.7160660456 → 分開；包含被標記 build：相同 |
| quantization frontier glove S 對 F 0.95 | within_quantization |  | FP32 [2418, 2815]、SQ8 [2418, 3099]；包含被標記 build：相同 |
| quantization frontier glove Q 對 P 0.90 | fp32_faster |  | FP32 [9513, 12704]、SQ8 [6664, 7845]；seed 範圍：faiss-hnsw 9416.733417573862 vs faiss-hnsw-sq8 7859.769142860736 → 分開；包含被標記 build：相同 |
| quantization frontier glove Q 對 P 0.95 | fp32_faster |  | FP32 [3823, 4563]、SQ8 [2542, 3282]；seed 範圍：faiss-hnsw 3807.234030199932 vs faiss-hnsw-sq8 3315.768785398611 → 分開；包含被標記 build：相同 |
| quantization frontier text S 對 F 0.90 | within_quantization |  | FP32 [3109, 3784]、SQ8 [3415, 4140]；包含被標記 build：相同 |
| quantization frontier text S 對 F 0.95 | within_quantization |  | FP32 [2304, 3109]、SQ8 [2034, 2514]；包含被標記 build：相同 |
| quantization frontier text Q 對 P 0.90 | within_quantization |  | FP32 [8701, 10871]、SQ8 [8009, 9808]；包含被標記 build：相同 |
| quantization frontier text Q 對 P 0.95 | within_quantization |  | FP32 [6304, 8701]、SQ8 [5874, 8009]；包含被標記 build：相同 |
| C1 記憶體 glove F − S | 一致 |  | Δ_theory 29999200 B，容許 2097152 B；5 個 seed 都在容許內（逐 seed 見 §6.4） |
| C1 記憶體 glove P − Q | 一致 |  | Δ_theory 29999200 B，容許 2097152 B；3 個 seed 都在容許內（逐 seed 見 §6.4） |
| C2 FP32 重排 glove | 一致 |  | max \\|δ_F\\| = 0.0，violations 0 |
| C3 天花板 glove | 一致 |  | 天花板 c = 0.98048，最大 Recall@10 = 0.97173，violations 0 |
| C4 路徑失真 glove | 一致 |  | F ÷ R 的 QPS（seed 1、e\*）= 0.9986979512865496；一致區 [0.90, 1.10] |
| C5 Gate 重現 glove | 一致 |  | R 在 e\* 的占比 traversal 83.7%、visited set 8.4%、heap 7.8%；Gate profiling 的占比 traversal 0.835409174633804、visited_set 0.08604508376458206、heap 0.07657223050609596（各類差距絕對值均 ≤ 5 個百分點） |
| C6 漂移 glove | 只描述 |  | C 中 R 的 QPS ÷ Core 正式 run 中 rust-hnsw seed 1 的 QPS（共同的 ef）：ef 64 1.376；ef 96 1.363；ef 128 1.400；ef 152 0.999；ef 192 1.102；ef 256 0.991；ef 304 0.982；ef 384 0.981 |
| C7a 逐位元 glove | 一致 |  | 逐位元相同 58 個，不相同 0 個 |
| C7b 逐位元 glove | 一致 |  | 逐位元相同 24 個，不相同 0 個 |
| C8 FAISS glove | 一致 | codes 一致比例只描述 | seeds 1, 2, 3 都「一致」：graph 相同、e\* ids 相符、codebook 相同、codes 一致比例 1.0, 1.0, 1.0 |
| C1 記憶體 text F − S | 一致 |  | Δ_theory 230393856 B，容許 11519693 B；5 個 seed 都在容許內（逐 seed 見 §6.4） |
| C1 記憶體 text P − Q | 一致 |  | Δ_theory 230393856 B，容許 11519693 B；3 個 seed 都在容許內（逐 seed 見 §6.4） |
| C2 FP32 重排 text | 一致 |  | max \\|δ_F\\| = 0.0，violations 0 |
| C3 天花板 text | 一致 |  | 天花板 c = 0.9935，最大 Recall@10 = 0.99265，violations 0 |
| C4 路徑失真 text | 一致 |  | F ÷ R 的 QPS（seed 1、e\*）= 0.9955029916985838；一致區 [0.90, 1.10] |
| C5 Gate 重現 text | 一致 |  | R 在 e\* 的占比 traversal 97.1%、visited set 1.7%、heap 0.9%；Gate profiling 的占比 traversal 0.9728037137601822、visited_set 0.01515284225278094、heap 0.009153017430148024（各類差距絕對值均 ≤ 5 個百分點） |
| C6 漂移 text | 只描述 |  | C 中 R 的 QPS ÷ Core 正式 run 中 rust-hnsw seed 1 的 QPS（共同的 ef）：ef 24 0.997；ef 32 1.000；ef 48 0.998；ef 64 0.999；ef 96 0.999；ef 128 1.001；ef 192 1.001；ef 256 0.999；ef 384 0.999；ef 512 1.000 |
| C7a 逐位元 text | 一致 |  | 逐位元相同 70 個，不相同 0 個 |
| C7b 逐位元 text | 一致 |  | 逐位元相同 30 個，不相同 0 個 |
| C8 FAISS text | 一致 | codes 一致比例只描述 | seeds 1, 2, 3 都「一致」：graph 相同、e\* ids 相符、codebook 相同、codes 一致比例 1.0, 1.0, 1.0 |

要點（照判定表，不另加判定）：

- **H1 整體：成立**。前提（反組譯）**成立**；H1a（文字）**成立**（5 個乾淨配對，ρ_eval 在 [1.0881, 1.0962]，落在 [0.90, 1.10] 內）；H1b（GloVe）**成立**（5 個乾淨配對，ρ_eval 在 [1.2575, 1.3081]，全部 ≥ 1.05）；H1c（維度對比）**成立**（GloVe 全段高於文字）；H1d（profiler，seed 1）**一致**（GloVe κ = 0.8162 < 0.95，文字 κ = 0.9049 在 [0.90, 1.10] 內）。
- **H2 整體：成立**（GloVe 成立、文字成立）：SQ8 的 recall 損失來自最終排序，不是走訪。
- **C1–C8 一致性檢查**：C1 記憶體（GloVe 與文字的 F − S、P − Q 四組全部在理論容許值內）、C2 FP32 重排、C3 天花板、C4 路徑失真、C5 Gate 重現（Core 與 C 在同一個 commit 的 binary 上執行，R 與 Gate profiling 的三類占比差距均 ≤ 0.2 個百分點）、C7a / C7b 逐位元核對、C8 FAISS 移植**全部一致**；C6 只描述。

### 6.2 H1：每個 seed 的 ρ_eval（e\*）

照抄報告的 H1 表。兩個資料集各有 5 個乾淨配對，全部用於判定。

**GloVe（e\* = 304）**

<!-- check:quant-h1:quant-glove -->
| seed | 乾淨 | 標記 | ρ_QPS | D_S / D_F | ρ_eval | 用於判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 是 | — | 1.2852 | 1.0000 | 1.2852 | 是 |
| 2 | 是 | — | 1.2575 | 1.0000 | 1.2575 | 是 |
| 3 | 是 | — | 1.2893 | 0.9999 | 1.2892 | 是 |
| 4 | 是 | — | 1.3081 | 1.0000 | 1.3081 | 是 |
| 5 | 是 | — | 1.2761 | 1.0000 | 1.2762 | 是 |

- H1d（seed 1）：κ = 0.8162、ν = 0.7634；f_k = {'rust-hnsw-fp32g': 0.27814771293032164, 'rust-hnsw-sq8': 0.2917780016645495}；ν < 0.90：cache spillover（向量變小之後，graph 與 visited set 也跟著變快）。

**文字（e\* = 48）**

<!-- check:quant-h1:quant-text -->
| seed | 乾淨 | 標記 | ρ_QPS | D_S / D_F | ρ_eval | 用於判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 是 | — | 1.0877 | 1.0007 | 1.0884 | 是 |
| 2 | 是 | — | 1.0925 | 1.0003 | 1.0927 | 是 |
| 3 | 是 | — | 1.0883 | 0.9998 | 1.0881 | 是 |
| 4 | 是 | — | 1.0920 | 1.0004 | 1.0924 | 是 |
| 5 | 是 | — | 1.0966 | 0.9996 | 1.0962 | 是 |

- H1d（seed 1）：κ = 0.9049、ν = 1.0077；f_k = {'rust-hnsw-fp32g': 0.8650224020183566, 'rust-hnsw-sq8': 0.8519618981036442}；ν 在 [0.90, 1.10] 內。

### 6.3 H2：每個 seed 的損失分解（e\*）

照抄報告的 H2 表（判定只用 e\*；其他 ef 的分解在報告中，不判定）。成立條件：所有有效 seed 的 L_trav ≤ thr。

**GloVe（e\* = 304）**

<!-- check:quant-h2:quant-glove -->
| seed | 有效 | ids 核對 | L_total | L_trav | L_rank | δ_F | thr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 是 | 通過 | 0.01384 | 0.00005 | 0.01379 | 0.00000 | 0.00446 |
| 2 | 是 | 通過 | 0.01387 | 0.00011 | 0.01376 | 0.00000 | 0.00447 |
| 3 | 是 | 通過 | 0.01376 | 0.00003 | 0.01373 | 0.00000 | 0.00444 |
| 4 | 是 | 通過 | 0.01379 | 0.00004 | 0.01375 | 0.00000 | 0.00445 |
| 5 | 是 | 通過 | 0.01376 | -0.00004 | 0.01380 | 0.00000 | 0.00444 |

**文字（e\* = 48）**

<!-- check:quant-h2:quant-text -->
| seed | 有效 | ids 核對 | L_total | L_trav | L_rank | δ_F | thr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 是 | 通過 | 0.00460 | 0.00035 | 0.00425 | 0.00000 | 0.00215 |
| 2 | 是 | 通過 | 0.00445 | 0.00040 | 0.00405 | 0.00000 | 0.00211 |
| 3 | 是 | 通過 | 0.00460 | 0.00050 | 0.00410 | 0.00000 | 0.00215 |
| 4 | 是 | 通過 | 0.00470 | 0.00060 | 0.00410 | 0.00000 | 0.00217 |
| 5 | 是 | 通過 | 0.00445 | 0.00045 | 0.00400 | 0.00000 | 0.00211 |

### 6.4 C1：記憶體差對照理論值（每個 seed）

ΔM_relief = M_relief(FP32 臂) − M_relief(SQ8 臂)，對照 Δ_theory = 3·n·d − 8·d；每個 seed 的偏差絕對值 ≤ max(5% × Δ_theory, 2 MiB) 為一致。M_relief 只是診斷（019 §6）；ΔM_014 照列、不判定。單位都是 byte，照報告判定表的數字。

<!-- check:quant-c1 -->
| 配對 | seed | ΔM_relief (B) | 偏差 (B) | 容許 (B) | 在容許內 | 標記 | ΔM_014 (B) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glove F − S | 1 | 29884416 | -114784 | 2097152 | 是 | — | 29851648 |
| glove F − S | 2 | 28590008 | -1409192 | 2097152 | 是 | — | 28884896 |
| glove F − S | 3 | 29802496 | -196704 | 2097152 | 是 | — | 29769728 |
| glove F − S | 4 | 29114416 | -884784 | 2097152 | 是 | — | 29671424 |
| glove F − S | 5 | 30162992 | 163792 | 2097152 | 是 | — | 30048280 |
| glove P − Q | 1 | 30703640 | 704440 | 2097152 | 是 | — | -9715712 |
| glove P − Q | 2 | 29802496 | -196704 | 2097152 | 是 | — | -9945136 |
| glove P − Q | 3 | 28573696 | -1425504 | 2097152 | 是 | — | -9355288 |
| text F − S | 1 | 230949056 | 555200 | 11519693 | 是 | — | 231014304 |
| text F − S | 2 | 231932096 | 1538240 | 11519693 | 是 | — | 231620560 |
| text F − S | 3 | 230867184 | 473328 | 11519693 | 是 | — | 230506472 |
| text F − S | 4 | 230277312 | -116544 | 11519693 | 是 | — | 229933032 |
| text F − S | 5 | 229884096 | -509760 | 11519693 | 是 | — | 229556176 |
| text P − Q | 1 | 230293672 | -100184 | 11519693 | 是 | — | 216547280 |
| text P − Q | 2 | 230047888 | -345968 | 11519693 | 是 | — | 218562464 |
| text P − Q | 3 | 229032104 | -1361752 | 11519693 | 是 | — | 215302072 |

- Δ_theory：GloVe 29999200 B（容許 2097152 B，即 2 MiB），文字 230393856 B（容許 11519693 B）。四組配對、全部 16 個 seed 觀測值都在容許範圍內，全部判為一致。
- GloVe 的 P − Q，ΔM_014 是負的（Q 的 M_014 比 P 大）。ΔM_014 照列、不判定；報告另列每個 seed 的 allocator 保留量（M_014 − M_relief）：GloVe 的 Q 為 45465624、46088240、43958296 B，P 為 5046272、6340608、6029312 B（seeds 1–3）。

### 6.5 C2–C8

<!-- check:quant-checks -->
| 檢查 | 狀態 | 數字 |
| --- | --- | --- |
| C2 FP32 重排 glove | 一致 | max \\|δ_F\\| = 0.0，violations 0 |
| C3 天花板 glove | 一致 | 天花板 c = 0.98048，最大 Recall@10 = 0.97173，violations 0 |
| C4 路徑失真 glove | 一致 | F ÷ R 的 QPS（seed 1、e\*）= 0.9986979512865496；一致區 [0.90, 1.10] |
| C5 Gate 重現 glove | 一致 | R 在 e\* 的占比 traversal 83.7%、visited set 8.4%、heap 7.8%；Gate profiling 的占比 traversal 0.835409174633804、visited_set 0.08604508376458206、heap 0.07657223050609596（各類差距絕對值均 ≤ 5 個百分點） |
| C6 漂移 glove | 只描述 | C 中 R 的 QPS ÷ Core 正式 run 中 rust-hnsw seed 1 的 QPS（共同的 ef）：ef 64 1.376；ef 96 1.363；ef 128 1.400；ef 152 0.999；ef 192 1.102；ef 256 0.991；ef 304 0.982；ef 384 0.981 |
| C7a 逐位元 glove | 一致 | 逐位元相同 58 個，不相同 0 個 |
| C7b 逐位元 glove | 一致 | 逐位元相同 24 個，不相同 0 個 |
| C8 FAISS glove | 一致 | seeds 1, 2, 3 都「一致」：graph 相同、e\* ids 相符、codebook 相同、codes 一致比例 1.0, 1.0, 1.0 |
| C2 FP32 重排 text | 一致 | max \\|δ_F\\| = 0.0，violations 0 |
| C3 天花板 text | 一致 | 天花板 c = 0.9935，最大 Recall@10 = 0.99265，violations 0 |
| C4 路徑失真 text | 一致 | F ÷ R 的 QPS（seed 1、e\*）= 0.9955029916985838；一致區 [0.90, 1.10] |
| C5 Gate 重現 text | 一致 | R 在 e\* 的占比 traversal 97.1%、visited set 1.7%、heap 0.9%；Gate profiling 的占比 traversal 0.9728037137601822、visited_set 0.01515284225278094、heap 0.009153017430148024（各類差距絕對值均 ≤ 5 個百分點） |
| C6 漂移 text | 只描述 | C 中 R 的 QPS ÷ Core 正式 run 中 rust-hnsw seed 1 的 QPS（共同的 ef）：ef 24 0.997；ef 32 1.000；ef 48 0.998；ef 64 0.999；ef 96 0.999；ef 128 1.001；ef 192 1.001；ef 256 0.999；ef 384 0.999；ef 512 1.000 |
| C7a 逐位元 text | 一致 | 逐位元相同 70 個，不相同 0 個 |
| C7b 逐位元 text | 一致 | 逐位元相同 30 個，不相同 0 個 |
| C8 FAISS text | 一致 | seeds 1, 2, 3 都「一致」：graph 相同、e\* ids 相符、codebook 相同、codes 一致比例 1.0, 1.0, 1.0 |

C2 FP32 重排、C3 天花板、C4 路徑失真、C5 Gate 重現、C6 漂移（只描述）、C7a / C7b 與 Core 正式 run 的 ids 逐位元比對、C8 FAISS 移植的 graph（019 §2）。因為 Core、Gate profiling 與 Advanced C 都在同一個 commit（`61ceae1`）上執行，沒有機器碼差異，C5 在兩個資料集都判為一致；C6 只反映不同 run 之間的時間變異（文字為 0.997–1.001，GloVe 為 0.981–1.400）。C 的絕對 QPS 仍不與 Core 的表直接比較（格點與執行批次不同）。

### 6.6 frontier 讀值（0.90 / 0.95 / 0.99，五個臂）

照抄報告的「讀值 1：frontier」表（排除被標記的 build；M_014 為主要記憶體指標）。目標 0.90、0.95 為主，0.99 只描述（019 §6）。R 只有 seed 1 的一個 build。

**GloVe**

<!-- check:quant-frontier:quant-glove -->
| 實作 | 目標 | QPS | P50 (µs) | P95 (µs) | M_014 (MiB) | 排除標記點是否改變讀值 |
| --- | --- | --- | --- | --- | --- | --- |
| rust-hnsw-fp32g | 0.90 | 4554 [4481, 4584]（5 builds） @ M=16, efC=200, ef=152 | 224.3 [220.7, 225.5]（5 builds） @ M=16, efC=200, ef=152 | 270.6 [265.7, 272.5]（5 builds） @ M=16, efC=200, ef=152 | 102.2 [102.0, 102.5]（5 builds） @ M=16, efC=200, ef=152 | 否 |
| rust-hnsw-fp32g | 0.95 | 2418 [2367, 2432]（5 builds） @ M=16, efC=200, ef=304 | 421.3 [420.3, 432.0]（5 builds） @ M=16, efC=200, ef=304 | 480.5 [479.6, 493.4]（5 builds） @ M=16, efC=200, ef=304 | 102.2 [102.0, 102.5]（5 builds） @ M=16, efC=200, ef=304 | 否 |
| rust-hnsw-fp32g | 0.99 | 未達到 | 未達到 | 未達到 | 未達到 | 否 |
| rust-hnsw-sq8 | 0.90 | 5792 [5691, 5856]（5 builds） @ M=16, efC=200, ef=152 | 174.1 [173.7, 177.9]（5 builds） @ M=16, efC=200, ef=152 | 217.5 [216.3, 223.4]（5 builds） @ M=16, efC=200, ef=152 | 74.0 [73.5, 74.4]（5 builds） @ M=16, efC=200, ef=152 | 否 |
| rust-hnsw-sq8 | 0.95 | 2418 [2385, 2455]（5 builds） @ M=16, efC=200, ef=384 | 410.8 [404.5, 416.4]（5 builds） @ M=16, efC=200, ef=384 | 509.9 [499.5, 513.1]（5 builds） @ M=16, efC=200, ef=384 | 74.0 [73.5, 74.4]（5 builds） @ M=16, efC=200, ef=384 | 否 |
| rust-hnsw-sq8 | 0.99 | 未達到 | 未達到 | 未達到 | 未達到 | 否 |
| faiss-hnsw | 0.90 | 9513 [9417, 9613]（3 builds） @ M=16, efC=200, ef=128 | 110.1 [109.0, 111.7]（3 builds） @ M=16, efC=200, ef=128 | 132.2 [131.2, 134.3]（3 builds） @ M=16, efC=200, ef=128 | 59.7 [59.0, 59.8]（3 builds） @ M=16, efC=200, ef=128 | 否 |
| faiss-hnsw | 0.95 | 3823 [3807, 3888]（3 builds） @ M=16, efC=200, ef=304 | 269.7 [265.1, 270.7]（3 builds） @ M=16, efC=200, ef=304 | 315.4 [309.9, 317.5]（3 builds） @ M=16, efC=200, ef=304 | 59.7 [59.0, 59.8]（3 builds） @ M=16, efC=200, ef=304 | 否 |
| faiss-hnsw | 0.99 | 未達到 | 未達到 | 未達到 | 未達到 | 否 |
| faiss-hnsw-sq8 | 0.90 | 6664 [6629, 6670]（3 builds） @ M=16, efC=200, ef=152 | 157.5 [157.1, 157.8]（3 builds） @ M=16, efC=200, ef=152 | 187.9 [187.2, 188.6]（3 builds） @ M=16, efC=200, ef=152 | 68.8 [68.3, 69.1]（3 builds） @ M=16, efC=200, ef=152 | 否 |
| faiss-hnsw-sq8 | 0.95 | 2542 [2539, 2583]（3 builds） @ M=16, efC=200, ef=384 | 408.6 [400.9, 408.7]（3 builds） @ M=16, efC=200, ef=384 | 473.0 [464.0, 473.6]（3 builds） @ M=16, efC=200, ef=384 | 68.8 [68.3, 69.1]（3 builds） @ M=16, efC=200, ef=384 | 否 |
| faiss-hnsw-sq8 | 0.99 | 未達到 | 未達到 | 未達到 | 未達到 | 否 |
| rust-hnsw（錨點） | 0.90 | 4598 @ M=16, efC=200, ef=152 | 219.5 @ M=16, efC=200, ef=152 | 266.0 @ M=16, efC=200, ef=152 | 102.8 @ M=16, efC=200, ef=152 | 否 |
| rust-hnsw（錨點） | 0.95 | 2435 @ M=16, efC=200, ef=304 | 419.5 @ M=16, efC=200, ef=304 | 480.7 @ M=16, efC=200, ef=304 | 102.8 @ M=16, efC=200, ef=304 | 否 |
| rust-hnsw（錨點） | 0.99 | 未達到 | 未達到 | 未達到 | 未達到 | 否 |

**文字**

<!-- check:quant-frontier:quant-text -->
| 實作 | 目標 | QPS | P50 (µs) | P95 (µs) | M_014 (MiB) | 排除標記點是否改變讀值 |
| --- | --- | --- | --- | --- | --- | --- |
| rust-hnsw-fp32g | 0.90 | 3109 [3089, 3120]（5 builds） @ M=16, efC=200, ef=32 | 319.8 [317.8, 321.5]（5 builds） @ M=16, efC=200, ef=32 | 401.7 [398.0, 411.0]（5 builds） @ M=16, efC=200, ef=32 | 319.4 [319.2, 320.4]（5 builds） @ M=16, efC=200, ef=32 | 否 |
| rust-hnsw-fp32g | 0.95 | 2304 [2293, 2310]（5 builds） @ M=16, efC=200, ef=48 | 437.8 [436.1, 440.0]（5 builds） @ M=16, efC=200, ef=48 | 527.2 [524.9, 533.8]（5 builds） @ M=16, efC=200, ef=48 | 319.4 [319.2, 320.4]（5 builds） @ M=16, efC=200, ef=48 | 否 |
| rust-hnsw-fp32g | 0.99 | 746 [744, 746]（5 builds） @ M=16, efC=200, ef=192 | 1357.7 [1355.6, 1373.5]（5 builds） @ M=16, efC=200, ef=192 | 1636.7 [1628.0, 1654.8]（5 builds） @ M=16, efC=200, ef=192 | 319.4 [319.2, 320.4]（5 builds） @ M=16, efC=200, ef=192 | 否 |
| rust-hnsw-sq8 | 0.90 | 3415 [3380, 3426]（5 builds） @ M=16, efC=200, ef=32 | 290.4 [289.5, 292.4]（5 builds） @ M=16, efC=200, ef=32 | 365.6 [363.5, 375.3]（5 builds） @ M=16, efC=200, ef=32 | 99.6 [99.5, 100.3]（5 builds） @ M=16, efC=200, ef=32 | 否 |
| rust-hnsw-sq8 | 0.95 | 2034 [2024, 2037]（5 builds） @ M=16, efC=200, ef=64 | 497.4 [496.2, 499.7]（5 builds） @ M=16, efC=200, ef=64 | 593.0 [588.4, 595.4]（5 builds） @ M=16, efC=200, ef=64 | 99.6 [99.5, 100.3]（5 builds） @ M=16, efC=200, ef=64 | 否 |
| rust-hnsw-sq8 | 0.99 | 643 [641, 645]（5 builds） @ M=16, efC=200, ef=256 | 1577.5 [1574.1, 1581.6]（5 builds） @ M=16, efC=200, ef=256 | 1873.6 [1869.5, 1875.1]（5 builds） @ M=16, efC=200, ef=256 | 99.6 [99.5, 100.3]（5 builds） @ M=16, efC=200, ef=256 | 否 |
| faiss-hnsw | 0.90 | 8701 [8687, 8751]（3 builds） @ M=16, efC=200, ef=32 | 117.9 [117.5, 118.0]（3 builds） @ M=16, efC=200, ef=32 | 144.8 [144.5, 146.0]（3 builds） @ M=16, efC=200, ef=32 | 314.4 [313.3, 316.0]（3 builds） @ M=16, efC=200, ef=32 | 否 |
| faiss-hnsw | 0.95 | 6304 [6302, 6323]（3 builds） @ M=16, efC=200, ef=48 | 162.5 [162.3, 163.0]（3 builds） @ M=16, efC=200, ef=48 | 190.6 [190.4, 191.7]（3 builds） @ M=16, efC=200, ef=48 | 314.4 [313.3, 316.0]（3 builds） @ M=16, efC=200, ef=48 | 否 |
| faiss-hnsw | 0.99 | 2705 [2704, 2709]（3 builds） @ M=16, efC=200, ef=128 | 378.9 [378.3, 379.3]（3 builds） @ M=16, efC=200, ef=128 | 434.2 [433.5, 434.9]（3 builds） @ M=16, efC=200, ef=128 | 314.4 [313.3, 316.0]（3 builds） @ M=16, efC=200, ef=128 | 否 |
| faiss-hnsw-sq8 | 0.90 | 8009 [7996, 8036]（3 builds） @ M=16, efC=200, ef=32 | 130.5 [130.0, 130.8]（3 builds） @ M=16, efC=200, ef=32 | 161.3 [160.8, 162.0]（3 builds） @ M=16, efC=200, ef=32 | 107.9 [107.5, 107.9]（3 builds） @ M=16, efC=200, ef=32 | 否 |
| faiss-hnsw-sq8 | 0.95 | 5874 [5832, 5898]（3 builds） @ M=16, efC=200, ef=48 | 176.1 [175.2, 177.0]（3 builds） @ M=16, efC=200, ef=48 | 207.8 [206.8, 209.0]（3 builds） @ M=16, efC=200, ef=48 | 107.9 [107.5, 107.9]（3 builds） @ M=16, efC=200, ef=48 | 否 |
| faiss-hnsw-sq8 | 0.99 | 1397 [1395, 1398]（3 builds） @ M=16, efC=200, ef=256 | 735.6 [729.4, 740.3]（3 builds） @ M=16, efC=200, ef=256 | 854.2 [846.5, 855.4]（3 builds） @ M=16, efC=200, ef=256 | 107.9 [107.5, 107.9]（3 builds） @ M=16, efC=200, ef=256 | 否 |
| rust-hnsw（錨點） | 0.90 | 3127 @ M=16, efC=200, ef=32 | 318.1 @ M=16, efC=200, ef=32 | 396.5 @ M=16, efC=200, ef=32 | 319.9 @ M=16, efC=200, ef=32 | 否 |
| rust-hnsw（錨點） | 0.95 | 2315 @ M=16, efC=200, ef=48 | 435.1 @ M=16, efC=200, ef=48 | 524.7 @ M=16, efC=200, ef=48 | 319.9 @ M=16, efC=200, ef=48 | 否 |
| rust-hnsw（錨點） | 0.99 | 751 @ M=16, efC=200, ef=192 | 1349.2 @ M=16, efC=200, ef=192 | 1628.3 @ M=16, efC=200, ef=192 | 319.9 @ M=16, efC=200, ef=192 | 否 |

**包含被標記點的讀值**（兩個資料集的 10 個 C run 都沒有被標記的點）：

<!-- check:quant-frontier-flagged:quant-glove -->
（無：GloVe 與文字的 C formal run 都沒有任何 hygiene 標記，所有讀值與主要讀值相同。）

**比值**（SQ8 ÷ FP32，兩者的主要讀值都達到目標才計算）

<!-- check:quant-ratios:quant-glove -->
| 資料集 | 配對 | 目標 | QPS | P50 | P95 | M_014 |
| --- | --- | --- | --- | --- | --- | --- |
| GloVe | S 對 F | 0.90 | 1.272 | 0.776 | 0.804 | 0.724 |
| GloVe | S 對 F | 0.95 | 1.000 | 0.975 | 1.061 | 0.724 |
| GloVe | S 對 F | 0.99 | —（未達到） |  |  |  |
| GloVe | Q 對 P | 0.90 | 0.701 | 1.431 | 1.421 | 1.152 |
| GloVe | Q 對 P | 0.95 | 0.665 | 1.515 | 1.500 | 1.152 |
| GloVe | Q 對 P | 0.99 | —（未達到） |  |  |  |

<!-- check:quant-ratios:quant-text -->
| 資料集 | 配對 | 目標 | QPS | P50 | P95 | M_014 |
| --- | --- | --- | --- | --- | --- | --- |
| 文字 | S 對 F | 0.90 | 1.098 | 0.908 | 0.910 | 0.312 |
| 文字 | S 對 F | 0.95 | 0.883 | 1.136 | 1.125 | 0.312 |
| 文字 | S 對 F | 0.99 | 0.863 | 1.162 | 1.145 | 0.312 |
| 文字 | Q 對 P | 0.90 | 0.920 | 1.107 | 1.114 | 0.343 |
| 文字 | Q 對 P | 0.95 | 0.932 | 1.084 | 1.090 | 0.343 |
| 文字 | Q 對 P | 0.99 | 0.516 | 1.941 | 1.967 | 0.343 |

**e\* 的 recall**（報告「每個 ef 的 recall」表中 e\* 的列；recall 用全部 build）

<!-- check:quant-recall:quant-glove -->
| 資料集 | 實作 | ef | Recall@10（主要） | tie-aware Recall@10 | Recall@1 |
| --- | --- | --- | --- | --- | --- |
| GloVe | faiss-hnsw | 304 | 0.9581 [0.9576, 0.9588]（3） | 0.9581 [0.9576, 0.9588]（3） | 0.9735 [0.9705, 0.9737]（3） |
| GloVe | faiss-hnsw-sq8 | 304 | 0.9439 [0.9438, 0.9442]（3） | 0.9439 [0.9438, 0.9443]（3） | 0.9509 [0.9486, 0.9522]（3） |
| GloVe | rust-hnsw | 304 | 0.9570 [0.9570, 0.9570]（1） | 0.9570 [0.9570, 0.9570]（1） | 0.9744 [0.9744, 0.9744]（1） |
| GloVe | rust-hnsw-fp32g | 304 | 0.9567 [0.9565, 0.9570]（5） | 0.9567 [0.9565, 0.9570]（5） | 0.9746 [0.9741, 0.9753]（5） |
| GloVe | rust-hnsw-sq8 | 304 | 0.9429 [0.9427, 0.9432]（5） | 0.9429 [0.9428, 0.9432]（5） | 0.9524 [0.9519, 0.9534]（5） |

<!-- check:quant-recall:quant-text -->
| 資料集 | 實作 | ef | Recall@10（主要） | tie-aware Recall@10 | Recall@1 |
| --- | --- | --- | --- | --- | --- |
| 文字 | faiss-hnsw | 48 | 0.9571 [0.9540, 0.9583]（3） | 0.9571 [0.9540, 0.9583]（3） | 0.9760 [0.9745, 0.9835]（3） |
| 文字 | faiss-hnsw-sq8 | 48 | 0.9524 [0.9496, 0.9533]（3） | 0.9524 [0.9496, 0.9533]（3） | 0.9710 [0.9685, 0.9785]（3） |
| 文字 | rust-hnsw | 48 | 0.9537 [0.9537, 0.9537]（1） | 0.9537 [0.9537, 0.9537]（1） | 0.9725 [0.9725, 0.9725]（1） |
| 文字 | rust-hnsw-fp32g | 48 | 0.9538 [0.9537, 0.9548]（5） | 0.9538 [0.9537, 0.9548]（5） | 0.9730 [0.9725, 0.9745]（5） |
| 文字 | rust-hnsw-sq8 | 48 | 0.9494 [0.9492, 0.9502]（5） | 0.9494 [0.9492, 0.9502]（5） | 0.9695 [0.9680, 0.9705]（5） |

### 6.7 quantization frontier 的判讀（事先登記的描述性判讀，不是假設）

015 §1 的 QPS 範圍與 seed 分開規則，套用到 S 對 F、Q 對 P；只判 0.90 與 0.95（019 §6）。照抄報告。

**GloVe**

<!-- check:quant-qf:quant-glove -->
| 配對 | 目標 | FP32 QPS 範圍 | SQ8 QPS 範圍 | seed 範圍 | 判讀 | 包含被標記 build 的判讀 |
| --- | --- | --- | --- | --- | --- | --- |
| S 對 F | 0.90 | [4554, 5324] | [5792, 6756] | rust-hnsw-sq8 5691.426237397438 vs rust-hnsw-fp32g 5338.7160660456 → 分開 | sq8_faster | 相同 |
| S 對 F | 0.95 | [2418, 2815] | [2418, 3099] | — | within_quantization | 相同 |
| Q 對 P | 0.90 | [9513, 12704] | [6664, 7845] | faiss-hnsw 9416.733417573862 vs faiss-hnsw-sq8 7859.769142860736 → 分開 | fp32_faster | 相同 |
| Q 對 P | 0.95 | [3823, 4563] | [2542, 3282] | faiss-hnsw 3807.234030199932 vs faiss-hnsw-sq8 3315.768785398611 → 分開 | fp32_faster | 相同 |

**文字**

<!-- check:quant-qf:quant-text -->
| 配對 | 目標 | FP32 QPS 範圍 | SQ8 QPS 範圍 | seed 範圍 | 判讀 | 包含被標記 build 的判讀 |
| --- | --- | --- | --- | --- | --- | --- |
| S 對 F | 0.90 | [3109, 3784] | [3415, 4140] | — | within_quantization | 相同 |
| S 對 F | 0.95 | [2304, 3109] | [2034, 2514] | — | within_quantization | 相同 |
| Q 對 P | 0.90 | [8701, 10871] | [8009, 9808] | — | within_quantization | 相同 |
| Q 對 P | 0.95 | [6304, 8701] | [5874, 8009] | — | within_quantization | 相同 |

### 6.8 速度與記憶體的取捨（看到結果之後的描述，**不是判定**）

以下只是把 §6.6 的讀值並列；事先登記的判讀只有 §6.7（S 對 F：GloVe 0.90 為 `sq8_faster`、0.95 為 `within_quantization`；文字 0.90 與 0.95 都是 `within_quantization`）。

<!-- check:quant-tradeoff -->
| 資料集 | 目標 | F（FP32）QPS | S（SQ8）QPS | F 的 M_014 (MiB) | S 的 M_014 (MiB) | S ÷ F：QPS / M_014 | 事先登記的判讀 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 文字 | 0.95 | 2304 [2293, 2310]（5 builds）（ef 48） | 2034 [2024, 2037]（5 builds）（ef 64） | 319.4 [319.2, 320.4]（5 builds） | 99.6 [99.5, 100.3]（5 builds） | 0.883 / 0.312 | `within_quantization` |
| GloVe | 0.95 | 2418 [2367, 2432]（5 builds）（ef 304） | 2418 [2385, 2455]（5 builds）（ef 384） | 102.2 [102.0, 102.5]（5 builds） | 74.0 [73.5, 74.4]（5 builds） | 1.000 / 0.724 | `within_quantization` |

- 文字（768 維）：0.95 時 S 2034 對 F 2304 QPS，M_014 從 319.4 降到 99.6 MiB。S 要較大的 ef（64 對 48）才達到相同 recall，事先登記的判讀是 `within_quantization`。
- GloVe（100 維）：0.95 時 S 2418 對 F 2418 QPS，M_014 從 102.2 降到 74.0 MiB（各 5 builds）：S 在 ef 384 追平 F 在 ef 304 的 QPS（判讀為 `within_quantization`），而在 0.90 時兩者同為 ef 152，判讀為 `sq8_faster`。
- build time 與 peak RSS 不會下降（019 §1）：文字的 peak RSS，S 的 5 個 build 在 1024.5–1025.3 MiB，F 在 951.1–952.4 MiB（§6.10）。
- C 的絕對 QPS 不與 Core 的表直接比較：兩者是不同的執行批次，格點也不同；C6 的比值（GloVe 0.981–1.400、文字 0.997–1.001）只作描述。

### 6.9 profiling（seed 1；019 §8，分類規則在取樣之前固定）

8 次取樣都通過 `quant_profile check`（取樣時的 Recall@10 與 formal 的同一點完全相同）。照抄報告；D 是每個 query 的距離評估數。

**GloVe**

<!-- check:quant-profile:quant-glove -->
| 實作 | ef | 角色 | check | QPS | D | kernel | traversal | visited set | heap | 記憶體配置 | 其他 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rust-hnsw | 304 | e_star | 通過 | 2435 | — | 0.0% | 83.7% | 8.4% | 7.8% | 0.1% | 0.0% |
| rust-hnsw-fp32g | 304 | e_star | 通過 | 2432 | 5343.3 | 27.8% | 20.8% | 43.9% | 7.2% | 0.3% | 0.0% |
| rust-hnsw-sq8 | 304 | e_star | 通過 | 3125 | 5343.5 | 29.2% | 23.2% | 38.4% | 8.9% | 0.3% | 0.1% |
| rust-hnsw-sq8 | 384 | same_recall_0.95 | 通過 | 2455 | 6523.2 | 28.4% | 22.1% | 39.1% | 9.9% | 0.3% | 0.2% |

- rust-hnsw-fp32g ef 304 每 query（µs）：kernel 114.38、visited_set 180.53、heap 29.55、traversal 85.44、allocation 1.23、other 0.09；每次評估（ns）：kernel 21.41、visited_set 33.79、heap 5.53、traversal 15.99、allocation 0.23、other 0.02
- rust-hnsw-sq8 ef 304 每 query（µs）：kernel 93.36、visited_set 122.77、heap 28.37、traversal 74.32、allocation 0.98、other 0.18；每次評估（ns）：kernel 17.47、visited_set 22.98、heap 5.31、traversal 13.91、allocation 0.18、other 0.03
- rust-hnsw-sq8 ef 384 每 query（µs）：kernel 115.74、visited_set 159.16、heap 40.22、traversal 89.97、allocation 1.27、other 0.89；每次評估（ns）：kernel 17.74、visited_set 24.40、heap 6.17、traversal 13.79、allocation 0.19、other 0.14

**文字**

<!-- check:quant-profile:quant-text -->
| 實作 | ef | 角色 | check | QPS | D | kernel | traversal | visited set | heap | 記憶體配置 | 其他 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rust-hnsw | 48 | e_star | 通過 | 2315 | — | 0.0% | 97.1% | 1.7% | 0.9% | 0.1% | 0.2% |
| rust-hnsw-fp32g | 48 | e_star | 通過 | 2304 | 1024.3 | 86.5% | 6.0% | 6.3% | 0.9% | 0.1% | 0.2% |
| rust-hnsw-sq8 | 48 | e_star | 通過 | 2506 | 1025.0 | 85.2% | 6.5% | 7.0% | 0.9% | 0.1% | 0.3% |
| rust-hnsw-sq8 | 64 | same_recall_0.95 | 通過 | 2035 | 1273.8 | 85.6% | 6.4% | 6.9% | 0.8% | 0.0% | 0.3% |

- rust-hnsw-fp32g ef 48 每 query（µs）：kernel 375.41、visited_set 27.52、heap 3.95、traversal 25.88、allocation 0.49、other 0.74；每次評估（ns）：kernel 366.52、visited_set 26.87、heap 3.85、traversal 25.27、allocation 0.48、other 0.72
- rust-hnsw-sq8 ef 48 每 query（µs）：kernel 339.94、visited_set 27.86、heap 3.56、traversal 26.06、allocation 0.33、other 1.26；每次評估（ns）：kernel 331.66、visited_set 27.18、heap 3.47、traversal 25.43、allocation 0.32、other 1.22
- rust-hnsw-sq8 ef 64 每 query（µs）：kernel 420.36、visited_set 33.69、heap 4.03、traversal 31.61、allocation 0.24、other 1.39；每次評估（ns）：kernel 330.01、visited_set 26.45、heap 3.17、traversal 24.82、allocation 0.19、other 1.09

### 6.10 記憶體（每個 build 的摘要）

報告的記憶體表依臂整理：各 seed 的值依 seed 順序以「/」分隔。M_014 為主要指標；M_relief、M_struct 只是診斷（M_struct 取自不計時的診斷，不是 formal run 的量測；R 沒有這個診斷）。

<!-- check:quant-memory:quant-glove -->
| 資料集 | 實作 | seeds | M_014 (MiB) | M_relief（診斷） | M_struct（診斷） | peak RSS (MiB) | 標記（子 process 或 build 層級，見 §6.11） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GloVe | faiss-hnsw | 1 / 2 / 3 | 59.0 / 59.7 / 59.8 | 54.2 / 53.6 / 54.1 | 51.9 / 51.9 / 51.9 | 158.8 / 158.1 / 159.1 | — |
| GloVe | faiss-hnsw-sq8 | 1 / 2 / 3 | 68.3 / 69.1 / 68.8 | 24.9 / 25.2 / 26.8 | 23.3 / 23.3 / 23.3 | 181.4 / 180.9 / 181.8 | — |
| GloVe | rust-hnsw | 1 | 102.8 | 63.0 | — | 186.1 | — |
| GloVe | rust-hnsw-fp32g | 1 / 2 / 3 / 4 / 5 | 102.2 / 102.0 / 102.5 / 102.3 / 102.2 | 62.5 / 61.9 / 62.8 / 62.2 / 62.3 | 52.3 / 52.3 / 52.3 / 52.3 / 52.3 | 185.8 / 186.3 / 186.0 / 186.3 / 185.4 | — |
| GloVe | rust-hnsw-sq8 | 1 / 2 / 3 / 4 / 5 | 73.8 / 74.4 / 74.1 / 74.0 / 73.5 | 34.0 / 34.6 / 34.4 / 34.4 / 33.6 | 23.7 / 23.7 / 23.7 / 23.7 / 23.7 | 195.2 / 196.0 / 195.5 / 195.4 / 195.4 | — |

<!-- check:quant-memory:quant-text -->
| 資料集 | 實作 | seeds | M_014 (MiB) | M_relief（診斷） | M_struct（診斷） | peak RSS (MiB) | 標記（子 process 或 build 層級，見 §6.11） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 文字 | faiss-hnsw | 1 / 2 / 3 | 314.4 / 316.0 / 313.3 | 309.5 / 309.8 / 309.0 | 306.7 / 306.7 / 306.7 | 670.1 / 670.1 / 670.6 | — |
| 文字 | faiss-hnsw-sq8 | 1 / 2 / 3 | 107.9 / 107.5 / 107.9 | 89.8 / 90.4 / 90.6 | 87.0 / 87.0 / 87.0 | 756.4 / 756.8 / 756.9 | — |
| 文字 | rust-hnsw | 1 | 319.9 | 318.1 | — | 952.0 | — |
| 文字 | rust-hnsw-fp32g | 1 / 2 / 3 / 4 / 5 | 319.8 / 320.4 / 319.4 / 319.2 / 319.3 | 317.7 / 318.6 / 317.5 / 317.3 / 317.4 | 307.0 / 307.0 / 307.1 / 307.1 / 307.1 | 952.4 / 952.2 / 951.3 / 951.1 / 951.1 | — |
| 文字 | rust-hnsw-sq8 | 1 / 2 / 3 / 4 / 5 | 99.5 / 99.5 / 99.6 / 99.9 / 100.3 | 97.4 / 97.4 / 97.3 / 97.7 / 98.2 | 87.3 / 87.3 / 87.3 / 87.3 / 87.3 | 1024.5 / 1024.5 / 1024.5 / 1024.7 / 1025.3 | — |

配對的記憶體差（ΔM = FP32 − SQ8，MiB；照抄報告「讀值 2」的 ΔM 表）：

<!-- check:quant-delta-m -->
| 資料集 | 配對 | ΔM | 排除 memory / swap 標記 | 全部 build |
| --- | --- | --- | --- | --- |
| GloVe | S 對 F | delta_m014 | 28.39 [27.55, 28.66]（5） | 28.39 [27.55, 28.66]（5） |
| GloVe | S 對 F | delta_relief | 28.42 [27.27, 28.77]（5） | 28.42 [27.27, 28.77]（5） |
| GloVe | S 對 F | delta_struct | 28.61 [28.61, 28.61]（5） | 28.61 [28.61, 28.61]（5） |
| GloVe | Q 對 P | delta_m014 | -9.27 [-9.48, -8.92]（3） | -9.27 [-9.48, -8.92]（3） |
| GloVe | Q 對 P | delta_relief | 28.42 [27.25, 29.28]（3） | 28.42 [27.25, 29.28]（3） |
| GloVe | Q 對 P | delta_struct | 28.61 [28.61, 28.61]（3） | 28.61 [28.61, 28.61]（3） |
| 文字 | S 對 F | delta_m014 | 219.83 [218.92, 220.89]（5） | 219.83 [218.92, 220.89]（5） |
| 文字 | S 對 F | delta_relief | 220.17 [219.23, 221.19]（5） | 220.17 [219.23, 221.19]（5） |
| 文字 | S 對 F | delta_struct | 219.72 [219.72, 219.72]（5） | 219.72 [219.72, 219.72]（5） |
| 文字 | Q 對 P | delta_m014 | 206.52 [205.33, 208.44]（3） | 206.52 [205.33, 208.44]（3） |
| 文字 | Q 對 P | delta_relief | 219.39 [218.42, 219.63]（3） | 219.39 [218.42, 219.63]（3） |
| 文字 | Q 對 P | delta_struct | 219.72 [219.72, 219.72]（3） | 219.72 [219.72, 219.72]（3） |

### 6.11 hygiene 標記清單

以各 run 的 `run.json` 為準（子 process 的 `flags`、build 的 `flags`、每個量測點的 `flags`）。**GloVe 的 5 個 run 與文字的 5 個 run 都沒有任何標記**（`machine_quiet` 只決定開始的時機，run 期間若出現負載仍由 runner 照實標記，019 §5）：

<!-- check:quant-hygiene -->
（無：10 份 Advanced C formal run 的所有子 process、build 與量測點都沒有 hygiene 標記。）

### 6.12 附帶預期（不作判定，019 §2）

<!-- check:quant-expectations -->
- c_文字 > c_GloVe：觀察 {'glove-100-angular': 0.98048, 'simplewiki-embeddinggemma2-100k': 0.9935} → 符合
- 文字的 S 在 ef ≤ 512 內達到 0.99：觀察 256 → 符合
- GloVe 的 S 在 ef ≤ 768 內達到 0.95：觀察 384 → 符合
- GloVe 的 0.99：所有臂都未達到：觀察 {'rust-hnsw-fp32g': None, 'rust-hnsw-sq8': None, 'faiss-hnsw': None, 'faiss-hnsw-sq8': None, 'rust-hnsw': None} → 符合

## 7. 本文件沒有轉錄的內容

以下內容只在本機報告中（章節名照報告）：

- Core：每個 (n, M, efC, ef) 的完整 seed variance 表、輔助 scaling 讀值（每個 n 只用 (16, 200)）、frontier 的 index RSS 欄、其他 (M, efC) 的 scaling 列、insertion order variance 的 QPS 欄、逐點的被標記清單、圖。
- Advanced C：每個 ef 的 H2 分解、每個 ef 的配對讀值（ρ 與 ΔRecall）、每個 ef 的 recall 表、記憶體表的 rss 增量與 build time、一致性檢查的完整數字（GloVe P、Q 以外的 allocator 保留量）、天花板的 codes SHA-256、圖。
- `run.json` 與 `report.json`（含本機路徑與其他程序的命令列）。
