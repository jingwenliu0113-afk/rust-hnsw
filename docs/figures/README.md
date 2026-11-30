# 圖的來源（Figure provenance）

This directory holds 12 PNG figures, all produced by this project's report tools from local formal runs.
The runs and reports are not under version control (`results/` is git-ignored), so this file records, for each
figure, its SHA-256, the matching local report output, the tool that drew it and the base commit of the formal suite.
The numbers live in the report tables; a figure only shows their shape.

- 這個目錄的 12 張 PNG 都由本專案的報告工具，從本機的正式 run（formal 模式）產生。PNG 的 metadata 只有一項 `Software`：`Matplotlib version3.11.2, https://matplotlib.org/`。
- 正式 run 與報告都不進版控（`results/` 在 `.gitignore` 中）。所以這裡記錄每張圖的 SHA-256、對應的本機報告輸出、產生它的工具與正式量測的基準 commit，讓手上有本機報告的人可以逐位元核對。
- 數字以報告的表格為準，圖只呈現形狀。判定以事先登記的規則（decision 010、015、019）為準，不是從圖上讀出來的。
- 核對方式（2026-11-30）：以 SHA-256 比對 `results/reports/` 中的同名檔，**全部 12 張圖都與本機報告輸出逐位元相同**。

## 來源報告（本機，不進版控）

| 報告目錄 | 產生工具 | 合併的 run | 檔案時間（台灣時間） | 量測基準 commit |
| --- | --- | --- | --- | --- |
| `results/reports/glove-100-angular/` | `benchmarks/report.py` | 8 個 GloVe formal run（0 個被排除的 run） | 2026-11-30 16:10:15 | `61ceae1` |
| `results/reports/simplewiki-embeddinggemma2-100k/` | `benchmarks/report.py` | 4 個文字 formal run（0 個被排除的 run） | 2026-11-30 16:10:16 | `61ceae1` |
| `results/reports/quant-glove/` | `benchmarks/quant_report.py` | 5 個 GloVe 的 C formal run；Core 對照 run 4 個 | 2026-11-30 16:10:17 | `61ceae1` |
| `results/reports/quant-text/` | `benchmarks/quant_report.py` | 5 個文字的 C formal run；Core 對照 run 4 個 | 2026-11-30 16:10:17 | `61ceae1` |

- 全套 22 份正式 run（Core 12 份、Advanced C 10 份）都在乾淨 commit `61ceae1`、協定 `008-v5`、Apple 原廠 140W USB-C 變壓器、高效能電力模式（`powermode 2`）下完成；產生 Advanced C 報告時僅將 `benchmarks/quant_report.py` 的 `CORE_RUNS` 更新為對應的 4 個 Core run ID。
- 合併的 run（各報告的 `report.json`）：
  - GloVe：`20261129T164250Z-formal`、`20261129T174135Z-formal`、`20261129T183024Z-formal`、`20261129T190700Z-formal`、`20261129T194337Z-formal`、`20261129T201130Z-formal`、`20261129T205659Z-formal`、`20261129T210859Z-formal`；excluded：（無）。
  - 文字：`20261129T222531Z-formal`、`20261129T235809Z-formal`、`20261130T011828Z-formal`、`20261130T015140Z-formal`；excluded：（無）。
  - C 的 GloVe：`20261130T040442Z-formal`、`20261130T043400Z-formal`、`20261130T045627Z-formal`、`20261130T051857Z-formal`、`20261130T053133Z-formal`。
  - C 的文字：`20261130T054403Z-formal`、`20261130T060832Z-formal`、`20261130T062630Z-formal`、`20261130T064427Z-formal`、`20261130T065715Z-formal`。
  - C 的 Core 對照（兩份 C 報告相同）：`20261129T164250Z-formal`、`20261129T174135Z-formal`、`20261129T222531Z-formal`、`20261129T235809Z-formal`。

報告本身的 SHA-256（供核對其他文件引用的數字出自哪一版報告）：

| 檔案 | SHA-256 |
| --- | --- |
| `glove-100-angular/report.md` | `ebed56df5ea66748e7debddf7bcb8880334fe61b1011b7ac087aa00565a0a8b4` |
| `glove-100-angular/report.json` | `91b20afd60100c082cd4af6cf0f8885148589b67788808be36e3de33586f8373` |
| `simplewiki-embeddinggemma2-100k/report.md` | `4cfb93503175f3dad8132b442299b82deb4cc375173d647e8141f75e10263e54` |
| `simplewiki-embeddinggemma2-100k/report.json` | `ee419c2ef34985178102340eb0e7a8b75da7e4a0155b6391ce2b601834928398` |
| `quant-glove/report.md` | `7ecf2da00961b263cdb9e734b9537043197a00aa6fb508da04475ada0c57cce1` |
| `quant-glove/report.json` | `30e21913df4475cd67c5216e6f8bb292fd8ff4fa371886879a6169ffc9517bc6` |
| `quant-text/report.md` | `0bfef3caac1d8a4d83b5653afb085bcdfa4a73e00fd5bd1b34971e1e0fcc7a26` |
| `quant-text/report.json` | `9fcce7801d82287622c07636eae40bab62ad9402318c2b334ddf08e530900dae` |

## 每張圖

「本機報告輸出」一欄是 `results/reports/` 中的同名檔；「相同」表示兩者的 SHA-256 逐位元相同。

### Core：`glove-100-angular/`

| 圖 | SHA-256 | 本機報告輸出 | 工具 | 量測基準 commit |
| --- | --- | --- | --- | --- |
| `frontier_n100000.png` | `ca1185f2023624faf5ffaac768f2e7a4f85fa2cc63e2c1e55277a09f69a25c44` | `glove-100-angular/frontier_n100000.png`：相同 | `report.py` | `61ceae1` |
| `recall_vs_ef_n100000_m16_efc200.png` | `d7b41c8424031f7c2fe08be3a5e080acbe7d13809c7d112ef20eaa3307af54ce` | `glove-100-angular/recall_vs_ef_n100000_m16_efc200.png`：相同 | `report.py` | `61ceae1` |
| `scaling.png` | `0cb0022cd14b8a91c82824b3279c4544f9fb6efe76792c90effc687a4f297ca0` | `glove-100-angular/scaling.png`：相同 | `report.py` | `61ceae1` |

### Core：`simplewiki-embeddinggemma2-100k/`

| 圖 | SHA-256 | 本機報告輸出 | 工具 | 量測基準 commit |
| --- | --- | --- | --- | --- |
| `frontier_n100000.png` | `4cc44a1dca0fdca748dff4dc1028cc5ab6b73c788f86e3d85c3cfa7274c5f5bc` | `simplewiki-embeddinggemma2-100k/frontier_n100000.png`：相同 | `report.py` | `61ceae1` |
| `recall_vs_ef_n100000_m16_efc200.png` | `249f4f2550a22b7e09f10afa10f6aa058a3b4de4fe79f7437849c90d17aab580` | `simplewiki-embeddinggemma2-100k/recall_vs_ef_n100000_m16_efc200.png`：相同 | `report.py` | `61ceae1` |
| `scaling.png` | `11d58f76bc8b604e1384017a4e6ae0faa017bd6d10e77be3c4699f38bf903eef` | `simplewiki-embeddinggemma2-100k/scaling.png`：相同 | `report.py` | `61ceae1` |

### Advanced C：`advanced-c/`

| 圖 | SHA-256 | 本機報告輸出 | 工具 | 量測基準 commit |
| --- | --- | --- | --- | --- |
| `glove/recall_qps.png` | `564683133197dd592188a1f2afc738497c9df098bf1aee33cbea8f9b98ffc7c5` | `quant-glove/recall_qps.png`：相同 | `quant_report.py` | `61ceae1` |
| `glove/quant_frontier_0.95.png` | `ecac1da5f91f67497f35b326ee0804c6ada26f199f4e45eb84c44a541fac3367` | `quant-glove/quant_frontier_0.95.png`：相同 | `quant_report.py` | `61ceae1` |
| `glove/profile_breakdown.png` | `f9bea397697ee1c86ceae1dfbcdd541b35ec39ba68ab410a9c54ec71de5f0073` | `quant-glove/profile_breakdown.png`：相同 | `quant_report.py` | `61ceae1` |
| `text/recall_qps.png` | `239e9b23f574aae3bd6804c15b354246e9066976a52f4731f45b84a96993fa68` | `quant-text/recall_qps.png`：相同 | `quant_report.py` | `61ceae1` |
| `text/quant_frontier_0.95.png` | `4af2b9b6071a4dea9ce421137d2164ff08ea028b354766fec60586cb1acb6b53` | `quant-text/quant_frontier_0.95.png`：相同 | `quant_report.py` | `61ceae1` |
| `text/profile_breakdown.png` | `1e0c7c19c45bb910268efbae8bde8f26f2b74e42f35b2b306afb38540298bab3` | `quant-text/profile_breakdown.png`：相同 | `quant_report.py` | `61ceae1` |

## 讀圖時的限定

判定以報告與 decision 為準。

- **所有圖都排除被標記的點**（與主要讀值相同；數字以報告的表為準，010 §2：不內插）。本套量測中，Core 的原始順序格點與 Advanced C 的全部 10 個 run 都沒有任何被標記的點。
- **Core 的 frontier 圖**：Gate 條件 3「同 recall 下與 hnswlib 有差距」依事先登記的 [015](../decisions/015-gate-evidence.md) 讀法**不成立**。來源是兩份 Core 報告的「Gate 讀值」一節：
  - GloVe：主要目標 0.95 為「在 ef 梯子的量化範圍內，無法區分」（`within_quantization`）；0.90 為「不確定」（`uncertain`）；0.99 為 `within_quantization`。
  - 文字：三個目標都是 `within_quantization`。
  - 這裡的 quantization 指 ef 梯子的解析度，與 Advanced C 的 vector quantization 無關。
  - 進入 Advanced C 是專案作者依 SPEC 特例的決定，不代表 Gate 通過（[docs/results.md](../results.md) §5）。
- **GloVe 的 `scaling.png` 涵蓋全部三個規模（n = 100k、300k、1,183,514）**：三個實作在所有規模都沒有被標記的 build，全部具有主要讀值。
- **Advanced C 的 `quant_frontier_0.95.png`**：
  - 事先登記的 quantization frontier 判讀（[019](../decisions/019-advanced-c-vector-quantization.md) §6；兩份 C 報告的完整判定表，見 [docs/results.md](../results.md) §6.7）：
    - S 對 F：GloVe 0.90 為 `sq8_faster`、0.95 為 `within_quantization`；文字 0.90 與 0.95 都是 `within_quantization`。
    - Q 對 P：GloVe 0.90 與 0.95 都是 `fp32_faster`；文字 0.90 與 0.95 都是 `within_quantization`。
  - 看到結果之後的描述（**不是判定**），數字取自兩份 C 報告的「讀值 1：frontier」：
    - GloVe 圖上（0.95），S（2,418 QPS、M_014 74.0 MiB，ef 384）與 F（2,418 QPS、102.2 MiB，ef 304）在各自最小達標 ef 的 QPS 相同、M_014 更小（各 5 builds）。
    - 文字圖上（0.95），S（2,034 QPS，ef 64）比 F（2,304 QPS，ef 48）慢，M_014 從 319.4 降到 99.6 MiB（各 5 builds）。
  - C1（F − S 與 P − Q 的 M_relief 差是否與理論值 Δ_theory 一致；M_relief 只是診斷，主要指標是 M_014）：兩個資料集共四組配對、16 個 seed 觀測值都在容許範圍內，全部判為一致。
- **Advanced C 的 `recall_qps.png`**：絕對 QPS 不與 Core 的圖直接比較（格點與執行批次不同）。C6（只描述）是 C 中 R 的 QPS 除以 Core rust-hnsw seed 1 的 QPS：文字為 0.997–1.001，GloVe 為 0.981–1.400。
- **Advanced C 的 `profile_breakdown.png`**：seed 1 在 e\* 的每 query 時間分解（F 對 S）。
  - 時間分解是取樣 profiler 依 019 §8 事先固定的分類規則所做的歸屬，是觀察，不是介入實驗。
  - H1d（profiler，seed 1）判為**一致**：GloVe κ = 0.8162（< 0.95，同時 ν = 0.7634 < 0.90 顯示 cache spillover），文字 κ = 0.9049（落在 [0.90, 1.10] 內，ν = 1.0077 也在 [0.90, 1.10] 內）。
- **Advanced C 的整體判定**（完整判定表）：H1 前提、H1a、H1b、H1c 與 **H1 整體全部成立**（H1d 一致）；H2 GloVe、H2 文字與 **H2 整體全部成立**；C1–C8 一致性檢查（除只描述的 C6 外）全部一致。
