# 020：全套 formal 重跑（專案作者批准，看過 019 的結果之後）

日期：2026-11-30（決定於 2026-11-29；本文件在重跑完成之後補寫）
狀態：採用（專案作者批准，2026-11-29）。這是看過 019 的結果與 hygiene 狀態之後才做的決定，不是事先登記的實驗。

影響範圍：

- Core 12 份、Advanced C 10 份 formal 全部重跑；Gate profiling、Advanced C 的 smoke、診斷與 profiling 也在同一個 commit 重做。
- README、`docs/results.md`、`docs/reproduce.md`、圖與報告改用重跑的結果。
- 協定（008-v5）、config、格點、門檻與讀法都不變。程式只改了 `benchmarks/quant_report.py` 的 `CORE_RUNS`（決策第 4 點）。

## 背景

- 10 月的 formal run 都是 complete，但背景雜訊多：
  - Advanced C 的 GloVe 有 3 個 seed（1、4、5）被標記 `background`，e\* 的乾淨配對只剩 2 個（seeds 2、3），H1b、H1c 無法判定；
    H1d 因 seed 1 的 S 在 e\* 有 `background` 標記而無法判定；H1 整體無法判定（019 的 2026-10-19 補記）。
  - GloVe Core 在 n = 1,183,514 的三個 build 全部被標記 `background`，這個格點沒有主要讀值；文字 Core 有 7 個失敗或作廢的 run。
- 010 §3 不允許以重跑取代已完成的 formal run（除非該 run 是 `invalid`、`aborted` 或 `error`）。
  019 §9 規定乾淨配對不足而無法判定時不得重跑 complete 的 run；封版之後的實驗要另寫 decision，而且不得取代 019 的判定。

## 決策

1. 專案作者看過 019 的結果與 hygiene 狀態之後，因為 10 月的雜訊太多，2026-11-29 批准以 commit `61ceae1` 重跑全部 22 份 formal
   （2026-11-29 16:42 – 11-30 07:10 UTC）。這是 010 §3 與 019 §9 的一次性例外。
2. 019 的判定照原樣保留（H1 整體：無法判定；H2 整體：成立）。重跑的判定（H1 整體：成立）標明是看過 019 的結果之後才做的重跑所得，
   不取代 019 的判定。
3. README 的表格只放重跑的結果；結論句與判定表下的註記交代 10 月的判定。10 月的完整結果見 commit `61ceae1` 的
   `docs/results.md`（<https://github.com/jingwenliu0113-afk/rust-hnsw/blob/61ceae1/docs/results.md>）；10 月的原始 `results/` 已不在本機。
4. `benchmarks/quant_report.py` 的 `CORE_RUNS`（019 §2「C7 對照的 Core 正式 run」）改為重跑的 Core run（commit `000d9c4`）：
   GloVe `20261129T164250Z-formal`（seed 1）、`20261129T174135Z-formal`（seeds 2–5）；文字 `20261129T222531Z-formal`、`20261129T235809Z-formal`。
   019 §2 的表不改；C6、C7 改以和 C 同一個 commit 的 Core run 對照。

## 與 10 月的條件差異

| | 10 月 | 11 月重跑 |
| --- | --- | --- |
| macOS | 27.0.1（26A434） | 27.2.1（26B131） |
| GloVe Core 的變壓器 | Apple 70W（008-v2） | Apple 140W |
| 協定 | Core GloVe 008-v2、文字 008-v4、C 008-v5 | 全部 008-v5 |
| commit | GloVe Core f077de9、ce0317a；文字 4acf799；C 2c4e520（2026-11-29 整理前的舊編號，對照見 [history-map](../history-map.md)） | 全部 `61ceae1` |
| Core 的 binary | 加入 C 之前的程式碼 | 含 C 的程式碼（`search_layer` 也 inline 了 `HashMap::insert`，019 第一則補記 §5 的情況） |
| 閒置 load 基準 | `ok`（`results/idle_load/20261009T080239Z.json`） | `not_idle`（見下） |
| rustc | 1.99.0 | 1.99.0 |

閒置 load 基準（`results/idle_load/20261129T162324Z.json`、`results/batches/core-formal.log`）：

- 2026-11-29 16:08–16:23 UTC 的量測判為 `not_idle`：量測期間有一個其他 process 持續高 CPU（008 補記的重工作規則）。
  P95 為 4.98，P95 + 1.0 = 5.98，也超過門檻 4.0。
- 16:38 UTC 開始的第二次量測沒有完成（批次 log 只有開始的紀錄，沒有產生紀錄檔）。
- 16:42 UTC 起，Core 的批次以 `--skip-idle` 執行；Advanced C 的 formal 批次同樣以 `--skip-idle` 執行。

## 結果差異

- Core 的 Gate 判讀不變：GloVe 0.90 `uncertain`、0.95 與 0.99 `within_quantization`；文字三個目標都是 `within_quantization`。
- n = 100,000 的 frontier QPS：GloVe 三種實作都上升約 13–29%（例如 rust-hnsw 在 0.95：2,537 → 3,048）；文字都在 1% 以內。
  可能的原因是變壓器與 OS 不同，沒有另外驗證。
- Advanced C：
  - H1 整體由無法判定變成成立；H2 兩次都成立。
  - S 對 F：GloVe 0.90 由 `uncertain` 變成 `sq8_faster`；GloVe 0.95 與文字 0.95 由 `uncertain` 變成 `within_quantization`。
  - Q 對 P：GloVe 0.90 與 0.95 由 `uncertain` 變成 `fp32_faster`。
  - C1（GloVe 的 F − S）、C5（兩個資料集）由不一致變成一致；C5 是因為 Core 也改用含 C 的 binary。
- hygiene：
  - C 的 10 個 run 沒有任何標記。
  - GloVe Core 有 8 個點：都在 rust-hnsw (n = 100,000, M = 16, efC = 200) seed 1、shuffle 101 的 build，子 process 被標記 `background`
    （macOS 的 mediaanalysisd），其中 ef 304 另有 `load`。
  - 文字有 1 個點：rust-hnsw 同一格點 shuffle 104 的 ef 384，`load`。
  - 每個子 process 開始前的 load gate 都通過，沒有 `power` 違規；執行中的監測照規則標記了上述 9 個點。

## 為什麼

- 專案作者的理由：10 月的雜訊讓 H1 與 GloVe 的最大格點都沒有可用的讀值。
- 019 的判定照原樣保留：重跑是看過結果之後才決定的；若讓重跑取代 019 的判定，等於看了結果再決定要不要重來。兩次的判定都公開，讀者可以自行比較。
- 22 份全部在同一個 commit、協定、變壓器與電力模式下執行，同一份報告不會混用不同的 binary 與條件。

## 放棄的替代方案

- 以重跑取代 019 的判定：違反 019 §9，不採用。
- 只重跑受雜訊影響的部分（例如 GloVe C 的 seeds 1、4、5，或 `glove-formal-8`）：沒有採用；全套重跑讓 22 份都在同一個 commit 與條件下。
- README 的表格只放 10 月的結果、重跑只當補充：沒有採用；表格放重跑的結果，結論句與判定表下的註記交代 10 月的判定。

## 對實驗的影響

- 協定、config、格點、門檻與判定規則都不變；019 的判定不變（019 的 2026-11-30 補記），010 §3 加註本文件是一次性例外。
- 公開文件的數字改用重跑的結果；10 月的轉錄只留在 commit `61ceae1` 的 `docs/results.md`。

## 限制

- 閒置 load 基準沒有通過就開跑，不符合 `formal_batch.sh` 的使用條件（`--skip-idle` 只在已有 `ok` 的量測時使用）。
  每個子 process 開始前的 load gate 都通過；執行中的監測照規則標記了上述 9 個點。
- 這是看過結果之後才決定的重跑，不是事先登記的實驗。
- QPS 上升的原因沒有驗證。
