# Commit 編號對照（2026-11-29 倉庫整理）

2026-11-29 公開整理倉庫時改寫了 Git 歷史，移除了僅供本機使用的工作檔與提交尾註。所有 commit 的時間都沒有改變，
但 commit 編號因此改變。本檔列出舊文件引用的舊編號所對應的新 commit。

- 其他變動：無。
- 驗證：以 author 時間、committer 時間加標題配對 70 組 commit，沒有重複配對；除上述變動外，檔案內容逐位元相同。
- 沒有對應新 commit 的 11 個 commit，只改了被移除的工作檔。

| 舊 | 新 | 標題 | 引用處 |
| --- | --- | --- | --- |
| 2c4e520 | `4950791` | docs: record the Advanced C correctness smoke (019 §9 step 6) | [019](decisions/019-advanced-c-vector-quantization.md) 2026-10-19 補記 §1；[020](decisions/020-full-formal-rerun.md) |
| 3b69923 | `2066a8b` | docs: record the Advanced C implementation, review and premise check (019 addendum) | 019 的 2026-10-17 第二則補記 |
| 4acf799 | `8271eae` | feat(benchmarks): allow the Apple 140W adapter and compare only the profiled code (decision 018, protocol 008-v4) | 019 §2、2026-10-17 第一則補記 §5；020 |
| 5af774d | （沒有新 commit） | docs: note the report-figures branch in NEXT | 019 的 2026-10-17 第一則補記 §5 |
| 7a8c86a | `96d1f24` | docs: pre-register the Gate evidence reading and Gate profiling (decision 015) | [015](decisions/015-gate-evidence.md) |
| 888f3f7 | `7386f3e` | fix(benchmarks): put the C plot description on its own title line | 019 的 2026-10-19 補記 §2 |
| 9cfc35f | `4e8f9f2` | test: pin Core FP32 search output and file bytes before Advanced C (019 §9 step 2) | 019 的 2026-10-17 第一則補記 §1、§5 |
| dca22c9 | `f395df7` | feat: implement Advanced C, vector quantization (decision 019 §4) | 019 的 2026-10-17 第一則補記 §1、§3、§5 |
| e30784d | `aa02ea6` | feat(scripts): add a probe comparing Core machine code across commits | 019 的 2026-10-17 第一則補記 §1、§3 |
| f077de9 | `72b3531` | fix(benchmarks): sample background CPU during children and harden the formal-run conditions (014 addendum) | 015；019 §2、2026-10-17 第一則補記 §5；020 |
| 4c5cbc2 | `7de39ee` | docs: pre-register Advanced C, vector quantization (decision 019) | `tests/test_core_golden.py` 的註解 |
| ce0317a | （沒有新 commit） | docs: resume the formal runs after the user's pause | 020；commit `61ceae1` 的 `docs/results.md`（10 月的 run 表） |
