# RecLab 交接文件（給接手的 Claude）

更新：2026-12-17 · 程式碼狀態對應 commit `76cd587`；本文件在下一個 commit 才加入 repo（兩者都在 `origin/main`）。

---

## 1. 使用者與專案背景

- 使用者用**繁體中文**溝通。他是 NYCU「巨量資料分析技術與應用」（Fall 2026）**第 1 組**的成員。
- 原本的課堂專案叫 **When Popularity Moves**：在時間切分下，熱門度會漂移，DDC（KDD 2026）的去偏優勢因此消失。組內提出的方法是 TRP 和 C-TRP。
- 使用者要求把網站改成 **RecLab：開放的推薦演算法評測平台**。目標是讓任何人（寫論文的研究者、做產品的團隊）都能帶自己的演算法進來，在固定的協定與指標下評比，並由後台報表分析演算法的優勢和劣勢。原專案變成平台上的 Case study。
- 時程：
  - 影片、投影片、題目登記表單：12/22 23:55 截止（E3）。
  - Demo：12/23，第 1 組 10:10 第一個上場。
  - 課程明訂 **AI 幻覺會扣分**，所以網站上每個數字都必須真的算過、可以追溯來源，絕不能編造。
- Repo：https://github.com/Rewrite-StarrySky/bigdata_project （公開）。本機路徑：`C:\DATA\巨量資料\when-popularity-moves`；Linux 機器上是 `~/data/bigdata_finalproject/bigdata_project`，組內資料在 repo 內的 `demo_handoff/`、Tmall 檔在 `final/`（都已 gitignore，執行時加 `--handoff demo_handoff`）。

## 2. 使用者已確認的決定和限制（務必遵守）

- **指標只用該領域論文常用、有出處的，不可自創。** 組內自訂的 TailRecall、HeadGap 只能出現在 Case study 頁。
- **接入方式**：主要是上傳推薦清單（`user,item,rank`，使用資料集原始 ID），另有 Python 工具 `reclab.py`。網頁內的 JS 外掛編輯器列為第二階段。
- **排行榜只在本機比較**：使用者的 runs 存在瀏覽器的 IndexedDB，不做公開提交。
- **資料集**：組內原本的資料（ML-1M、Douban），加上常用的公開資料集。原始資料由使用者自己從官方下載，平台不轉發。ML-1M 的授權禁止轉發。
- **Douban 是內部 track**，要等組員確認來源和授權後才能對外宣稱可重現。
- **不再使用電影資料當網站主題**：已移除 TMDB 和海報功能。
- **推送**：使用者之前授權過「直接推上去即時更新」，但他最新的指示是「**先停在這裡**」。下次要推送前，先問使用者。
- 隱私：commit 作者使用 `Rewrite-StarrySky <Rewrite-StarrySky@users.noreply.github.com>`，絕不把使用者的 email 放進任何外部請求。
- 下載檔案前，先說明檔名、來源和大小，等使用者同意。**不可關閉憑證檢查。**
- GitHub Pages 和其他帳號設定由使用者自己操作，帳密也由使用者自己輸入。

## 3. 環境（Windows 11，PowerShell 5.1；也有 Git Bash）

| 用途 | 路徑 |
|---|---|
| Python venv（numpy、pandas、scipy） | `C:\Users\runru\AppData\Local\Temp\claude\s\594482581718\scratchpad\venv\Scripts\python.exe` |
| Node v26.15.0（免安裝版，SHA256 已驗證） | `C:\Users\runru\AppData\Local\Temp\claude\s\594482581718\scratchpad\node\node-v26.15.0-win-x64\node.exe` |
| git | `C:\Program Files\Git\cmd\git.exe`；推送前設 `GCM_INTERACTIVE=never`，憑證已存在認證管理員 |
| 組內交接資料（唯讀） | `C:\DATA\巨量資料\demo_handoff\demo_handoff`（`data/`、`runs/`、`src/`） |
| 官方原始資料（尚未取得） | 預期位置 `C:\DATA\巨量資料\datasets\ml-1m\ratings.dat`、`...\ml-100k\u.data` |

- **PyTorch 和 sklearn 被 Smart App Control 擋住**，所以 Python 端只能用 numpy。`pipeline/common.py` 是把 `src/` 移植成 numpy 的版本。
- winget 無法用使用者範圍安裝 Node，所以改用免安裝版。
- GroupLens 的下載在命令列會出現憑證錯誤（unable to get local issuer certificate），瀏覽器窗格也下載不了。必須請使用者用自己的瀏覽器下載。
- 本機網頁伺服器：`python -m http.server 8765 --bind 127.0.0.1 --directory docs`。目前沒有在執行，需要時再啟動。
- Bash 工具裡的 `grep` 會出現 Permission denied，改用 Grep 工具或 PowerShell。
- 暫存目錄（scratchpad）可能被系統清掉；如果 venv 或 Node 不見了，要重新建立（Node 需要先取得使用者同意才能下載）。

## 4. 程式架構（commit 76cd587）

```
docs/                     GitHub Pages 根目錄
  index.html, app.js, style.css    單頁網站：前台 4 頁 + 後台 Workspace 6 頁
  lab/data.js      解析（ML .dat/.data/.csv、一般 CSV、已切分檔）、協定 A/B/C、checksum（SHA-256）、資料剖析與漂移分析
  lab/core.js      CSR、topK、16 個指標（METRICS 含定義和出處）、caseStudyMetrics、讀取提交檔、
                   timeSteps、userGroups、exposureByDecile、analyze、fingerprint、truthTailShare
  lab/stats.js     成對 t 檢定、Wilcoxon（常態近似）、Holm 校正、bootstrap CI
  lab/algos.js     Random、MostPop、RecentPop、ItemKNN、iALS、EASE（品項數 ≤ 5000）、xQuAD 重排序（binary、smooth）
                   每個演算法都有 card（設計上的優缺點和參考文獻）及調參網格
  lab/report.js    assess()：依固定規則產生「實測」的優勢和劣勢，每條附數字和 p 值；另有 compareMany、pareto
  lab/store.js     IndexedDB 儲存使用者的 runs，可匯出或匯入 JSON
  lab/worker.js    Web Worker：載入資料、跑演算法、為提交的清單評分、提供 Inspector 資料
  lab/zip.js       用 DecompressionStream 解 GroupLens 的 zip
  data/tracks/index.json, <track>/track.json + peruser.f32    參考排行榜（ml-1m.A、douban.A）
  data/evidence.json        Case study 用（H1 漂移、Tmall、final 表）
reclab.py                 Python 工具：split / evaluate / write_submission / topk_lists，規則與網頁相同
pipeline/
  lab_build.mjs   --check（引擎閘門）、--refs <tracks>（調參並產生參考結果）、--repro（重現閘門）
  lab_test.mjs    單元測試（38 項）
  group_lists.py  把組內的推薦清單輸出成提交檔，寫到 pipeline/cache/group_lists/（不 commit）
  lab_crosscheck.py  reclab.py 和 JS 引擎的交叉驗證
  common.py, export.py, evidence.py, find_head_ties.py   numpy 移植版和舊的驗證工具（引擎閘門會用到）
```

- 指標定義：
  - NDCG 用二元相關度，IDCG 依 min(|T|, K) 計算。
  - 長尾 Γ 的定義：依訓練互動數由高到低累加，占訓練互動前 80% 的品項是短頭，其餘為長尾（Abdollahpouri 2019）。
  - Novelty = log2(|U| / k_i)（Zhou 2010）。
  - Personalization = 1 − 共同品項數 / K，對所有使用者兩兩平均。
- 使用者分群（只用來切片，不是指標）：
  - 活躍度：依訓練互動數分三等分。
  - 口味：niche / diverse / blockbuster = 依短頭占比排序的後 20%、中間 60%、前 20%（Abdollahpouri 2021）。
- 參考結果的設定：在 valid 上以 NDCG@20 調參，再用 train+valid 重新訓練後評估 test。`peruser.f32` 只存 @20 的所有指標，以及 NDCG 和 Recall 的 @10、@50。
- 使用者載入的資料會用 `fingerprint`（各項筆數）比對參考 track。比對成功時，使用者的 runs 會逐位使用者和參考結果做成對檢定。

## 5. 已驗證

- 引擎閘門 `node pipeline/lab_build.mjs --check`：組內 23 份清單用新引擎重算，和 Python 結果的最大差距是 5×10⁻⁷，PASS。
- 單元測試 `node pipeline/lab_test.mjs`：38 項全部通過。t 檢定和 Wilcoxon 的 p 值與 scipy 一致。
- 瀏覽器實測（1280×720）：
  - 載入組內 ML-1M 已切分檔後，統計數字和組內 stats.json 相同。
  - 上傳 TRP 清單後評分正常，NDCG@20 為 0.2790，報表各區塊都正常顯示。
  - MostPop 在網頁算出的結果和 Node 相同（NDCG@20 0.2357）。
  - Inspector 正常。
  - console 沒有錯誤（Case study 的 bug 修正後）。
- 最終建置選出的最佳參數，除了 Douban iALS 的 α = 2 剛好在網格上限之外，都在網格內部。前一次網格範圍到 10 時，也是 α = 2 勝出。
  - ML-1M：RecentPop share=0.1；ItemKNN k=1000, shrink=100；iALS reg=100, α=0.25；EASE λ=20000。
  - Douban：RecentPop share=0.01；ItemKNN k=2000, shrink=0；iALS reg=100, α=2。
- 重要發現：時間切分下 RecentPop 很強。ML-1M 的 test NDCG@20 為 0.2648，高於所有個人化基準。

## 6. 尚未完成（依優先順序）

1. ~~交叉驗證在 Douban 中斷~~ **已修正（2026-12-17）**：原因是 `reclab.load_split` 在迴圈裡每圈都呼叫 `unique()`（O(n²)），Douban 會卡住數十分鐘。改成只算一次後，`lab_crosscheck.py` 在 ML-1M 與 Douban 共 234 個值通過（最大差距 2.4e-14，約 25 秒）。`run()` 失敗時現在會印出 node 的 stderr。
2. ~~在瀏覽器把最終版走一遍~~ **已完成（2026-12-17）**：發現 `docs/app.js` 在 commit 41e81d2 被存成 Big5 亂碼（UTF-8 被當 CP950 讀再存回；`·`→`繚`、`—`/`→`/`…` 變成 `??` 並吃掉後一個字元），整個網站卡在 Loading。已依上下文和舊版 83d3d21 的用字還原。之後在 Windows 上**不要用 PowerShell 5.1 的 Get-Content/Set-Content 改檔**（預設編碼不是 UTF-8）。還原後實測：前台四頁、載入 ML-1M 切分檔（統計與 stats.json 相同）、上傳 TRP 清單（NDCG@20 0.2790）、報表、Case study（diagnostics 表、Tmall time/random 切換）、Inspector 都正常，console 無錯誤。
2b. **介面改版（2026-12-17）**：使用者要求淺色主題、像數據分析平台、更多圖表。改成左側導覽列 + 白色卡片的淺色版面；圖表配色用 dataviz 參考色盤前三色（#257de0 / #f47230 / #00b894，已用驗證腳本檢查）加灰色；新增：總覽的基準 NDCG 排名圖（含 95% CI）與準確度-長尾散布圖、Benchmarks 的切分組成與調參點圖、排行榜的排名圖與散布圖、Runs 的排名圖、報表的 @K 曲線、逐使用者 NDCG 分布、顯著性熱圖、Case study 的 Tmall 長條圖與 TailRecall 圖。散布圖把 Random 移出（APLT≈0.67 會壓扁其他點），圖下有註明。所有圖都有 hover 提示。
2c. **使用手冊與導覽（2026-12-17）**：新增 Getting started 頁（三種使用路徑、資料下載、提交檢查清單、報表解讀、錯誤訊息對照、FAQ；錯誤訊息逐字取自 core.js / worker.js / zip.js / algos.js），首次造訪自動播放 8 步互動導覽（localStorage `reclab.tour` 記錄已看過，頂部 Tour 按鈕可重播），工作區空狀態改成有按鈕的引導提示。改錯誤訊息時記得同步更新手冊的對照表。
2d. **中英雙語（2026-12-17）**：頂部小地球按鈕（下拉選 English／繁體中文）切換，預設依瀏覽器語言，選擇存在 localStorage `reclab.lang`；切換時就地重繪，已載入的資料不會消失。`docs/i18n.js`：`tr(en, zh)` 給 app.js 動態文字；`ZH` 字典以英文原文為鍵，自動替換 index.html 的固定文字（文字節點與 placeholder/title）；含連結的段落用 `data-zh`；新手指南有完整中文副本（`data-l="zh"`，錨點 id 加 `-zh`）。指標定義（METRIC_ZH）、演算法卡片（CARD_ZH）、引擎錯誤訊息（trMsg 依樣式比對）都在 i18n.js；`lab/` 引擎維持英文，`report.js` 的 assess() 多收 tr、T 兩個參數。**新增或修改英文文字時要同步補中文**，否則中文模式會顯示英文。
2e. **全系統測試與修正（2026-12-17）**：自動檢查（單元測試、引擎閘門、交叉驗證）全過；瀏覽器把資料載入（含錯誤檔、協定 A/B、自訂資料）、6 個內建方法、14 種提交檔、報表、匯出、匯入、逐使用者檢視、導覽、雙語、手機版面都走過一遍，內建方法的分數都和參考值相同。修正：執行被存到「目前選的」評測軌而不是資料所屬的評測軌（現在會暫停執行並提供切換按鈕）；匯入的 JSON 未檢查就放進 innerHTML（可注入 HTML，現在 store.js 的 fromJSON 只保留格式正確的欄位，並要求指標完整、使用者數相符）；排行榜缺值的列排在第一名；改 K 後排序要點兩次；欄位組切換仍用 NDCG 排序；調過的參數離開頁面就被重設；執行中回到頁面按鈕會恢復可按；進度條從 70% 跳回 0%；匯出 CSV 名稱含引號會壞、中文名稱的檔名被吃掉；切到沒有執行的評測軌時匯出會拿到舊報表；有 xQuAD 執行時 MostPop 下限可能比到重排序版本；APLT 為 0 時報表出現兩條重複敘述；「優勢流失」用在本來就落後的情況；逐使用者檢視取消全部勾選會自動勾回、改成「差異最大」排序不會跳到第一位；報表分頁預設開的不是最新的執行；提交檔的值有引號（"3","965","1"）會整份被拒；英文模式殘留「（你的）」等中文。
   - **語法檢查要用 `node --input-type=module --check < 檔案`**：一般的 `node --check` 不會把檔案當 ES module 解析，曾漏掉一個只有瀏覽器會報的語法錯誤。
   - **Demo 時間**：見 2f（iALS、EASE 已加速）。
   - 測試用的檔案在 `docs/_localtest/`（已被 .gitignore 排除，不會推送）。
2f. **剩下 5 項修正（2026-12-17）**：
   - **xQuAD**：原本候選池只有前 100 名，在 ML-1M 上 iALS 前 100 名平均 0 個長尾品項（前 1,000 名約 190 個），所以 λ=0.25/0.5 完全沒有效果。現在候選池 1,000、參考結果報告 λ = 0.5、0.75、0.9（λ 是取捨，不在驗證集上用準確度調，否則永遠選改動最小的值），表單預設 λ = 0.9。重建了 ml-1m.A 與 douban.A 的參考結果；其他方法的清單和之前完全相同。
   - **速度**：EASE 的反矩陣改成 Cholesky 後解單位向量的下三角系統並只讀連續記憶體（結果清單和舊版逐位相同），瀏覽器內約 90 秒 → 約 20 秒；iALS 每個半步把列分給多個 worker（`lab/pool.js`、`lab/ials_worker.js`，和循序版共用 `ialsRows`，結果相同），瀏覽器內約 55 秒 → 約 7 秒。巢狀 worker 不能用時會自動退回循序版。執行中顯示預估剩餘時間，表單下方顯示上次在這個瀏覽器的訓練時間。
   - **顯著性**：報表的「實測優勢與弱點」改用下方比較表的同一組 Holm 校正 p 值（`assess` 的 `family` 參數），兩處判定一定一致。比較表包含使用者自己的執行，所以執行越多，校正越嚴格。
   - **片名**：載入切分檔時，可以一起放一個檔名結尾為 `titles.csv` 的檔案（欄位 `item,title`，例如組內的 `data/ml1m_item_titles.csv`），逐使用者檢視就會顯示片名；沒有時會顯示說明。
   - **個案研究**：Tmall 的指標說明已翻譯。
2g. **公平性指標、協定 C、ML-1M · B（2026-12-18）**：
   - 新增 PopRSP、PopREO（Zhu, Wang & Caverlee, SIGIR 2020；分組和 Elliot 相同：80% 互動的熱門品項 vs 長尾）與 UGF（Li et al., WWW 2021：訓練互動數前 5% 使用者 vs 其餘的 NDCG 差距），都是越低越公平；指標共 16 個。排行榜多「公平性」欄位組。單元測試 43 項；`lab_crosscheck.py` 291 個值通過（Python 版照 Elliot 原始碼另寫）。重建了 ml-1m.A、douban.A 的參考結果，舊數值逐位不變。
   - 協定 C：每位使用者最後一筆互動為 test、前一筆為 valid（leave-last-out），資料頁可選；沒有參考評測軌。
   - ML-1M · B（隨機切分）評測軌已上線：12 個內建基準方法、5,960 位測試使用者，從 GroupLens 官方 `ml-1m.zip` 建立（原檔在 `demo_handoff/datasets/`，不上傳）。**沒有課程專題的清單**：在 B、C 上重訓 MF／LightGCN／TRP／DDC 只跑完 B 的 MF（NDCG@20 0.2951，`demo_handoff/work/`、`pipeline/protocol_lists.py`，未 commit）。注意 B 上 RecentPop 只有 0.106，時間切分（A）上是 0.2648。
   - 排行榜的散布圖改成跟著排序的欄位：準確度指標放 y 軸（x = APLT），其他指標放 x 軸（y = NDCG）；越低越好的指標，Pareto 前緣往左上。
   - 指標頁與排行榜圖表標題的方向標籤改成「▲ high／▼ low」。
2h. **推薦展示分頁（2026-12-18）**：組員建議 Demo 前面要有具體的電影推薦介面。做成 RecLab 側邊欄最上面的「推薦展示」（`#display`），程式在 `docs/display/`，第一次打開才載入（約 13 MB）。
   - 引擎與資料從 commit 83d3d21 還原（`display/engine.js`、`display/data/{ml1m,douban}/`）；`display/test.html` 比對 Python 清單，1,680 份全部相同。
   - ① 平台：選使用者，「之前」一排（MF／DDC）對「之後 · Ours」一排，逐月前進；海報、熱門／冷門、熱門度小折線、本月真的看了（綠框）。右側是全體使用者累積命中與 ρ；下方 Dashboard 讀 track.json。② 熱門度在變、③ 結果。使用者預設依編號排序；改選精選排序時頁面會寫明，並有隨機使用者按鈕。2026-12-23：逐使用者對照移除 RecentPop（Dashboard 與排行榜仍列出，Douban 上它的 NDCG@20 0.0722 高於 TRP 0.0592）；Dashboard 與結果頁以 3 個 seed 平均的 NDCG@20 為主（讀 evidence.json，只有 MF 底座有），重播與其他指標是 seed 0，都有標示。
   - ρ 預設 1.0（照組員截圖）：ML-1M／MF 全體重播總命中 5,515 vs MF 5,306（+3.9%），冷門命中 1,332 vs 201；ρ=0.5 是 +11.1%、冷門 806。
   - 所有元素 id 以 `dp-` 開頭、CSS 以 `#tab-display` 為範圍，用 RecLab 的 `tr()` 與 `#tip`。
   - **TMDB 海報**：`pipeline/tmdb.py`（組內原本的程式）寫入 `docs/display/data/ml1m/tmdb.json`，目前是空占位檔，所以海報顯示成色塊加片名。使用者要自己設 `TMDB_READ_TOKEN`（themoviedb.org → Settings → API 的 API Read Access Token）再執行；金鑰不要貼進對話或 repo。有海報後頁面自動加 TMDB 標註。Douban 沒有片名，所以沒有海報。
3. **重現閘門，以及 ML-100K 的 track**：ML-1M 的重現閘門已在 Linux 機器上通過（官方原檔切出的結果和組內切分相同）。ML-100K 還要使用者下載 `ml-100k.zip`。
   - 先跑 `node pipeline/lab_build.mjs --repro`，預期 998,539 筆、5,399 位使用者、3,258 個品項、train 798,832 筆。
   - 閘門通過後，把印出的 checksum 填進 `lab_build.mjs` 裡 TRACKS 的 `checksum` 欄位，再跑 `--refs ml-1m.A ml-1m.B ml-100k.A ml-100k.B`。
   - 注意：ml-1m.A 目前是從組內的已切分檔建立的，所以 track 的 checksum 還是 null。
4. ~~GitHub Pages~~ 已開啟：https://rewrite-starrysky.github.io/bigdata_project/
5. **第二階段**：Amazon Reviews 2023、Gowalla、協定 D（逐期提交）、網頁內的 JS 外掛編輯器、ML-20M 級資料改用命令列處理。

## 7. 已知的小問題

- xQuAD 在 λ = 0.5 時仍幾乎不改變清單：ML-1M 使用者歷史裡的長尾比例平均只有約 17%，加分太小。這是方法本身的結果，所以參考結果也列了 0.75 和 0.9。
- 舊的 `pipeline/export.py` 如果不加 `--check` 執行，會重新產生舊網站的 `docs/data/<ds>/` 資料；只應該用 `--check` 模式執行。
- `demo/` 是最早的 Streamlit 版本，只保留作為紀錄。

## 8. 最後狀態

- 2026-12-18：公平性指標／協定 C／ML-1M · B 與推薦展示分頁已 commit，**尚未推送**（推送前一定先問使用者）。
- 沒有背景程序。協定 B／C 的重訓沒有在跑。
- Douban 的來源與授權仍未確認，但已在公開網站上。
- 下一步做什麼，請先問使用者。
