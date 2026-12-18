// RecLab UI languages: English (source) and Traditional Chinese.
// - tr(en, zh): inline pair for text built in app.js.
// - T(s): exact-match lookup in ZH (English is the key), for fixed labels and data labels.
// - applyStatic(): swaps the page's fixed text: text nodes and placeholder/title attributes whose text is a ZH key,
//   elements with data-zh (innerHTML), and [data-l] blocks (shown only in their language, via CSS on <html lang>).
// The lab engine (docs/lab/*.js) stays English; its messages are translated here by pattern (trMsg).

const KEY = 'reclab.lang';
let lang = (() => {
  try { const s = localStorage.getItem(KEY); if (s === 'en' || s === 'zh') return s; } catch { /* storage blocked */ }
  return /^zh/i.test(navigator.language || '') ? 'zh' : 'en';
})();
export const getLang = () => lang;
export const tr = (en, zh) => (lang === 'zh' ? zh : en);
export const T = s => (lang === 'zh' ? ZH[s] ?? s : s);

export const ZH = {
  'MRR@10, test set, dataset tmall-buy-merged (10-core, 80/10/10, full ranking)': 'MRR@10，測試集，資料集 tmall-buy-merged（10-core、80/10/10 切分、全排序）',
  'built-in algorithm run in this browser': '在這個瀏覽器中執行的內建演算法',
  'submitted lists, declared tuned on valid only': '提交的清單，聲明只在驗證集上調參',
  'submitted lists, tuning not declared': '提交的清單，未聲明調參方式',
  // sidebar and top bar
  'Recommender evaluation platform': '推薦系統評測平台', 'Platform': '平台', 'Getting started': '新手指南', 'Overview': '總覽',
  'Benchmarks': '評測基準', 'Leaderboard': '排行榜', 'Metrics & protocol': '指標與協定', 'Workspace': '工作區', '1 · Data': '1 · 資料',
  '2 · Run / submit': '2 · 執行／提交', '3 · Runs': '3 · 執行紀錄', '4 · Report': '4 · 報表', 'Inspector': '逐使用者檢視', 'Research': '研究',
  'Case study': '個案研究', 'Display': '展示', 'Recommendation display': '推薦展示', 'Runs locally in this browser.': '全部在這個瀏覽器內執行。', 'No data leaves your machine.': '資料不會離開你的電腦。',
  'Track': '評測軌', 'Tour': '導覽', 'Take the interactive tour': '開始互動導覽', 'Loading…': '載入中…',
  // overview
  'Open benchmark · top-N recommendation': '開放評測 · Top-N 推薦',
  'Test any recommendation algorithm under fixed, published rules.': '用固定、公開的規則，測試任何推薦演算法。',
  'Open the workspace': '開啟工作區', 'See the reference leaderboard': '查看參考排行榜', 'New here? Getting started': '第一次使用？看新手指南',
  'Reference baselines': '參考基準方法', 'Why fixed protocols? Popularity drifts': '為什麼要固定協定？因為熱門度會漂移',
  'Each training window, valid and test compared with the first window and with overall training popularity.': '每個訓練時間窗、驗證期與測試期，分別和第一個時間窗、整體訓練熱門度比較。',
  'Accuracy vs long-tail share': '準確度 vs 長尾占比',
  'Every reference run on this track: higher is more accurate, further right recommends more long-tail items.': '本評測軌上的每個參考結果：越高越準確，越右邊推薦越多長尾品項。',
  'Baselines on the official split': '官方切分上的基準方法',
  "The platform's own reference result (protocol A). Re-ranking and course-project runs are on the leaderboard.": '平台自己算的參考結果（協定 A）。重排序與課程專題的結果在排行榜上。',
  'How it works': '運作方式', '1 · Same data, same split': '1 · 相同資料、相同切分', '2 · Your model, your code': '2 · 你的模型、你的程式',
  '3 · Standard metrics, honest comparison': '3 · 標準指標、公平比較',
  // benchmarks / leaderboard / metrics
  'A track is a dataset plus a protocol. Every number on a track is computed on exactly the same split, so results on the same track can be compared.': '評測軌＝資料集＋評測協定。同一評測軌上的每個數字都在完全相同的切分上計算，所以彼此可以直接比較。',
  'Reference leaderboard': '參考排行榜', 'Columns': '欄位', 'Accuracy': '準確度', 'Popularity bias': '熱門度偏差', 'Beyond accuracy': '準確度以外', 'Fairness': '公平性', 'All': '全部',
  'show course-project entries': '顯示課程專題結果',
  'Click a column header to sort; the chart follows. ± is the 95% bootstrap interval of the mean over users.': '點欄位標題可排序，圖表會跟著變。± 是使用者平均值的 95% bootstrap 信賴區間。',
  'Ranking': '排名', 'Mean over test users with 95% bootstrap interval where per-user values are stored.': '測試使用者的平均值；有逐使用者數值的結果附 95% bootstrap 信賴區間。',
  'NDCG vs APLT at the selected K. Dashed: Pareto front.': '所選 K 下的 NDCG vs APLT。虛線：Pareto 前緣。',
  'Only metrics that papers in the field commonly use to compare methods, each with its definition and source. No metric here is invented by the platform.': '只收錄本領域論文常用來比較方法的指標，每個都附定義與出處。這裡沒有平台自創的指標。',
  'Protocols': '評測協定', 'Submission format': '提交格式', 'Python helper:': 'Python 輔助工具：', 'Statistics': '統計方法',
  'Per-user metric values are kept for every run. Comparisons use a paired t-test (or the Wilcoxon signed-rank test) over the same test users, with Holm–Bonferroni correction when several comparisons are made at once, the practice recommended for IR and recommender evaluation (Sakai 2016; Carterette 2012). Means are reported with 95% percentile bootstrap intervals (1,000 resamples of users).':
    '每個執行都保留逐使用者的指標值。比較時在同一批測試使用者上做成對 t 檢定（或 Wilcoxon 符號等級檢定），同時做多個比較時用 Holm–Bonferroni 校正，這是資訊檢索與推薦評測建議的做法（Sakai 2016；Carterette 2012）。平均值附 95% 百分位 bootstrap 信賴區間（對使用者重抽 1,000 次）。',
  // data
  '1 · Load a dataset': '1 · 載入資料集', 'Files are read and split inside this browser tab. Nothing is uploaded.': '檔案在這個瀏覽器分頁裡讀取與切分，不會上傳到任何地方。',
  'Drop files here': '把檔案拖到這裡', 'or': '或', 'choose files': '選擇檔案',
  'ml-1m.zip / ml-100k.zip as downloaded from GroupLens, ratings.dat, u.data, ratings.csv, any CSV with user, item and timestamp columns, or a pre-split train.csv + valid.csv + test.csv': '從 GroupLens 下載的 ml-1m.zip／ml-100k.zip、ratings.dat、u.data、ratings.csv、任何含使用者、品項與時間欄位的 CSV，或已切分好的 train.csv + valid.csv + test.csv',
  'No file yet?': '還沒有檔案？', 'Where to download MovieLens-1M': '到哪裡下載 MovieLens-1M', 'error messages explained': '錯誤訊息說明',
  'Protocol': '協定', 'A · global time split': 'A · 全域時間切分', 'B · random split (seed 2020)': 'B · 隨機切分（seed 2020）', 'C · leave-last-out per user': 'C · 每位使用者留最後一筆', 'Format': '格式', 'detect': '自動偵測',
  // run
  '2 · Run a built-in algorithm or submit your own lists': '2 · 執行內建演算法，或提交你自己的推薦清單', 'Submit recommendation lists': '提交推薦清單',
  'Method name': '方法名稱', 'Paper / repository link': '論文／程式碼連結', 'Short description': '簡短描述', 'Hyper-parameters': '超參數', 'Training time (s)': '訓練時間（秒）',
  'hyper-parameters were tuned on valid only': '超參數只在驗證集上調整', 'choose submission file': '選擇提交檔案', 'Validate and score': '檢查並評分',
  'e.g. MyGNN (ours)': '例如 MyGNN (ours)', 'what the method does differently': '這個方法有什麼不同', 'e.g. dim=64, lr=1e-3, layers=3': '例如 dim=64, lr=1e-3, layers=3',
  'Quick test with a built-in algorithm': '用內建演算法快速測試', 'Algorithm': '演算法', 'Re-rank': '重排序', 'none': '無', 'λ (re-rank)': 'λ（重排序）', 'Run': '執行',
  // runs / report / inspector
  '3 · Runs on this track': '3 · 本評測軌的執行紀錄', 'Your runs are stored only in this browser. Reference runs come with the platform.': '你的執行紀錄只存在這個瀏覽器裡；參考結果隨平台提供。',
  'Export my runs (JSON)': '匯出我的執行紀錄（JSON）', 'Import runs': '匯入執行紀錄', 'NDCG@20 of every run on this track': '本評測軌所有執行的 NDCG@20',
  'Your runs in blue, reference baselines in grey, re-ranked in aqua, course project in orange.': '藍色是你的執行，灰色是參考基準方法，青綠色是重排序，橘色是課程專題。',
  'Test': '檢定', 'paired t-test': '成對 t 檢定', 'Wilcoxon signed-rank': 'Wilcoxon 符號等級檢定', 'Export Markdown': '匯出 Markdown', 'Export CSV': '匯出 CSV',
  'Look at individual users: what they had, what they did in the test period, and what each run recommended. Needs the dataset loaded and runs made in this session.': '逐一查看使用者：他原本有哪些互動、測試期間實際互動了什麼、每個執行推薦了什麼。需要先載入資料集，並在這次工作階段中執行過。',
  'User': '使用者', 'Order': '排序', 'by user id': '依使用者 id', 'largest NDCG@20 difference between the first two runs': '前兩個執行的 NDCG@20 差距最大者優先',
  // case study
  'Case study · When Popularity Moves': '個案研究 · When Popularity Moves',
  'The research that motivated protocol A: under a time-based split, popularity drifts, and a popularity-debiasing method (DDC, KDD 2026) loses its advantage. Course project, Group 1, NYCU Big Data Analytics, Fall 2026.': '協定 A 背後的研究：在時間切分下熱門度會漂移，一個去熱門度偏差的方法（DDC，KDD 2026）因此失去優勢。陽明交大巨量資料分析課程專題，第 1 組，2026 秋季。',
  'Dataset': '資料集', 'Popularity drifts': '熱門度漂移', "How far each window's popularity is from the global training popularity.": '每個時間窗的熱門度和整體訓練熱門度差多遠。',
  'DDC on its own Tmall data': 'DDC 在它自己的 Tmall 資料上', 'time split': '時間切分', 'random split': '隨機切分', 'Project results (3 seeds)': '專題結果（3 個 seed）',
  'Generality': '泛化性', 'Project diagnostics on the platform engine': '用平台引擎計算的專題診斷指標',
  "TailRecall and HeadGap are the project's own diagnostics, not platform metrics; they are shown here only. The project's lists are also on the leaderboard as course-project entries.": 'TailRecall 與 HeadGap 是專題自己的診斷量，不是平台指標，只在這一頁顯示。專題的推薦清單也以「課程專題」列在排行榜上。',
  // data labels coming from track files
  'low activity': '低活躍', 'medium activity': '中活躍', 'high activity': '高活躍', 'niche': '小眾', 'diverse': '多元', 'blockbuster': '大眾熱門',
  'Douban (course project data)': 'Douban（課程專題資料）', 
  'RecLab built-in, tuned on valid by NDCG@20': 'RecLab 內建方法，依驗證集 NDCG@20 調參',
  'Course project lists (pipeline/group_lists.py, seed 0); not tuned by RecLab': '課程專題的清單（pipeline/group_lists.py，seed 0）；未經 RecLab 調參',
  'NDCG@20 on valid (fit on train), final fit on train+valid': '以驗證集 NDCG@20 選參數（在訓練集上擬合），最終在訓練集＋驗證集上重新擬合',
  'GroupLens licence: download from GroupLens; redistribution not permitted': 'GroupLens 授權：請從 GroupLens 下載，不得再散布',
};

// metric definitions (same formulas as METRICS in lab/core.js)
export const METRIC_ZH = {
  Recall: 'top-K 中命中的測試品項數 ÷ 該使用者的測試品項數 |T_u|，再對使用者取平均',
  Precision: 'top-K 中命中的測試品項數 ÷ K，再對使用者取平均',
  NDCG: 'Σ_k rel_k / log2(k+1) ÷ IDCG；相關度為 0/1，IDCG 以 min(|T_u|, K) 個命中計算',
  MRR: 'top-K 中第一個命中位置的倒數 1/rank（沒有命中為 0）',
  MAP: 'Σ_k P@k·rel_k ÷ min(|T_u|, K)',
  HR: 'top-K 中只要有任一測試品項就是 1，否則 0',
  ARP: '推薦品項的平均熱門度：1/|U_t| Σ_u Σ_{i∈L_u} φ(i)/|L_u|，φ(i) = 品項 i 的訓練互動數',
  APLT: '清單中長尾品項的比例：1/|U_t| Σ_u |L_u ∩ Γ| / |L_u|，Γ = 長尾品項',
  ACLT: '每份清單中長尾品項的個數：1/|U_t| Σ_u Σ_{i∈L_u} 1(i∈Γ)',
  Gini: '每個品項被推薦次數的 Gini 係數（計入所有品項）；越高代表曝光越集中在少數品項',
  Coverage: '被推薦過的不同品項數 ÷ 全部品項數：|∪_u L_u| / |I|（整體多樣性）',
  Novelty: '推薦品項的平均自資訊量 log2(|U| / k_i)，k_i = 和品項 i 互動過的使用者數',
  Personalization: '1 − q_ij/K 對所有使用者配對取平均（q_ij = 兩份清單的共同品項數）',
  PopRSP: '熱門（short head）與長尾兩組的 P(R@K | g) 標準差 ÷ 平均，P(R@K | g) = Σ_u |L_u ∩ g| ÷ Σ_u |g \\ I_u⁺|（I_u⁺ = 使用者已有的品項）；0 代表兩組被推薦的比率相同',
  PopREO: '熱門與長尾兩組的 P(R@K | g, y=1) 標準差 ÷ 平均，P(R@K | g, y=1) = Σ_u |L_u ∩ T_u ∩ g| ÷ Σ_u |T_u ∩ g|；0 代表兩組的相關品項被找到的比率相同',
  UGF: '|優勢使用者的平均 NDCG@K − 其他使用者的平均 NDCG@K|，優勢使用者 = 訓練互動數最多的前 5% 使用者',
};
export const GROUP_ZH = { 'Accuracy': '準確度', 'Popularity bias': '熱門度偏差', 'Beyond accuracy': '準確度以外', 'Fairness': '公平性' };
export const srcZh = s => s.replace(/^Standard/, '標準指標').replace(/as in RecBole/, '同 RecBole').replace(/popularity groups as in Elliot/, '熱門／長尾分組同 Elliot').replace(/user-oriented group fairness, Eq\. 2/, '使用者導向群組公平性，式 2').replace(/Used as the main exposure-concentration measure in the popularity-bias literature/, '熱門度偏差文獻中主要的曝光集中度指標');

// algorithm cards (same content as card in lab/algos.js; refs stay as cited)
export const CARD_ZH = {
  random: { idea: '對每個品項給一個隨機分數。', role: '下限：任何有用的方法都必須贏過它。', strengths: ['先天沒有熱門度偏差', '覆蓋率最大'], weaknesses: ['沒有任何相關性訊號'], cost: '每位使用者 O(|I|)' },
  mostpop: { idea: '推薦訓練互動數最多的品項，每個人都是同一份清單（扣掉已經看過的）。', role: '非個人化基準；在熱門度偏斜的資料上，離線準確度常常看起來很強。',
    strengths: ['計算與解釋都很簡單', '需求集中在少數品項時準確度不錯'], weaknesses: ['沒有個人化', '熱門度偏差最大、覆蓋率最小'], cost: 'O(|I|)' },
  recentpop: { idea: '只用最近一段比例的訓練互動來算熱門度（預設最後 10%）。', role: '考慮時間的非個人化基準：檢驗「現在熱門的」是否勝過「整體熱門的」。',
    strengths: ['跟得上熱門度漂移', '更新很容易'], weaknesses: ['沒有個人化', '忽略長期偏好'], cost: 'O(|I|)' },
  itemknn: { idea: '以品項為基礎的協同過濾：在使用者–品項矩陣上算品項欄之間的 cosine 相似度（含 shrink 項），每個品項保留 k 個最近鄰，分數 = 與使用者已互動品項的相似度總和。',
    role: '經典的鄰域法基準；在可重現性研究中，調好參數後是很強的對手。', strengths: ['可解釋（「因為你看過 X」）', '不需要訓練迴圈，結果固定'],
    weaknesses: ['長尾品項共現次數少，鄰居品質差', '相似度不隨時間變化'], cost: '擬合 O(Σ_u |I_u|²)，記憶體 O(|I|·k)' },
  ials: { idea: '針對隱式回饋的矩陣分解：每個使用者–品項配對都是正例或負例，觀察到的配對信心度為 1+α；用交替最小平方法求解。',
    role: '隱式資料的標準潛在因子基準；調好參數後可與近年模型競爭。', strengths: ['不用抽樣就把所有未觀察配對當作弱負例', '每步 ALS 都有封閉解，時間與互動數成線性'],
    weaknesses: ['對正則化與 α 敏感（需要調參）', '靜態：沒有時間概念', '潛在因子偏向熱門品項'], cost: '每次迭代 O(|R|·d² + (|U|+|I|)·d³)' },
  ease: { idea: '以封閉解學出的線性品項–品項模型 B：最小化 ||X − XB||² + λ||B||²，且 diag(B)=0；B = −P/diag(P)，P = (XᵀX + λI)⁻¹。',
    role: '強而簡單的基準；在 top-N 評測上常追平甚至勝過深度模型。', strengths: ['封閉解，不需抽樣或 epoch', '能捕捉品項間的負相關'],
    weaknesses: ['需要稠密的 |I|×|I| 反矩陣：時間 O(|I|³)、記憶體 O(|I|²)（只在 5,000 個品項以內提供）', '不隨時間變化'], cost: 'O(|I|³)' },
  'xquad-binary': { idea: '重排任一模型的前 1,000 個候選，對長尾品項加分，直到清單中出現一個長尾品項為止；加分依使用者自己的長尾比例加權。',
    role: '後處理式的熱門度偏差緩解，可疊在任何推薦器上。', strengths: ['與模型無關', '依每位使用者對長尾的接受度個人化'], weaknesses: ['改動很小：出現一個長尾品項就停', '會犧牲一些準確度', '使用者歷史裡長尾品項很少時，λ 要接近 1 才會改變清單'], cost: '每位使用者 O(pool·K)' },
  'xquad-smooth': { idea: '和 binary xQuAD 相同，但加分會隨清單中各類別（熱門頭部／長尾）已有的比例平滑遞減。',
    role: '後處理式的熱門度偏差緩解，可疊在任何推薦器上。', strengths: ['與模型無關', '可推薦多個長尾品項，並依使用者個人化'], weaknesses: ['會犧牲一些準確度；λ 決定取捨', '使用者歷史裡長尾品項很少時，λ 要接近 1 才會改變清單'], cost: '每位使用者 O(pool·K)' },
};
export const cardFor = (id, card) => (lang === 'zh' && CARD_ZH[id] ? { ...card, ...CARD_ZH[id] } : card);

// engine messages (lab/*.js) by pattern; anything unknown stays as it is
const MSG = [
  [/^line (\d+): item "(.*)" is not in the training catalogue$/, (m, l, i) => `第 ${l} 行：品項 "${i}" 不在訓練資料的品項目錄中`],
  [/^line (\d+): rank must be a positive integer$/, (m, l) => `第 ${l} 行：rank 必須是正整數`],
  [/^(\d+) lines name users that are not in this split \(ignored\)$/, (m, n) => `${n} 行的使用者不在這個切分中（已忽略）`],
  [/^(\d+) lines are for users without test interactions \(ignored\)$/, (m, n) => `${n} 行屬於沒有測試互動的使用者（已忽略）`],
  [/^(\d+) of (\d+) evaluation users have no list \(every test user needs one\)$/, (m, a, b) => `${b} 位評測使用者中有 ${a} 位沒有清單（每位測試使用者都需要一份）`],
  [/^lists must have at least 10 items per user \(shortest has (\d+)\)$/, (m, n) => `每位使用者的清單至少要有 10 個品項（最短的只有 ${n} 個）`],
  [/^line (\d+): user (.*) has two items at rank (\d+)$/, (m, l, u, r) => `第 ${l} 行：使用者 ${u} 在 rank ${r} 有兩個品項`],
  [/^line (\d+): user (.*) gets item (.*) twice$/, (m, l, u, i) => `第 ${l} 行：使用者 ${u} 的清單中品項 ${i} 出現兩次`],
  [/^line (\d+): item (.*) is already in the training data of user (.*) \(training items must be excluded\)$/, (m, l, i, u) => `第 ${l} 行：品項 ${i} 已在使用者 ${u} 的訓練資料中（必須排除訓練品項）`],
  [/^… more errors not shown$/, () => '…其餘錯誤不再列出'],
  [/^not a ZIP file$/, () => '不是 ZIP 檔'], [/^bad ZIP directory$/, () => 'ZIP 目錄損壞'],
  [/^unsupported compression in (.*)$/, (m, f) => `${f} 使用了不支援的壓縮方式`],
  [/^not a RecLab export$/, () => '不是 RecLab 匯出的檔案'],
  [/^no interaction file found/, () => '找不到互動資料檔（需要 ratings.dat、u.data、ratings.csv，或含使用者、品項、時間欄位的 CSV）'],
  [/^cannot recognise the columns of (.*); the header needs user, item and timestamp columns$/, (m, f) => `無法辨識 ${f} 的欄位；標題列需要使用者、品項與時間欄位`],
  [/^EASE needs a (\d+)×\d+ inverse; offered only up to 5,000 items$/, (m, n) => `EASE 需要 ${n}×${n} 的反矩陣，只在 5,000 個品項以內提供`],
  [/^EASE: Gram matrix not positive definite$/, () => 'EASE：Gram 矩陣不是正定矩陣'],
  [/^pre-split files \(train\/valid\/test\.csv\)$/, () => '已切分好的檔案（train/valid/test.csv）'],
  [/^(.*) · (\d+) unreadable lines skipped$/, (m, a, n) => `${trMsg(a)} · 略過 ${n} 行無法讀取的資料`],
  [/^(.*) · CSV with columns (.*)$/, (m, f, c) => `${f} · CSV，欄位 ${c}`],
  [/^(.*) · MovieLens-1M ratings\.dat .*$/, (m, f) => `${f} · MovieLens-1M ratings.dat`],
  [/^(.*) · MovieLens-100K u\.data .*$/, (m, f) => `${f} · MovieLens-100K u.data`],
  [/^(.*) · MovieLens ratings\.csv .*$/, (m, f) => `${f} · MovieLens ratings.csv`],
];
export const trMsg = s => { if (lang !== 'zh') return s; for (const [re, f] of MSG) { const m = String(s).match(re); if (m) return f(...m); } return s; };

// ------------------------------------------------------------------ fixed page text
const nodes = [], attrs = [];
function collect() {
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, { acceptNode: n =>
    n.parentElement.closest('script,style,pre,[data-zh],[data-l]') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
  for (let n; (n = w.nextNode());) { const k = n.textContent.trim(); if (k && ZH[k]) nodes.push([n, n.textContent, k]); }
  for (const el of document.querySelectorAll('[placeholder],[title]')) for (const a of ['placeholder', 'title']) { const v = el.getAttribute(a); if (v && ZH[v]) attrs.push([el, a, v]); }
  for (const el of document.querySelectorAll('[data-zh]')) el.dataset.en = el.innerHTML;
}
export function applyStatic() {
  if (!nodes.length && !attrs.length) collect();
  document.documentElement.lang = lang === 'zh' ? 'zh-Hant' : 'en';
  document.title = tr('RecLab · open benchmark for recommendation algorithms', 'RecLab · 推薦演算法開放評測平台');
  for (const [n, orig, k] of nodes) n.textContent = lang === 'zh' ? orig.replace(k, ZH[k]) : orig;
  for (const [el, a, v] of attrs) el.setAttribute(a, T(v));
  for (const el of document.querySelectorAll('[data-zh]')) el.innerHTML = lang === 'zh' ? el.dataset.zh : el.dataset.en;
  for (const b of document.querySelectorAll('[data-setlang]')) b.classList.toggle('on', b.dataset.setlang === lang);
  const cur = document.getElementById('langcur'); if (cur) cur.textContent = lang === 'zh' ? '中文' : 'EN';
}
export function setLang(l) {
  lang = l === 'zh' ? 'zh' : 'en';
  try { localStorage.setItem(KEY, lang); } catch { /* storage blocked */ }
  applyStatic();
}
