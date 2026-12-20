# 用 Entity Embedding 預測癌症藥物敏感度

CE6146 深度學習導論 — 期末專題
資料集：[Genomics of Drug Sensitivity in Cancer (GDSC)](https://www.kaggle.com/datasets/samiraalipour/genomics-of-drug-sensitivity-in-cancer-gdsc)

---

## 研究問題

> 只給定癌細胞株與藥物的身分及註解資訊，我們能多準確地預測該藥物對該細胞株的藥效強度（`LN_IC50`）？
> 神經網路能打敗強力的傳統基準模型嗎？

簡短的答案：**可以，但只限於它已經見過的藥物與細胞株。**

Entity-embedding MLP 在隨機切分的測試集上達到 **RMSE 0.881**，比最佳傳統基準**降低 23%**，比只猜平均值的預測器**低 68%**。但若改成保留*整個細胞株*，它的優勢就消失了；若保留*整種藥物*，包含神經網路在內的所有模型都掉到平均值基準的水準或更差。

這個落差是本專題最主要的發現，而它之所以看得見，是因為評估問了三個問題而不是一個。

| 模型 | RMSE ↓ | MAE | R² | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| **Embedding MLP** | **0.8806** | **0.6559** | **0.8987** | **0.9481** | **0.9217** |
| HistGradientBoosting | 1.1508 | 0.8741 | 0.8269 | 0.9099 | 0.8702 |
| Ridge（one-hot） | 1.1566 | 0.8647 | 0.8252 | 0.9084 | 0.8716 |
| RandomForest | 1.2871 | 0.9644 | 0.7835 | 0.8853 | 0.8380 |
| 平均值預測器 | 2.7661 | 2.0988 | 0.0000 | — | — |

*隨機切分。所有模型使用同一份資料切分、同一個測試集、同一個評分函式（[`src/metrics.py`](src/metrics.py)）。*

![模型比較](figures/10_model_comparison_random.png)

---

## 資料

Kaggle 壓縮檔內有三個可用檔案，但只有兩個提供有用資訊：

| 檔案 | 是否使用 | 原因 |
|---|---|---|
| `GDSC_DATASET.csv` | ✅ 主表 | 242,035 列，每列為一組「細胞株 × 藥物」，已合併細胞株註解 |
| `Cell_Lines_Details.xlsx` | ✅ 僅第 2 個工作表 | 補上主表沒有的 `Site` 與 `Histology`，涵蓋率 100% |
| `GDSC2-dataset.csv` | ❌ | 與主表是*同一批* 242,035 筆實驗；以 `(COSMIC_ID, DRUG_ID)` 比對，完全重疊 |
| `Compounds-annotation.csv` | ❌ | `TARGET` / `TARGET_PATHWAY` 主表已經有了 |

共 **969 個細胞株 × 295 種藥物**，所有可能組合中有 84.7% 被實際測量。
`LN_IC50` 沒有缺失值；註解欄位最高有 21% 缺失，以明確的 `"Unknown"` 類別填補，而不是刪除資料列。

### 刻意排除的兩個欄位

`AUC` 與 `Z_SCORE` 和 `LN_IC50` 來自同一條劑量–反應曲線。把它們當特徵是資料洩漏（leakage），不是真正的預測，會讓 R² 虛高逼近 1.0。

---

## 資料長什麼樣

| | |
|---|---|
| ![目標分佈](figures/01_target_distribution.png) | ![通路反應](figures/03_pathway_response.png) |
| 反應值範圍橫跨約 20 個 ln 單位，左側有一條「強反應」的長尾。標準差 **2.76** 就是只猜平均值的模型所得到的 RMSE。 | 抑制 Mitosis（有絲分裂）與蛋白質降解的藥物是效力最強的類別，這正是模型必須學會的生物學規律。 |
| ![矩陣涵蓋率](figures/04_matrix_coverage.png) | ![藥物極端值](figures/06_drug_extremes.png) |
| 篩選矩陣相當密集（84.7%），空缺並非隨機，而是**有結構的**：有一整批藥物只在部分細胞株上測試過。 | 效力最差的化合物是抗氧化劑（ascorbate、N-acetyl cysteine、glutathione），等於資料集內建的陰性對照。 |

---

## 方法

### 特徵

11 個類別欄位，沒有數值特徵，不做標準化：

| 群組 | 欄位 | 類別數 |
|---|---|---|
| 身分 | `COSMIC_ID`、`DRUG_ID` | 969、295 |
| 細胞株 | `TCGA_DESC`、`tissue_1`、`tissue_2`、`Site`、`Histology`、`MSI`、`Screen_Medium`、`Growth_Properties` | 2–54 |
| 藥物 | `TARGET_PATHWAY` | 24 |

### 資料切分與編碼

**先切分，再編碼**，且編碼器只用訓練集來擬合，每個特徵的索引 0 保留給 `UNK`（未知類別）。若在完整資料表上擬合，測試集的詞彙會洩漏進訓練。

[`src/preprocess.py`](src/preprocess.py) 實作了三種切分方式：

| 方式 | 留作測試的部分 | 回答的問題 |
|---|---|---|
| `random` | 隨機資料列 | 能補完篩選矩陣的空缺嗎？ |
| `cell` | 整個細胞株 | 對沒見過的病患有效嗎？ |
| `drug` | 整種藥物 | 對沒見過的化合物有效嗎？ |

三種都有實際執行並報告（依資料列或依群組 70 / 15 / 15，seed 42）。

### 模型

```
COSMIC_ID  (969) ─► Embedding 32 ┐
DRUG_ID    (295) ─► Embedding 32 │
tissue_2    (54) ─► Embedding 15 ├─► 串接 (144) ─► 256 ─► 128 ─► 64 ─► 1
TCGA_DESC   (32) ─► Embedding 12 │   每個區塊：Linear + BatchNorm + ReLU + Dropout(0.3)
... 其餘 7 個  ─► Embedding 4–11 ┘
```

**可訓練參數 122,166 個。** 使用 AdamW，學習率 1e-3，weight decay 1e-5，batch 1024，搭配 `ReduceLROnPlateau`，以驗證集 RMSE 做 early stopping（patience 12）。
在 CPU 上共訓練 118 個 epoch，耗時 447 秒（每個 epoch 3.8 秒）。

### 為什麼 Embedding 在這裡有幫助

Ridge 基準在設計上是「加法」的：藥物偏移量 + 細胞株偏移量，結果卻幾乎追平 gradient boosting。這說明大部分訊號是可加的，而**剩下的進步空間在於交互作用**：「這種藥*特別*對這類細胞株有效」。串接後的 embedding 讓 MLP 能表達這種關係，這就是它多出 23% 進步的來源。

另外，gradient boosting 根本無法把 ID 欄位宣告為類別型欄位：scikit-learn 對類別型特徵上限為 255 個水準，而細胞株有 969 個。Embedding 沒有這個上限。

---

## 結果

![訓練曲線](figures/07_training_curve_random.png)

驗證誤差全程低於訓練誤差，這是 dropout 與 weight decay 發揮作用的結果。兩條曲線會收斂而沒有發散，代表模型沒有過擬合，甚至可能還有一點訓練不足。

| | |
|---|---|
| ![預測值 vs 實際值](figures/08_pred_vs_actual_random.png) | ![殘差](figures/09_residuals_random.png) |

殘差以 0 為中心（平均 +0.019）且大致對稱，但右圖顯示明顯的**均值回歸**：模型會高估最敏感的案例，並低估最抗藥的案例。極端反應正是臨床上最有興趣的部分，所以這是目前模型的主要弱點。

### 泛化落差

把三種切分全部跑過，才讓排行榜變成一個發現。這裡用 R² 而不是 RMSE，因為每種切分保留的測試集不同、離散程度也不同——平均值基準在三者上分別得到 RMSE 2.77、2.75、2.43，所以原始 RMSE 無法跨切分比較。

![泛化落差](figures/13_generalisation_gap.png)

| 模型 | 隨機資料列 | 沒見過的細胞株 | 沒見過的藥物 |
|---|---|---|---|
| Embedding MLP | **0.899** | 0.769 | −0.151 |
| HistGradientBoosting | 0.827 | 0.729 | **0.082** |
| Ridge（one-hot） | 0.825 | 0.761 | −0.215 |
| RandomForest | 0.784 | **0.771** | −5.315 |
| 平均值預測器 | 0.000 | 0.000 | −0.044 |

*各自在自己那套測試集上的 R²。0 代表「跟猜平均值一樣好」。*

這張表帶出三件事：

1. **神經網路那 23% 的勝利只屬於隨機切分。** 換成沒見過的細胞株，它輸給 RandomForest（RMSE 1.322 對 1.317），實務上是平手。Embedding 學到的大部分是「這是*哪一個*細胞株、*哪一種*藥」，而這份知識無法轉移給一個根本沒有自己 embedding 列的新實體。
2. **沒見過的藥物擊潰了所有模型。** 只有 HistGB 勉強維持正值（R² 0.082），神經網路掉到 −0.151，也就是比猜平均值還差。資料裡沒有分子結構，光靠 24 選 1 的通路標籤，不足以描述一個模型從未見過的化合物。
3. **RandomForest 在這裡崩潰得特別嚴重**（R² −5.3）。沒見過的藥物會被編碼到保留的 `UNK` 索引，而森林把那個整數碼當成普通數值來切分，於是外推得毫無節制。線性模型與神經網路是平緩地退化，森林不是。

訓練曲線從內部說了同一個故事：隨機切分時兩條曲線收斂，而藥物切分時訓練誤差持續下降，驗證誤差卻停在高它 1.56 RMSE 的位置不動——標準的死記硬背。

| 隨機切分 | 沒見過的藥物 |
|---|---|
| ![隨機切分曲線](figures/07_training_curve_random.png) | ![藥物切分曲線](figures/07_training_curve_drug.png) |

### Embedding 有學到生物學嗎

模型從頭到尾沒有看過任何分子結構，只拿到一個整數 ID 和一個通路標籤。如果作用機制相同的藥物最後在 embedding 空間裡彼此靠近，那代表網路找到的是真實的東西，而不只是一張查找表。

光看散佈圖只能算是「看起來像」，不算證據，所以每張 embedding 表另外用 **k-NN 純度**評分：在完整的 32 維空間中，一個點的 10 個最近鄰裡有多少比例帶著相同標籤，再和隨機情況下的期望值相比。

| Embedding | 分組依據 | 10-NN 純度 | 隨機期望 | 富集倍數 |
|---|---|---|---|---|
| 藥物（295 × 32） | 作用通路 | 0.187 | 0.060 | **3.1×** |
| 細胞株（969 × 32） | 組織來源 | 0.122 | 0.083 | 1.5× |

![藥物 embedding t-SNE](figures/11_tsne_drug_random.png)

**藥物 embedding 學到了作用機制。** 同通路的藥物互為鄰居的頻率是隨機的 3.1 倍，而且 ERK MAPK、DNA replication、PI3K/MTOR 這幾個面板都看得到明顯的局部聚集。

**細胞株 embedding 沒有學到組織來源**（1.5×，僅略高於隨機）。藥物反應是個別細胞株的性質，而不是它來自哪個器官決定的——兩個肺癌細胞株的行為可以完全不同。這是一個真實的結果，不是一張失敗的圖，而且它正好反駁了「只看腫瘤部位來選藥」的做法。

方法上的兩點說明：`Unclassified` 與 `Other` 被當作背景而不是標籤來評分與繪製——它們代表的是「沒有註解」，把兩個沒註解的藥物算成「相符」會虛報純度（移除後從 2.9× 變成 3.1×）。另外 24 個通路無法用顏色區分，所以改以小倍數圖中的位置來承載身分，而不是靠顏色。

---

## 重現方式

```bash
pip install --only-binary=:all: -r requirements.txt
```

> 在 Python 3.14.7（Windows）上測試。`--only-binary` 在此很重要：否則 pip 會嘗試從原始碼編譯 scikit-learn 與 SciPy 而失敗。

從 Kaggle 下載資料集並解壓縮到 `archive/`，然後：

```bash
cd src
python eda.py              # 圖 01-06 + outputs/eda_summary.txt
python baselines.py random # 四個傳統基準模型
python train.py random     # Embedding MLP
python evaluate.py random  # 圖 07-10 + 比較表
python tsne.py random      # 圖 11-12 + embedding 純度分數
```

把 `random` 換成 `cell` 或 `drug`，即可跑較困難的泛化設定，三種都跑完後再合併：

```bash
python compare_schemes.py  # 圖 13 + comparison_all_schemes.csv
```

三種切分從頭跑到尾，在 CPU 上約需 20 分鐘。

---

## 專案結構

```
├── src/
│   ├── config.py       路徑、常數、要排除的洩漏欄位
│   ├── data.py         載入並合併三個原始檔案
│   ├── preprocess.py   切分、編碼、三種切分方式
│   ├── model.py        entity-embedding 網路
│   ├── train.py        訓練迴圈、early stopping、存檔
│   ├── baselines.py    Mean / Ridge / RandomForest / HistGB
│   ├── evaluate.py     單一切分的評估圖表與比較表
│   ├── compare_schemes.py  三種切分並排比較
│   ├── tsne.py         embedding 投影與 k-NN 純度
│   ├── metrics.py      所有模型共用的單一評分函式
│   └── viz_style.py    所有圖表共用的視覺風格
├── figures/            全部十三張圖
├── outputs/            指標、訓練歷程、預測結果、模型 checkpoint
└── requirements.txt
```

`archive/`（資料集，約 70 MB）已加入 gitignore，請自行從 Kaggle 下載。

---

## 限制

1. **沒有真正的基因體測量值。** 這份 Kaggle 版本只記錄 CNA / 表現量 / 甲基化資料*是否存在*（`Y`/`N`，>95% 為 `Y`），沒有實際數值。因此模型學的是身分與組織註解，而不是基因體資料，儘管資料集名稱如此。
2. **極端值被壓縮。** 見殘差圖：最敏感與最抗藥的組合會被拉向平均值。
3. **`UNCLASSIFIED` 是最大的癌症類型群組**（45,690 列，是第二大群組的 3 倍），限制了任何依癌症類型做的結論。
4. **頭條數字無法泛化。** 那 23% 的勝利只在隨機切分成立。在沒見過的細胞株上，網路與 RandomForest 打平；在沒見過的藥物上，沒有任何模型能以有意義的幅度勝過平均值。任何關於臨床實用性的主張，都必須拿 `cell` 與 `drug` 那兩欄來講，而不是 `random` 那欄。
5. **單次執行、單一隨機種子。** 所有數字都來自 seed 42 的一次訓練。`cell` 切分上 MLP 與 RandomForest 的差距（1.322 對 1.317）完全落在換個種子就可能翻轉的範圍內，所以應該視為平手，而不是落敗。

## 可能的延伸

- 從 Sanger 入口網站取得完整的 GDSC 基因表現矩陣。這是最有機會修好 `cell` 切分的一項改動：模型就能用轉錄體來描述一個新的細胞株，而不是用一個 `UNK` 索引。
- 為藥物這一側加入分子指紋（從 SMILES 算 ECFP），這是對應到 `drug` 切分的同一種修法。
- 每個設定都用多個隨機種子重跑，報告平均值 ± 標準差，讓細微的差距變得可以解讀。
- 對極端反應加重損失權重，或以 `AUC` 作為輔助任務一起預測，以對抗殘差圖中看到的壓縮現象。
