# 🧴 香水智慧推薦系統（Fragrance Recommender）

結合 **IMDb 加權評分**、**Rule-based 條件篩選**、**TF-IDF 氣味語意相似度**、**KNN 綜合屬性相似度** 與 **Weighted Hybrid 混合加權模型** 的互動式香水推薦網頁。

## 檔案結構

```text
推薦系統/
├── app.py                  # Streamlit 主畫面互動介面
├── recommender.py          # 模型訓練、快取與 5 種推薦演算法
├── requirements.txt        # 必要 Python 套件清單
├── README.md               # 使用說明
└── archive/
    └── fra_processed.csv   # 清洗後的香水資料集（23,846 筆）
```

## 快速啟動步驟（組員環境設定）

建議使用 **Python 3.11–3.13** 或 **Anaconda** 環境，於專案資料夾內打開終端機執行：

```bash
# 1. 安裝必要套件（初次執行即可）
pip install -r requirements.txt

# 2. 啟動 Streamlit 網頁
streamlit run app.py
```

啟動後瀏覽器會自動開啟 `http://localhost:8501`。

## 五種推薦模式

1. **模式一：新手入門熱門榜（Popular）** — 依 IMDb 加權評分排序，支援 `top_k` 最高 100 與「前 N 名隨機推薦」刻度拉桿（1、100…1500）。
2. **模式二：情境與香調篩選（Condition）** — 支援品牌、66 種中英文主香調、性別與最低評分篩選。
3. **模式三：香材相似（TF-IDF）** — 依前中後調香材語意尋找氣味最相似的香水（支援基準與結果品牌篩選）。
4. **模式四：屬性相似（KNN）** — 綜合評分、對數評論數、年份、性別與主香調尋找定位相近的香水。
5. **模式五：混合加權（Hybrid）** — 自由調整權重 $\alpha$，線性融合 TF-IDF 氣味與 KNN 屬性相似度。
