from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "archive" / "fra_processed.csv"

RESULT_COLUMNS = [
    "Brand",
    "Perfume",
    "display_name",
    "Gender",
    "Year",
    "Rating Value",
    "Rating Count",
    "weighted_score",
    "mainaccord1",
    "mainaccord2",
    "Top",
    "Middle",
    "Base",
    "image_url",
    "url",
]


@st.cache_data(show_spinner="正在載入香水資料...")
def load_perfume_data(data_path: str = str(DEFAULT_DATA_PATH)) -> pd.DataFrame:
    """載入清洗後的香水資料集並計算 IMDb 加權評分。"""
    df = pd.read_csv(data_path)

    for col in ("scent_profile", "display_name", "Brand", "Perfume", "Gender", "mainaccord1", "mainaccord2", "Top", "Middle", "Base", "image_url", "url"):
        if col in df.columns:
            df[col] = df[col].fillna("")

    df["Rating Count"] = pd.to_numeric(df["Rating Count"], errors="coerce").fillna(0)
    df["Rating Value"] = pd.to_numeric(df["Rating Value"], errors="coerce").fillna(0.0)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").fillna(0).astype(int)

    # 3. 計算 IMDb 加權評分（解決冷啟動問題）
    df["log_rating_count"] = np.log1p(df["Rating Count"])
    c_mean = df["Rating Value"].mean()
    m_quantile = df["Rating Count"].quantile(0.75)  # 取評論數前 25% 門檻
    v = df["Rating Count"]
    r = df["Rating Value"]
    df["weighted_score"] = (v / (v + m_quantile) * r) + (m_quantile / (v + m_quantile) * c_mean)
    return df


@st.cache_resource(show_spinner="正在訓練 TF-IDF 與 KNN 推薦模型...")
def build_recommender_models(data_path: str = str(DEFAULT_DATA_PATH)) -> dict:
    """訓練並快取 TF-IDF 向量模型與 KNN 綜合屬性模型。"""
    df = load_perfume_data(data_path)

    # 1. TF-IDF 氣味文本向量化
    tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
    tfidf_matrix = tfidf.fit_transform(df["scent_profile"])

    # 2. KNN 特徵矩陣（標準化數值 + 香調與性別 One-Hot 編碼）
    scaler = StandardScaler()
    num_features = scaler.fit_transform(df[["Rating Value", "log_rating_count", "Year"]])
    cat_features = pd.get_dummies(df[["Gender", "mainaccord1"]], dtype=float).values
    knn_features = np.hstack([num_features, cat_features])

    knn_model = NearestNeighbors(n_neighbors=11, metric="cosine")
    knn_model.fit(knn_features)

    return {
        "tfidf": tfidf,
        "tfidf_matrix": tfidf_matrix,
        "scaler": scaler,
        "knn_features": knn_features,
        "knn_model": knn_model,
    }


def _get_data_and_models(data_path: str = str(DEFAULT_DATA_PATH)):
    df = load_perfume_data(data_path)
    models = build_recommender_models(data_path)
    return df, models


def get_perfume_names(data_path: str = str(DEFAULT_DATA_PATH)) -> list[str]:
    """取得所有可供選取的香水 display_name 清單。"""
    df = load_perfume_data(data_path)
    return df["display_name"].tolist()


def get_brand_options(data_path: str = str(DEFAULT_DATA_PATH)) -> list[str]:
    """取得依字母排序的所有品牌清單。"""
    df = load_perfume_data(data_path)
    brands = df["Brand"].replace("", np.nan).dropna().unique().tolist()
    return sorted(brands, key=str.casefold)


def get_perfume_names_by_brand(
    brand: str = "All", data_path: str = str(DEFAULT_DATA_PATH)
) -> list[str]:
    """取得指定品牌的香水 display_name 清單；'All' 回傳全部。"""
    df = load_perfume_data(data_path)
    if not brand or brand == "All":
        return df["display_name"].tolist()
    return df.loc[df["Brand"] == brand, "display_name"].tolist()


def get_accord_options(data_path: str = str(DEFAULT_DATA_PATH)) -> list[str]:
    """取得依熱門程度排序的主香調清單。"""
    df = load_perfume_data(data_path)
    counts = df["mainaccord1"].replace("", np.nan).dropna().value_counts()
    return counts.index.tolist()


def get_perfume_details(keyword: str, data_path: str = str(DEFAULT_DATA_PATH)) -> pd.Series:
    """取得指定香水的完整欄位資訊。"""
    df = load_perfume_data(data_path)
    idx = get_perfume_index(keyword, df=df)
    return df.loc[idx]


# ==========================================
# 4 大推薦函式定義
# ==========================================


def get_perfume_index(keyword: str, df: pd.DataFrame | None = None) -> int:
    """支援完整名稱、部分關鍵字或空白/連字號模糊搜尋。"""
    if df is None:
        df = load_perfume_data()

    clean_kw = keyword.replace("-", " ").strip().lower()
    names = df["display_name"].str.lower()

    # 1. 完全比對（先比對原始輸入，再比對替換連字號後的值）
    raw_kw = keyword.strip().lower()
    exact_raw = df[names == raw_kw]
    if not exact_raw.empty:
        return int(exact_raw.index[0])

    exact = df[names == clean_kw]
    if not exact.empty:
        return int(exact.index[0])

    # 2. 包含完整子字串比對
    partial = df[names.str.contains(clean_kw, regex=False, na=False)]
    if not partial.empty:
        return int(partial.index[0])

    # 3. 多關鍵字同時包含比對（例如輸入 "Chanel Bleu" 也能找到）
    tokens = clean_kw.split()
    if tokens:
        mask = pd.Series(True, index=df.index)
        for token in tokens:
            mask &= names.str.contains(token, regex=False, na=False)
        multi = df[mask]
        if not multi.empty:
            return int(multi.index[0])

    raise ValueError(f"找不到包含 '{keyword}' 的香水")


def _select_top_indices(
    df: pd.DataFrame,
    scores: np.ndarray,
    exclude_idx: int,
    top_k: int,
    target_brand: str = "All",
) -> list[int]:
    """依分數由高到低選出 top_k 筆索引，並可選擇限定推薦品牌。"""
    brand_filter = target_brand.strip().lower() if target_brand and target_brand != "All" else None
    brand_series = df["Brand"].str.lower() if brand_filter else None

    selected: list[int] = []
    for i in scores.argsort()[::-1]:
        idx_int = int(i)
        if idx_int == exclude_idx:
            continue
        if brand_filter is not None and brand_series.iat[idx_int] != brand_filter:
            continue
        selected.append(idx_int)
        if len(selected) >= top_k:
            break
    return selected


def recommend_by_scent_tfidf(
    keyword: str,
    top_k: int = 5,
    target_brand: str = "All",
    data_path: str = str(DEFAULT_DATA_PATH),
) -> tuple[str, pd.DataFrame]:
    """模式三：香材語意相似推薦 (TF-IDF + Cosine Similarity)。"""
    df, models = _get_data_and_models(data_path)
    tfidf_matrix = models["tfidf_matrix"]

    idx = get_perfume_index(keyword, df=df)
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    ranked_indices = _select_top_indices(df, sim_scores, idx, top_k, target_brand=target_brand)

    res = df.iloc[ranked_indices][RESULT_COLUMNS].copy()
    res["similarity_score"] = sim_scores[ranked_indices]
    res["氣味相似度"] = (sim_scores[ranked_indices] * 100).round(1).astype(str) + "%"
    return str(df.loc[idx, "display_name"]), res


def recommend_by_knn(
    keyword: str,
    top_k: int = 5,
    target_brand: str = "All",
    data_path: str = str(DEFAULT_DATA_PATH),
) -> tuple[str, pd.DataFrame]:
    """模式四：綜合屬性相似推薦 (StandardScaler + KNN Cosine)。"""
    df, models = _get_data_and_models(data_path)
    knn_features = models["knn_features"]
    knn_model = models["knn_model"]

    idx = get_perfume_index(keyword, df=df)
    has_brand_filter = bool(target_brand and target_brand != "All")
    n_query = len(df) if has_brand_filter else min(top_k + 2, len(df))
    distances, indices = knn_model.kneighbors(
        knn_features[idx].reshape(1, -1), n_neighbors=n_query
    )

    brand_filter = target_brand.strip().lower() if has_brand_filter else None
    brand_series = df["Brand"].str.lower() if has_brand_filter else None

    top_pairs: list[tuple[int, float]] = []
    for i, d in zip(indices.flatten(), distances.flatten()):
        idx_int = int(i)
        if idx_int == idx:
            continue
        if brand_filter is not None and brand_series.iat[idx_int] != brand_filter:
            continue
        top_pairs.append((idx_int, float(1 - d)))
        if len(top_pairs) >= top_k:
            break

    top_indices = [pair[0] for pair in top_pairs]
    sim_scores = np.array([pair[1] for pair in top_pairs])

    res = df.iloc[top_indices][RESULT_COLUMNS].copy()
    res["similarity_score"] = sim_scores
    res["屬性相似度"] = (sim_scores * 100).round(1).astype(str) + "%"
    return str(df.loc[idx, "display_name"]), res


def recommend_by_hybrid(
    keyword: str,
    alpha: float = 0.5,
    top_k: int = 5,
    target_brand: str = "All",
    data_path: str = str(DEFAULT_DATA_PATH),
) -> tuple[str, pd.DataFrame]:
    """模式五：加權混合推薦 (alpha * TF-IDF + (1 - alpha) * KNN)。"""
    df, models = _get_data_and_models(data_path)
    tfidf_matrix = models["tfidf_matrix"]
    knn_features = models["knn_features"]

    alpha = float(np.clip(alpha, 0.0, 1.0))
    idx = get_perfume_index(keyword, df=df)

    tfidf_sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    knn_sim = cosine_similarity(knn_features[idx].reshape(1, -1), knn_features).flatten()
    total_scores = alpha * tfidf_sim + (1.0 - alpha) * knn_sim

    ranked_indices = _select_top_indices(df, total_scores, idx, top_k, target_brand=target_brand)

    res = df.iloc[ranked_indices][RESULT_COLUMNS].copy()
    res["similarity_score"] = total_scores[ranked_indices]
    res["綜合相似度"] = (total_scores[ranked_indices] * 100).round(1).astype(str) + "%"
    res["氣味相似度"] = (tfidf_sim[ranked_indices] * 100).round(1).astype(str) + "%"
    res["屬性相似度"] = (knn_sim[ranked_indices] * 100).round(1).astype(str) + "%"
    return str(df.loc[idx, "display_name"]), res


def recommend_by_condition(
    accord: str = "woody",
    gender: str = "men",
    min_rating: float = 4.0,
    top_k: int = 5,
    brand: str = "All",
    data_path: str = str(DEFAULT_DATA_PATH),
) -> pd.DataFrame:
    """模式二：情境與香調條件篩選 (Rule / Mood-Based)。"""
    df = load_perfume_data(data_path)

    cond = df["Rating Value"] >= min_rating
    if brand and brand != "All":
        cond &= df["Brand"].str.lower() == brand.strip().lower()
    if accord and accord != "All":
        cond &= df["mainaccord1"].str.lower().str.contains(accord.lower(), regex=False, na=False)
    if gender != "All":
        cond &= df["Gender"].str.lower() == gender.lower()

    res = df[cond].sort_values(by="weighted_score", ascending=False).head(top_k)
    return res[RESULT_COLUMNS].copy()


def recommend_popular(
    gender: str = "All",
    top_k: int = 5,
    data_path: str = str(DEFAULT_DATA_PATH),
) -> pd.DataFrame:
    """模式一：新手入門熱門榜 (Popularity-Based 解決冷啟動)。"""
    df = load_perfume_data(data_path)
    sub = df if gender == "All" else df[df["Gender"].str.lower() == gender.lower()]
    res = sub.sort_values(by="weighted_score", ascending=False).head(top_k)
    return res[RESULT_COLUMNS].copy()


def recommend_popular_random(
    gender: str = "All",
    top_k: int = 5,
    pool_size: int = 1500,
    random_state: int | None = None,
    data_path: str = str(DEFAULT_DATA_PATH),
) -> pd.DataFrame:
    """模式一隨機抽樣：從熱門榜前 pool_size 名隨機推薦 top_k 款香水。"""
    df = load_perfume_data(data_path)
    sub = df if gender == "All" else df[df["Gender"].str.lower() == gender.lower()]
    top_pool = (
        sub.sort_values(by="weighted_score", ascending=False)
        .head(pool_size)
        .reset_index(drop=True)
    )
    top_pool["popular_rank"] = top_pool.index + 1

    sample_n = min(top_k, len(top_pool))
    if sample_n <= 0:
        return top_pool[RESULT_COLUMNS].copy()

    sampled = top_pool.sample(n=sample_n, random_state=random_state)
    return sampled[RESULT_COLUMNS + ["popular_rank"]].copy()
