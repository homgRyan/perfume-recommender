import html
import random
from urllib.parse import quote
import pandas as pd
import streamlit as st

from recommender import (
    get_accord_options,
    get_brand_options,
    get_perfume_details,
    get_perfume_names_by_brand,
    recommend_by_condition,
    recommend_by_hybrid,
    recommend_by_knn,
    recommend_by_scent_tfidf,
    recommend_popular,
    recommend_popular_random,
)

st.set_page_config(
    page_title="香水推薦系統 | Fragrance Recommender",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

FALLBACK_PERFUME_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 240" width="200" height="240">
  <rect width="200" height="240" rx="16" fill="#f5f2eb"/>
  <rect x="76" y="28" width="48" height="28" rx="6" fill="#c8b08a"/>
  <rect x="86" y="56" width="28" height="16" fill="#d9c6a5"/>
  <rect x="48" y="72" width="104" height="132" rx="18" fill="#fffdf9" stroke="#c8b08a" stroke-width="4"/>
  <rect x="64" y="106" width="72" height="58" rx="6" fill="#f0e6d2"/>
  <text x="100" y="139" text-anchor="middle" font-family="Georgia, serif" font-size="13" fill="#7c6848">PERFUME</text>
</svg>"""
FALLBACK_IMAGE_URI = f"data:image/svg+xml;utf8,{quote(FALLBACK_PERFUME_SVG)}"

MODES = {
    "popular": "模式一  \n新手入門熱門榜  \n(Popular)",
    "condition": "模式二  \n情境與香調篩選  \n(Condition)",
    "tfidf": "模式三  \n香材相似  \n(TF-IDF)",
    "knn": "模式四  \n屬性相似  \n(KNN)",
    "hybrid": "模式五  \n混合加權  \n(Hybrid)",
}

MODE_DESCRIPTIONS = {
    "popular": "適合剛接觸香水的新手：依全球評論加權評分挑選最受歡迎的經典款，也可從前 1500 名隨機探索。",
    "condition": "不需知道香水名稱，直接依品牌、主香調（支援中英文搜尋）、性別與最低評分挑選。",
    "tfidf": "選擇一支基準香水，依據前中後調香材組成尋找氣味最相似的香水。",
    "knn": "綜合比較評分、評價熱度、發行年份、性別與主香調，找出整體定位相近的香水。",
    "hybrid": "自由調整 TF-IDF 氣味相似度與 KNN 綜合屬性的權重比例，兼顧氣味與年份評價。",
}

GENDER_OPTIONS = {
    "All": "不限性別 (All)",
    "women": "女香 (Women)",
    "men": "男香 (Men)",
    "unisex": "中性香 (Unisex)",
}

ACCORD_ZH_MAP = {
    "All": "不限香調",
    "citrus": "柑橘調",
    "woody": "木質調",
    "fruity": "果香調",
    "white floral": "白花香調",
    "floral": "花香調",
    "aromatic": "馥奇／芳香調",
    "warm spicy": "溫暖辛辣調",
    "amber": "琥珀調",
    "sweet": "甜香調",
    "vanilla": "香草調",
    "rose": "玫瑰調",
    "powdery": "粉質調",
    "fresh spicy": "清新辛辣調",
    "green": "綠葉／草本調",
    "musky": "麝香調",
    "leather": "皮革調",
    "oud": "沉香／烏木調",
    "aquatic": "水生調",
    "fresh": "清新調",
    "marine": "海洋調",
    "iris": "鳶尾花調",
    "ozonic": "臭氧／空氣感調",
    "yellow floral": "黃花香調",
    "lavender": "薰衣草調",
    "patchouli": "廣藿香調",
    "tropical": "熱帶水果調",
    "almond": "杏仁調",
    "soft spicy": "柔和辛香調",
    "caramel": "焦糖調",
    "tobacco": "菸草調",
    "earthy": "泥土／大地調",
    "coconut": "椰子調",
    "honey": "蜂蜜調",
    "tuberose": "晚香玉調",
    "cherry": "櫻桃調",
    "violet": "紫羅蘭調",
    "lactonic": "奶香調",
    "aldehydic": "醛香調",
    "cacao": "可可調",
    "smoky": "煙燻調",
    "mossy": "苔蘚調",
    "coffee": "咖啡調",
    "animalic": "動物香調",
    "herbal": "草藥調",
    "nutty": "堅果調",
    "mineral": "礦物調",
    "anis": "八角茴香調",
    "cinnamon": "肉桂調",
    "chocolate": "巧克力調",
    "coca-cola": "可樂調",
    "balsamic": "樹脂香脂調",
    "metallic": "金屬調",
    "salty": "鹹海鹽調",
    "soapy": "皂感潔淨調",
    "champagne": "香檳氣泡調",
    "whiskey": "威士忌酒香調",
    "savory": "鹹香調",
    "vinyl": "黑膠／乙烯基調",
    "sand": "沙石調",
    "beeswax": "蜂蠟調",
    "industrial glue": "工業膠水調",
    "oriental": "東方調",
    "rum": "蘭姆酒調",
    "asphault": "柏油瀝青調",
    "plastic": "塑膠感調",
    "rubber": "橡膠調",
}


def format_accord_label(accord: str) -> str:
    """將主香調英文名稱格式化為『中文 (英文)』。"""
    key = str(accord or "").strip()
    if not key:
        return "無資料"
    zh = ACCORD_ZH_MAP.get(key) or ACCORD_ZH_MAP.get(key.lower())
    return f"{zh} ({key})" if zh else key


def format_notes(notes_value: object, max_len: int = 75) -> str:
    """格式化香調文字，處理缺失值並避免卡片過長。"""
    text = str(notes_value or "").strip()
    if not text or text.lower() == "nan":
        return "無資料"
    if len(text) > max_len:
        return text[: max_len - 1].rstrip(", ") + "…"
    return text


def render_perfume_image(image_url: object, alt_text: str) -> None:
    """渲染香水瓶圖片；若網址無效或外部載入失敗則自動切換為預設圖示。"""
    raw_url = str(image_url or "").strip()
    src = raw_url if raw_url.startswith(("http://", "https://")) else FALLBACK_IMAGE_URI
    safe_src = html.escape(src, quote=True)
    safe_fallback = html.escape(FALLBACK_IMAGE_URI, quote=True)
    safe_alt = html.escape(alt_text, quote=True)

    st.markdown(
        f"""
        <div style="display:flex;justify-content:center;align-items:center;
                    background:#ffffff;border-radius:10px;padding:8px;
                    height:220px;overflow:hidden;margin-bottom:10px;">
            <img src="{safe_src}" alt="{safe_alt}"
                 onerror="this.onerror=null;this.src='{safe_fallback}';"
                 style="max-height:204px;max-width:100%;object-fit:contain;border-radius:6px;" />
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_perfume_card(row: pd.Series, score_col: str | None, score_label: str) -> None:
    """在欄位中繪製單張香水推薦卡片。"""
    brand = str(row.get("Brand", "") or "").strip() or "未知品牌"
    perfume = str(row.get("Perfume", "") or "").strip() or str(row.get("display_name", ""))
    gender = str(row.get("Gender", "") or "").strip()
    accord1 = str(row.get("mainaccord1", "") or "").strip()
    rating_val = row.get("Rating Value", 0.0)
    rating_cnt = int(row.get("Rating Count", 0))
    year = int(row.get("Year", 0))

    render_perfume_image(row.get("image_url"), f"{brand} - {perfume}")

    st.caption(f"{brand}  |  {gender}" + (f"  |  {year}" if year > 0 else ""))
    st.markdown(f"**{perfume}**")

    if score_col and score_col in row and pd.notna(row[score_col]):
        score_text = (
            f"{float(row[score_col]):.3f}"
            if score_col == "weighted_score"
            else str(row[score_col])
        )
        st.markdown(
            f"**{score_label}：** `{score_text}`　|　⭐ `{rating_val:.2f}` ({rating_cnt:,})"
        )
    else:
        st.markdown(f"⭐ `{rating_val:.2f}` ({rating_cnt:,})")

    if score_col == "綜合相似度" and "氣味相似度" in row and "屬性相似度" in row:
        st.caption(f"TF-IDF 氣味：{row['氣味相似度']}　|　KNN 屬性：{row['屬性相似度']}")
    elif "popular_rank" in row and pd.notna(row["popular_rank"]):
        st.caption(f"熱門榜原始排名：第 {int(row['popular_rank'])} 名")

    if accord1:
        st.caption(f"主香調：{format_accord_label(accord1)}")

    st.markdown(
        f"""
        <div style="font-size:0.86rem;line-height:1.5;margin:6px 0 12px 0;">
            <div><b>前調：</b>{html.escape(format_notes(row.get("Top")))}</div>
            <div><b>中調：</b>{html.escape(format_notes(row.get("Middle")))}</div>
            <div><b>後調：</b>{html.escape(format_notes(row.get("Base")))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    perfume_url = str(row.get("url", "") or "").strip()
    if perfume_url.startswith(("http://", "https://")):
        st.link_button("前往 Fragrantica", perfume_url, use_container_width=True)
    else:
        st.button("無外部連結", disabled=True, use_container_width=True, key=f"nolink_{perfume}_{brand}")


def render_reference_banner(target_name: str) -> None:
    """顯示相似度推薦的基準香水資訊。"""
    details = get_perfume_details(target_name)
    with st.container(border=True):
        img_col, info_col = st.columns([1, 4])
        with img_col:
            render_perfume_image(details.get("image_url"), target_name)
        with info_col:
            st.subheader(f"基準香水：{details['Brand']} - {details['Perfume']}")
            st.caption(
                f"性別：{details['Gender']}　|　年份：{int(details['Year'])}　|　"
                f"評分：⭐ {details['Rating Value']:.2f} ({int(details['Rating Count']):,} 則評價)　|　"
                f"主香調：{format_accord_label(details['mainaccord1'])}"
            )
            st.write(f"**前調 (Top)：** {format_notes(details.get('Top'), max_len=200)}")
            st.write(f"**中調 (Middle)：** {format_notes(details.get('Middle'), max_len=200)}")
            st.write(f"**後調 (Base)：** {format_notes(details.get('Base'), max_len=200)}")
            target_url = str(details.get("url", "") or "").strip()
            if target_url.startswith(("http://", "https://")):
                st.link_button("查看基準香水 Fragrantica 頁面", target_url)


def render_top_k_slider(max_top_k: int) -> int:
    """渲染主畫面推薦數量滑桿，並於切換模式時自動限縮上限。"""
    if "top_k_value" not in st.session_state:
        st.session_state["top_k_value"] = 8
    st.session_state["top_k_value"] = min(st.session_state["top_k_value"], max_top_k)

    return st.slider(
        "推薦數量 (top_k)",
        min_value=1,
        max_value=max_top_k,
        step=1,
        key="top_k_value",
    )


def main() -> None:
    st.title("🧴 香水智慧推薦系統")

    brand_options = get_brand_options()
    accord_options = get_accord_options()
    default_perfume = "Chanel - Bleu De Chanel"

    if "active_mode" not in st.session_state:
        st.session_state["active_mode"] = "popular"

    def _select_mode(new_mode: str) -> None:
        st.session_state["active_mode"] = new_mode

    def _set_popular_random() -> None:
        st.session_state["popular_random_seed"] = random.randint(0, 10**9)

    def _reset_popular_random() -> None:
        st.session_state["popular_random_seed"] = None

    st.markdown(
        """
        <style>
        .st-key-mode_nav_bar button {
            min-height: 112px;
            border-radius: 16px;
            padding: 12px 8px;
        }
        .st-key-mode_nav_bar button[kind="primary"] {
            background-color: #5ca4f6;
            border-color: #5ca4f6;
            color: #ffffff;
        }
        .st-key-mode_nav_bar button[kind="primary"]:hover {
            background-color: #4692eb;
            border-color: #4692eb;
        }
        .st-key-mode_nav_bar button p {
            font-size: 0.94rem;
            line-height: 1.35;
            text-align: center;
            margin: 0;
        }
        .st-key-mode_nav_bar button p::first-line {
            font-size: 1.38rem;
            font-weight: 700;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="mode_nav_bar"):
        nav_cols = st.columns(len(MODES))
        for col, (key, label) in zip(nav_cols, MODES.items()):
            is_active = st.session_state["active_mode"] == key
            with col:
                st.button(
                    label,
                    key=f"mode_btn_{key}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                    on_click=_select_mode,
                    args=(key,),
                )

    mode_key = st.session_state["active_mode"]

    selected_perfume = default_perfume
    target_brand_choice = "All"
    selected_brand = "All"
    selected_accord = "woody"
    selected_gender = "All"
    min_rating = 4.0
    alpha = 0.5
    popular_pool_size = 1500

    with st.container(border=True):
        st.caption(MODE_DESCRIPTIONS[mode_key])

        if mode_key == "popular":
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            with c1:
                selected_gender = st.selectbox(
                    "性別分類",
                    options=list(GENDER_OPTIONS.keys()),
                    format_func=lambda k: GENDER_OPTIONS[k],
                    index=0,
                    key="popular_gender",
                )
            with c2:
                top_k = render_top_k_slider(max_top_k=100)

            p1, p2 = st.columns([2, 1], vertical_alignment="center")
            with p1:
                popular_pool_size = st.select_slider(
                    "隨機抽樣範圍（熱門榜前 N 名）",
                    options=[1] + list(range(100, 1501, 100)),
                    value=1500,
                    key="popular_pool_size",
                )
            with p2:
                st.button(
                    f"🎲 隨機推薦（前 {popular_pool_size} 名）",
                    key="popular_random_btn",
                    use_container_width=True,
                    on_click=_set_popular_random,
                )
                if st.session_state.get("popular_random_seed") is not None:
                    st.button(
                        "🏆 回到依序熱門排行榜",
                        key="popular_reset_btn",
                        use_container_width=True,
                        on_click=_reset_popular_random,
                    )

        elif mode_key == "condition":
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            with c1:
                selected_brand = st.selectbox(
                    "品牌篩選",
                    options=["All"] + brand_options,
                    index=0,
                    format_func=lambda b: "不限品牌 (All)" if b == "All" else b,
                    help="支援輸入品牌關鍵字搜尋",
                    key="cond_brand",
                )
            with c2:
                accord_choices = ["All"] + accord_options
                default_accord_idx = accord_choices.index("woody") if "woody" in accord_choices else 0
                selected_accord = st.selectbox(
                    "主香調篩選",
                    options=accord_choices,
                    index=default_accord_idx,
                    format_func=format_accord_label,
                    help="支援輸入中文或英文香調關鍵字搜尋",
                    key="cond_accord",
                )
            with c3:
                selected_gender = st.selectbox(
                    "性別分類",
                    options=list(GENDER_OPTIONS.keys()),
                    format_func=lambda k: GENDER_OPTIONS[k],
                    index=2,  # 預設 men
                    key="cond_gender",
                )
            s1, s2 = st.columns(2, vertical_alignment="bottom")
            with s1:
                min_rating = st.slider(
                    "最低評分門檻 (Rating Value)",
                    min_value=1.0,
                    max_value=4.8,
                    value=4.0,
                    step=0.1,
                    key="cond_min_rating",
                )
            with s2:
                top_k = render_top_k_slider(max_top_k=50)

        else:
            r1c1, r1c2, r1c3 = st.columns([1.2, 2.0, 1.3], vertical_alignment="bottom")
            with r1c1:
                source_brand = st.selectbox(
                    "基準品牌",
                    options=["All"] + brand_options,
                    index=0,
                    format_func=lambda b: "全部品牌 (All)" if b == "All" else b,
                    help="可先鎖定單一品牌，縮小基準香水搜尋範圍",
                    key=f"source_brand_{mode_key}",
                )
            perfume_options = get_perfume_names_by_brand(source_brand)
            default_idx = (
                perfume_options.index(default_perfume)
                if default_perfume in perfume_options
                else 0
            )
            with r1c2:
                selected_perfume = st.selectbox(
                    "基準香水",
                    options=perfume_options,
                    index=default_idx,
                    placeholder="輸入品牌或香水名稱...",
                    help="支援輸入品牌或香水關鍵字搜尋",
                    key=f"perfume_select_{mode_key}_{source_brand}",
                )
            with r1c3:
                target_brand_choice = st.selectbox(
                    "推薦限定品牌",
                    options=["All", "__SAME__"] + brand_options,
                    index=0,
                    format_func=lambda b: (
                        "不限品牌（全站推薦）"
                        if b == "All"
                        else ("僅限與基準香水同品牌" if b == "__SAME__" else f"僅限 {b}")
                    ),
                    help="可限定推薦結果僅顯示同品牌或指定品牌",
                    key=f"target_brand_{mode_key}",
                )

            if mode_key == "hybrid":
                r2c1, r2c2 = st.columns(2, vertical_alignment="top")
                with r2c1:
                    alpha = st.slider(
                        "氣味 vs. 屬性權重 (α)",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.5,
                        step=0.05,
                        help="Total Score = α × Sim(TF-IDF) + (1 - α) × Sim(KNN)",
                        key="hybrid_alpha",
                    )
                    st.caption(
                        f"目前比例：**{int(round(alpha * 100))}%** 氣味相似度 (TF-IDF) ＋ "
                        f"**{int(round((1 - alpha) * 100))}%** 屬性相似度 (KNN)"
                    )
                with r2c2:
                    top_k = render_top_k_slider(max_top_k=50)
            else:
                top_k = render_top_k_slider(max_top_k=50)

    if mode_key in ("tfidf", "knn", "hybrid"):
        effective_target_brand = (
            str(get_perfume_details(selected_perfume)["Brand"])
            if target_brand_choice == "__SAME__"
            else target_brand_choice
        )
    else:
        effective_target_brand = "All"

    if mode_key == "popular":
        random_seed = st.session_state.get("popular_random_seed")
        if random_seed is not None:
            results = recommend_popular_random(
                gender=selected_gender,
                top_k=top_k,
                pool_size=popular_pool_size,
                random_state=random_seed,
            )
            st.info(
                f"🎲 目前為隨機推薦模式：從熱門榜前 {popular_pool_size} 名中隨機抽選 {len(results)} 款香水。"
            )
        else:
            results = recommend_popular(gender=selected_gender, top_k=top_k)
        score_col, score_label = "weighted_score", "加權評分"
    elif mode_key == "condition":
        results = recommend_by_condition(
            accord=selected_accord,
            gender=selected_gender,
            min_rating=min_rating,
            top_k=top_k,
            brand=selected_brand,
        )
        score_col, score_label = "weighted_score", "加權評分"
    elif mode_key == "tfidf":
        target_name, results = recommend_by_scent_tfidf(
            selected_perfume, top_k=top_k, target_brand=effective_target_brand
        )
        render_reference_banner(target_name)
        score_col, score_label = "氣味相似度", "氣味相似度"
    elif mode_key == "knn":
        target_name, results = recommend_by_knn(
            selected_perfume, top_k=top_k, target_brand=effective_target_brand
        )
        render_reference_banner(target_name)
        score_col, score_label = "屬性相似度", "屬性相似度"
    else:
        target_name, results = recommend_by_hybrid(
            selected_perfume,
            alpha=alpha,
            top_k=top_k,
            target_brand=effective_target_brand,
        )
        render_reference_banner(target_name)
        score_col, score_label = "綜合相似度", "綜合相似度"

    if results.empty:
        st.info("找不到符合條件的香水，請嘗試放寬篩選條件。")
        return

    st.markdown(f"共為您推薦 **{len(results)}** 款香水：")

    records = [row for _, row in results.iterrows()]
    for start in range(0, len(records), 4):
        cols = st.columns(4)
        for offset, row in enumerate(records[start : start + 4]):
            with cols[offset]:
                with st.container(border=True):
                    render_perfume_card(row, score_col=score_col, score_label=score_label)


if __name__ == "__main__":
    main()
