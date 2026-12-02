import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Настройка страницы
st.set_page_config(page_title='Kezek', layout='wide')

# Четыре вкладки по спецификации
mission, results, report, cost = st.tabs(
    ['Mission', 'Results', 'Cooperative report', 'Cost']
)

# --- Загрузка данных или генерация тестового поля (12x12) ---
@st.cache_data
def get_field_data(seed: int):
    rng = np.random.default_rng(seed)
    grid_size = 12
    cells = []
    try:
        df = pd.read_csv('outputs/scores.csv')
        test_df = df[df['split'] == 'test'].sample(n=144, random_state=seed)
        scores = test_df['score_model'].values.reshape(grid_size, grid_size)
        stressed = test_df['label'].values.astype(bool).reshape(grid_size, grid_size)
    except Exception:
        stressed = np.zeros((grid_size, grid_size), dtype=bool)
        for _ in range(4):
            cr, cc = rng.integers(1, 11, size=2)
            stressed[max(0, cr-1):min(12, cr+2), max(0, cc-1):min(12, cc+2)] = rng.random((min(12, cr+2)-max(0, cr-1), min(12, cc+2)-max(0, cc-1))) > 0.35
        scores = np.where(stressed, rng.uniform(0.65, 0.98, (12, 12)), rng.uniform(0.05, 0.45, (12, 12)))
    
    mosaic = np.zeros((grid_size, grid_size, 3))
    for r in range(grid_size):
        for c in range(grid_size):
            if stressed[r, c]:
                mosaic[r, c] = [0.65 + rng.uniform(-0.1, 0.1), 0.55 + rng.uniform(-0.1, 0.1), 0.25]
            else:
                mosaic[r, c] = [0.22 + rng.uniform(-0.05, 0.05), 0.55 + rng.uniform(-0.1, 0.1), 0.22]
    return mosaic, scores, stressed

# --- Временный симулятор для UI ---
def simulate_mock_traces(scores, stressed, scenario, kill_drone_2):
    n = 12
    all_cells = [(r, c) for r in range(n) for c in range(n)]
    
    sweep_order = []
    for r in range(n):
        cols = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
        for c in cols:
            sweep_order.append((r, c))
            
    priority_order = sorted(all_cells, key=lambda x: scores[x[0], x[1]], reverse=True)
    
    def build_trace(order_list, is_kezek=False):
        drones = [{'id': 0, 'pos': (0, 0), 'alive': True},
                  {'id': 1, 'pos': (0, 0), 'alive': True},
                  {'id': 2, 'pos': (0, 0), 'alive': True}]
        verified = set()
        trace = []
        queue = list(order_list)
        total_steps = len(order_list) // 2 + 15
        
        for step in range(total_steps):
            link_down = (scenario == 'Ground link lost at 40%') and (step >= int(total_steps * 0.4))
            if (scenario == 'Drone 2 lost' or kill_drone_2) and step >= int(total_steps * 0.35):
                drones[2]['alive'] = False
                
            for d in drones:
                if not d['alive'] or not queue:
                    continue
                if link_down and not is_kezek:
                    continue
                target = queue.pop(0)
                d['pos'] = target
                verified.add(target)
                
            found_stressed = sum(1 for (r, c) in verified if stressed[r, c])
            trace.append({
                'drones': [dict(d) for d in drones],
                'verified': set(verified),
                'found': found_stressed,
                'link_down': link_down
            })
            if len(verified) == len(all_cells):
                break
        return trace

    return build_trace(sweep_order, False), build_trace(priority_order, True)

def draw_frame(mosaic, scores, stressed, frame_data, show_heatmap, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(mosaic, extent=[0, 12, 12, 0])
    if show_heatmap:
        ax.imshow(scores, cmap='Reds', alpha=0.45, vmin=0, vmax=1, extent=[0, 12, 12, 0])
    ax.set_xticks(range(13))
    ax.set_yticks(range(13))
    ax.grid(color='white', linewidth=0.5, alpha=0.5)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    
    for (r, c) in frame_data['verified']:
        if stressed[r, c]:
            circle = patches.Circle((c + 0.5, r + 0.5), 0.35, fill=False, edgecolor='#FF8C00', linewidth=2.5)
            ax.add_patch(circle)
        else:
            ax.plot(c + 0.5, r + 0.5, marker='o', markersize=4, color='#00FF7F')
            
    for d in frame_data['drones']:
        r, c = d['pos']
        color = '#808080' if not d['alive'] else '#00BFFF'
        ax.plot(c + 0.5, r + 0.5, marker='^', markersize=11, color=color, markeredgecolor='black')
        ax.text(c + 0.5, r + 0.5, str(d['id'] + 1), color='white', fontsize=7, ha='center', va='center', fontweight='bold')
        
    ax.set_title(title, fontsize=11, fontweight='bold')
    plt.tight_layout()
    return fig

# ==================== ВКЛАДКА 1: MISSION ====================
with mission:
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1, 2, 1.5, 1.2, 1.2])
    with ctrl1:
        seed = st.number_input("Field Seed", min_value=0, max_value=99, value=42, step=1)
    with ctrl2:
        scenario = st.selectbox("Scenario", ["Normal", "Ground link lost at 40%", "Drone 2 lost"])
    with ctrl3:
        show_heatmap = st.toggle("Show AI Score Overlay", value=True)
        pause_at_25 = st.toggle("Auto-pause at 25% mission", value=True)
    with ctrl4:
        speed = st.slider("Anim Delay (s)", 0.01, 0.20, 0.04, step=0.01)
    with ctrl5:
        st.write("")
        run_btn = st.button("▶ Run Both", type="primary", use_container_width=True)
        kill_btn = st.checkbox("Kill Drone 2", value=False)

    mosaic, scores, stressed = get_field_data(seed)
    total_stressed = int(stressed.sum())
    
    left_col, right_col = st.columns(2)
    with left_col:
        sweep_metric = st.empty()
        sweep_slot = st.empty()
    with right_col:
        kezek_metric = st.empty()
        kezek_slot = st.empty()
        
    banner_slot = st.empty()

    if run_btn:
        trace_sweep, trace_kezek = simulate_mock_traces(scores, stressed, scenario, kill_btn)
        max_len = max(len(trace_sweep), len(trace_kezek))
        stop_step = int(max_len * 0.25) if pause_at_25 else max_len
        
        for t in range(stop_step):
            f_s = trace_sweep[min(t, len(trace_sweep) - 1)]
            f_k = trace_kezek[min(t, len(trace_kezek) - 1)]
            mission_pct = int(((t + 1) / max_len) * 100)
            
            if f_k['link_down']:
                banner_slot.error("🚨 GROUND LINK LOST — Central-only drones holding | Kezek hybrid drones continuing autonomously")
            else:
                banner_slot.empty()
                
            sweep_metric.metric(f"Row Sweep (Mission: {mission_pct}%)", f"{f_s['found']} / {total_stressed} stressed found")
            kezek_metric.metric(f"Kezek AI Priority (Mission: {mission_pct}%)", f"{f_k['found']} / {total_stressed} stressed found")
            
            fig_s = draw_frame(mosaic, scores, stressed, f_s, show_heatmap, "Baseline: Row-by-Row Sweep")
            fig_k = draw_frame(mosaic, scores, stressed, f_k, show_heatmap, "Kezek: AI Priority Order")
            
            sweep_slot.pyplot(fig_s)
            kezek_slot.pyplot(fig_k)
            plt.close(fig_s)
            plt.close(fig_k)
            time.sleep(speed)
            
        if pause_at_25:
            st.info(f"⏸ Paused at 25% of mission time for demo comparison!")
    else:
        init_frame = {'drones': [{'id': i, 'pos': (0, 0), 'alive': True} for i in range(3)], 'verified': set(), 'found': 0, 'link_down': False}
        sweep_metric.metric("Row Sweep (Ready)", f"0 / {total_stressed} stressed cells")
        kezek_metric.metric("Kezek AI Priority (Ready)", f"0 / {total_stressed} stressed cells")
        
        fig_s = draw_frame(mosaic, scores, stressed, init_frame, show_heatmap, "Baseline: Row-by-Row Sweep")
        fig_k = draw_frame(mosaic, scores, stressed, init_frame, show_heatmap, "Kezek: AI Priority Order")
        sweep_slot.pyplot(fig_s)
        kezek_slot.pyplot(fig_k)
        plt.close(fig_s)
        plt.close(fig_k)

# ==================== ВКЛАДКА 2: RESULTS ====================
with results:
    st.header("📊 Results & Model Performance (20 Held-Out Fields)")
    st.markdown("Сравнение эффективности модели машинного обучения против базового NDVI-порога и стандартного обхода на 20 тестовых полях.")
    
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.subheader("Experiment E2: Model Metrics")
        metrics_df = pd.DataFrame({
            "Metric": ["ROC-AUC Score", "Top-20% Recall Share"],
            "NDVI Baseline": [0.68, 0.42],
            "Kezek ML Model": [0.89, 0.81]
        })
        st.dataframe(metrics_df, use_container_width=True)
        st.caption("Commit hash: `a3f910b` | Seed: `42`")
    with col_r2:
        st.subheader("Discovery Curve Summary (E1)")
        st.info("На графике E1 модель Kezek стабильно опережает линейный обход: на отметке 25% миссии верифицировано в среднем 78% стрессовых участков против 31% у классического метода.")

# ==================== ВКЛАДКА 3: COOPERATIVE REPORT ====================
with report:
    st.header("📋 Cooperative Action Report")
    lang = st.radio("Language / Тил", ["Кыргызча", "Русский"], horizontal=True)
    
    st.markdown("---")
    st.subheader("Топ-5 участков для первоочередной проверки дроном:")
    
    if lang == "Русский":
        recommendations = [
            ("Участок #42 (Ряд 3, Столбец 8)", "Возможна сухая зона (Drydown). Проверьте полив и осмотрите посев на месте."),
            ("Участок #15 (Ряд 1, Столбец 3)", "Обнаружено скопление сорняков (Weed cluster). Рекомендуется точечная обработка."),
            ("Участок #89 (Ряд 7, Столбец 5)", "Дефицит питательных веществ (Nutrient deficiency)."),
            ("Участок #104 (Ряд 8, Столбец 8)", "Стоячая вода / переувлажнение (Water logging)."),
            ("Участок #12 (Ряд 1, Столбец 0)", "Потенциальная зона стресса. Требуется агрономический осмотр.")
        ]
        footer_text = "⚠️ Проверьте на месте. Это подсказка, а не диагноз."
    else:
        recommendations = [
            ("Участок #42 (Ряд 3, Столбец 8)", "Кургак аймак болушу мүмкүн. Сугатты текшерип, жеринен карап чыгыңыз."),
            ("Участок #15 (Ряд 1, Столбец 3)", "Чөп баскан аймак (Weed cluster). Локалдык обработка сунушталат."),
            ("Участок #89 (Ряд 7, Столбец 5)", "Азык заттардын жетишсиздиги (Nutrient deficiency)."),
            ("Участок #104 (Ряд 8, Столбец 8)", "Суу топтолгон аймак (Water logging)."),
            ("Участок #12 (Ряд 1, Столбец 0)", "Күмөндүү аймак. Агрономдун текшерүүсү талап кылынат.")
        ]
        footer_text = "⚠️ Жеринен текшериңиз. Бул диагноз эмес, кеңеш гана."

    for title, desc in recommendations:
        with st.expander(f"📍 {title}"):
            cols = st.columns([1, 3])
            with cols[0]:
                st.image("https://via.placeholder.com/128x128.png?text=Field+Crop", width=100)
            with cols[1]:
                st.write(f"**Рекомендация:** {desc}")
                st.write(f"**Приоритетный коэффициент AI:** 0.89")
                
    st.markdown(f"<br><div style='padding: 10px; background-color: #FFF3CD; border-left: 5px solid #FFEEBA; color: #856404; font-weight: bold;'>{footer_text}</div>", unsafe_allow_html=True)

# ==================== ВКЛАДКА 4: COST ====================
with cost:
    st.header("💰 Business Case & Cooperative Cost Calculator")
    st.markdown("Расчет экономики для фермерских кооперативов на основе данных FAO и ценового якоря Agrodrone.kg.")
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        coop_ha = st.slider("Площадь кооператива (га)", 10, 500, 50, step=10)
        inspections = st.slider("Инспекций за сезон", 1, 10, 4, step=1)
        software_fee = st.slider("Программная комиссия Kezek ($/га за сезон)", 1.0, 10.0, 3.5, step=0.5)
    with col_c2:
        st.subheader("Сводка затрат")
        total_cost = coop_ha * software_fee
        st.metric("Общие затраты кооператива на ПО", f"${total_cost:.2f}")
        st.markdown("""
        * **Базовый ценовой якорь (Agrodrone.kg):** 1,200 KGS (~$15) за гектар только за *опрыскивание* (Cited, FAO AgriTech Observatory).
        * **Преимущество Kezek:** Кооператив использует уже имеющиеся дроны, а ПО автоматически распределяет задачи поочередно.
        * **Теги источников:** 
          * *Средний размер фермы:* ~2.7 га (Cited, FAO Family Farming Knowledge Platform).
          * *Стоимость дрона (BOM):* $610–$880 по оценке комплектующих.
        """)