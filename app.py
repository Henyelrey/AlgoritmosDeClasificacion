import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import traceback
from model import MLModel

st.set_page_config(page_title="Predictor Analítico Estudiantil", layout="wide")

if "ml_engine" not in st.session_state:
    st.session_state.ml_engine = MLModel()
    st.session_state.ready = False
    st.session_state.modo = None
    st.session_state.log_text = "> Sistema listo. Configura los parámetros en el panel izquierdo...\n"

st.markdown("""
<style>
    .stApp { background-color: #0E1117; color: #FFFFFF; }
    [data-testid="stMetricValue"] { color: #00BCD4 !important; font-size: 22px !important; }
    [data-testid="stMetricLabel"] { font-size: 14px !important; color: #AAAAAA !important; }
    div.stButton > button:first-child { background-color: #00BCD4 !important; color: #000000 !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🎓 Machine Learning: Análisis y Predicción Estudiantil")

col_main, col_console = st.columns([7, 3])

with col_console:
    st.subheader("🖥️ Consola de Ejecución")
    console_placeholder = st.empty()
    console_placeholder.code(st.session_state.log_text, language='bash')

def update_console(msg):
    st.session_state.log_text += f"> {msg}\n"
    console_placeholder.code(st.session_state.log_text, language='bash')

# --- MENÚ LATERAL ---
with st.sidebar:
    st.header("⚙️ Configuración")
    
    modo = st.radio("Selecciona el Modo de Datos:", ["1 Archivo (División Automática)", "2 Archivos (Train y Test Físicos)"])
    threshold = st.slider("Nota Mínima para Aprobar (Target >=):", min_value=0, max_value=20, value=13, step=1)
    k_clusters = st.number_input("Número de Clústeres (Segmentación):", min_value=2, max_value=10, value=3, step=1)
    
    # Lógica Modo 1
    if modo == "1 Archivo (División Automática)":
        uploaded_file = st.file_uploader("Sube tu archivo (CSV):", type="csv")
        test_ratio = st.slider("Partición de Prueba (Test Size):", 0.1, 0.5, 0.3, 0.05)
        
        # EL BUG ESTABA AQUÍ: Leemos el CSV y mostramos el Target ANTES del botón
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file, sep=None, engine='python')
            target = st.selectbox("Selecciona el Target:", df.columns, index=len(df.columns)-1)
            
            if st.button("🚀 Procesar Datos"):
                st.session_state.ready = False
                st.session_state.modo = 1
                st.session_state.log_text = "> Iniciando Modo 1...\n"
                try:
                    update_console(f"Categorizando {target} >= {threshold} y limpiando...")
                    st.session_state.ml_engine.process_single_dataset(df, target, threshold, test_ratio)
                    update_console(f"Clustering K={k_clusters}...")
                    st.session_state.ml_engine.run_clustering(k_clusters)
                    update_console("Entrenando modelos...")
                    st.session_state.ml_engine.run_classification(logger=update_console)
                    st.session_state.ready = True
                    update_console("✅ Listo!")
                except Exception as e:
                    update_console(f"[ERROR]: {str(e)}")
                    update_console(traceback.format_exc())
    
    # Lógica Modo 2
    else:
        file_train = st.file_uploader("Sube Train Data (Entrenamiento):", type="csv", key="t1")
        file_test = st.file_uploader("Sube Test Data (Prueba):", type="csv", key="t2")
        
        # EL BUG ESTABA AQUÍ: Leemos los CSV y mostramos el Target ANTES del botón
        if file_train is not None and file_test is not None:
            df_train = pd.read_csv(file_train, sep=None, engine='python')
            df_test = pd.read_csv(file_test, sep=None, engine='python')
            target = st.selectbox("Selecciona el Target:", df_train.columns, index=len(df_train.columns)-1)
            
            if st.button("🚀 Procesar Datos"):
                st.session_state.ready = False
                st.session_state.modo = 2
                st.session_state.log_text = "> Iniciando Modo 2...\n"
                try:
                    update_console(f"Categorizando {target} >= {threshold} en ambos archivos...")
                    st.session_state.ml_engine.process_two_datasets(df_train, df_test, target, threshold)
                    update_console(f"Clustering K={k_clusters} (sobre datos de Train)...")
                    st.session_state.ml_engine.run_clustering(k_clusters)
                    update_console("Entrenando y Evaluando...")
                    st.session_state.ml_engine.run_classification(logger=update_console)
                    st.session_state.ready = True
                    update_console("✅ Listo!")
                except Exception as e:
                    update_console(f"[ERROR]: {str(e)}")
                    update_console(traceback.format_exc())

# --- RESULTADOS PRINCIPALES ---
with col_main:
    if st.session_state.ready:
        engine = st.session_state.ml_engine
        
        t_tabs = st.tabs(["🧹 1. Datos y Fuga", "🧩 2. Segmentación", "📊 3. Clasificación (Matrices)", "📈 4. Curvas ROC"])
        
        # TAB 1: DATOS Y FUGA
        with t_tabs[0]:
            st.subheader("Transformación y Fuga de Datos (Data Leakage)")
            
            tipo_particion = "División algorítmica de un solo archivo." if st.session_state.modo == 1 else "Aislamiento total usando un archivo exclusivo para entrenar y otro para testear."
            
            st.success(f"""
            **✅ Ingeniería del Target:** Se convirtió la calificación continua a formato Binario. Todo estudiante con nota >= {threshold} se consideró 'Aprobado (1)'.
            
            **✅ Prevención de Data Leakage:** Se eliminaron las variables `G1` y `G2`. Predecir el resultado final conociendo los parciales infla falsamente los modelos. Ahora el algoritmo es forzado a encontrar el éxito basándose únicamente en el entorno del estudiante.
            
            **✅ Partición de Validación:** {tipo_particion}
            """)
            st.write("**Variables Usadas (Predictoras):**", engine.col_types["num"] + engine.col_types["cat"])

        # TAB 2: CLUSTERING
        with t_tabs[1]:
            st.subheader("Análisis Geométrico: Segmentación (Clustering)")
            
            km_sil = engine.clustering_res['kmeans_sil']
            hc_sil = engine.clustering_res['hc_sil']
            
            c_m1, c_m2 = st.columns(2)
            c_m1.metric("Índice Silhouette (K-Means)", f"{km_sil:.4f}")
            c_m2.metric("Índice Silhouette (Jerárquico)", f"{hc_sil:.4f}")
            
            X_pca = engine.clustering_res['X_pca']
            fig_cl, (ax_km, ax_hc) = plt.subplots(1, 2, figsize=(14, 5))
            fig_cl.patch.set_facecolor('#0e1117'); ax_km.set_facecolor('#161b22'); ax_hc.set_facecolor('#161b22')
            ax_km.scatter(X_pca[:, 0], X_pca[:, 1], c=engine.clustering_res['kmeans_labels'], cmap='coolwarm', s=25, alpha=0.7)
            ax_km.set_title("K-Means", color='white'); ax_km.tick_params(colors='white')
            ax_hc.scatter(X_pca[:, 0], X_pca[:, 1], c=engine.clustering_res['hc_labels'], cmap='viridis', s=25, alpha=0.7)
            ax_hc.set_title("Jerárquico", color='white'); ax_hc.tick_params(colors='white')
            st.pyplot(fig_cl)
            
            # Interpretación Dinámica Clustering
            mejor_c = "K-Means" if km_sil > hc_sil else "Jerárquico"
            calidad = "baja cohesión geométrica (grupos muy mezclados)" if max(km_sil, hc_sil) < 0.2 else "estructuras distinguibles en el perfil de los estudiantes"
            
            st.info(f"""
            **💡 Diagnóstico de Clústeres:**
            El algoritmo **{mejor_c}** generó agrupaciones ligeramente mejores. El índice Silhouette obtenido indica que los datos tienen {calidad}. Esto significa que podemos identificar "perfiles tipo" (ej: alumnos con alto apoyo familiar vs alumnos con alto ausentismo) sin importar sus notas.
            """)

        # TAB 3: MATRICES 2x2 Y MÉTRICAS
        with t_tabs[2]:
            st.subheader("Cuadrantes de Confusión y Diagnóstico de Modelos")
            
            for name, metrics in engine.class_res.items():
                st.markdown(f"### 🏷️ Modelo: {name}")
                col_mat, col_met = st.columns([4, 6])
                
                with col_mat:
                    binary_cm = np.array([[metrics['VN'], metrics['FP']], [metrics['FN'], metrics['VP']]])
                    labels = np.array([[f"VN\n{metrics['VN']}", f"FP\n{metrics['FP']}"], [f"FN\n{metrics['FN']}", f"VP\n{metrics['VP']}"]])
                    
                    fig_m, ax_m = plt.subplots(figsize=(4, 3))
                    fig_m.patch.set_facecolor('#0e1117')
                    cax = ax_m.matshow(binary_cm, cmap='Blues')
                    for (i, j), val in np.ndenumerate(binary_cm):
                        color_texto = 'white' if val > (binary_cm.max() / 2) else 'black'
                        ax_m.text(j, i, labels[i, j], ha='center', va='center', color=color_texto, fontweight='bold', fontsize=12)
                    
                    ax_m.set_xticks([0, 1]); ax_m.set_yticks([0, 1])
                    ax_m.set_xticklabels(['Pred. Reprueba', 'Pred. Aprueba'], color='white')
                    ax_m.set_yticklabels(['Real Reprueba', 'Real Aprueba'], color='white')
                    ax_m.tick_params(colors='white')
                    st.pyplot(fig_m)
                    
                with col_met:
                    st.markdown("<br>", unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    m1.metric("Accuracy (Exactitud)", f"{metrics['Accuracy']:.4f}")
                    m2.metric("Precision (Precisión)", f"{metrics['Precision']:.4f}")
                    m3, m4 = st.columns(2)
                    m3.metric("Recall (Sensibilidad)", f"{metrics['Recall']:.4f}")
                    m4.metric("Specificity (Especificidad)", f"{metrics['Specificity']:.4f}")
                    
                    # Interpretación Dinámica de Overfitting y Errores
                    if name != 'Baseline (Dummy)':
                        gap = metrics['Train_Accuracy'] - metrics['Accuracy']
                        if gap > 0.15: diag_over = f"⚠️ **Alerta de Overfitting:** Su precisión en entrenamiento fue {metrics['Train_Accuracy']:.2f}, pero cayó a {metrics['Accuracy']:.2f} en la prueba. Está memorizando datos."
                        else: diag_over = "✅ **Buena Generalización:** El modelo mantuvo un rendimiento estable sin memorizar el ruido de entrenamiento."
                        
                        st.info(f"""
                        **Diagnóstico Automatizado:**
                        * El modelo detectó correctamente a **{metrics['VP']} estudiantes** que iban a aprobar.
                        * **Punto ciego:** Hubo **{metrics['FN']} estudiantes** que sí aprobaron, pero el modelo los clasificó erróneamente como riesgo de reprobar.
                        * {diag_over}
                        """)
                st.markdown("---")

        # TAB 4: CURVAS ROC
        with t_tabs[3]:
            st.subheader("Curvas ROC (Poder de Discriminación)")
            fig_roc, ax_roc = plt.subplots(figsize=(10, 5))
            fig_roc.patch.set_facecolor('#0e1117'); ax_roc.set_facecolor('#161b22')
            
            colors = ['#AEE6F5', '#FFD1DC', '#FFF1A8', '#E0BBE4', '#B0E0A8', '#FFDFD3', '#E6C229']
            for idx, (name, metrics) in enumerate(engine.class_res.items()):
                if metrics['ROC_Data']:
                    fpr, tpr, auc_val = metrics['ROC_Data']
                    ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.4f})', color=colors[idx % len(colors)], linewidth=2.5)
                    
            ax_roc.plot([0, 1], [0, 1], color='#888888', alpha=0.5, linestyle=':')
            ax_roc.set_xlabel('Tasa de Falsos Positivos (1 - Especificidad)', color='white')
            ax_roc.set_ylabel('Tasa de Verdaderos Positivos (Sensibilidad)', color='white')
            ax_roc.legend(loc="lower right", facecolor='#0e1117', labelcolor='white')
            ax_roc.tick_params(colors='white'); ax_roc.grid(True, color='#333333', linestyle=':', alpha=0.6)
            st.pyplot(fig_roc)

            # Extraer mejor AUC dinámicamente
            modelos_auc = {k: v['AUC'] for k, v in engine.class_res.items() if v['AUC'] is not None}
            mejor_auc_mod = max(modelos_auc, key=modelos_auc.get)
            
            st.success(f"""
            **💡 Interpretación de Resultados ROC:**
            El **{mejor_auc_mod}** es estadísticamente el algoritmo más potente de todo el ecosistema (Mayor AUC). Esto indica matemáticamente que, si tomamos un alumno aprobado y uno reprobado al azar, este modelo tiene la mayor probabilidad de asignarles correctamente su clasificación basándose en sus perfiles demográficos.
            """)
    else:
        st.info("👋 Usa el panel izquierdo para seleccionar tu modo de datos, subir tus archivos y configurar el modelo.")