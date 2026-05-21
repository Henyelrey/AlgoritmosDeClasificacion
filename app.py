import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import traceback
from model import MLModel

st.set_page_config(page_title="Advanced Data Science App Dashboard", layout="wide")

if "ml_engine" not in st.session_state:
    st.session_state.ml_engine = MLModel()
    st.session_state.ready = False
    st.session_state.log_text = "> Sistema listo. Esperando carga de archivo CSV...\n"

st.title("Plataforma de Analítica Avanzada e Inteligencia Comercial")

# --- DISTRIBUCIÓN DE PANTALLA PRINCIPAL ---
col_main, col_console = st.columns([7, 3])

with col_console:
    st.subheader("🖥️ Consola de Ejecución en Tiempo Real")
    console_placeholder = st.empty()
    console_placeholder.code(st.session_state.log_text, language='bash')

def update_console(msg):
    st.session_state.log_text += f"> {msg}\n"
    console_placeholder.code(st.session_state.log_text, language='bash')

# --- MENÚ LATERAL DE ENTRADAS ---
with st.sidebar:
    st.header("Configuración de Parámetros")
    uploaded_file = st.file_uploader("Sube tu archivo de datos (CSV):", type="csv")
    
    if uploaded_file is not None:
        try:
            raw_data = pd.read_csv(uploaded_file)
            if st.checkbox("Ver datos crudos (Vista previa)"):
                st.dataframe(raw_data.head(5))
            
            target = st.selectbox("Selecciona el Target para clasificación:", raw_data.columns, index=len(raw_data.columns)-1)
            test_ratio = st.slider("Partición de Prueba (Test Size):", 0.1, 0.5, 0.3, 0.05)
            k_clusters = st.number_input("Número de Clústeres (Segmentación):", min_value=2, max_value=10, value=3, step=1)
            
            if st.button("🚀 Iniciar Procesamiento Completo"):
                st.session_state.log_text = "> Iniciando Pipeline de Cómputo Analítico...\n"
                console_placeholder.code(st.session_state.log_text, language='bash')
                st.session_state.ready = False
                
                try:
                    update_console("Limpiando e inspeccionando dataset...")
                    st.session_state.ml_engine.inspect_and_clean_data(raw_data, target)
                    
                    if st.session_state.ml_engine.target_discretized:
                        update_console(f"⚠️ ¡Target numérico detectado! Convertido automáticamente a categórico en 3 rangos.")
                    
                    update_console("Aplicando partición y escalado aislando conjuntos...")
                    st.session_state.ml_engine.preprocess_and_split(target, test_ratio)
                    
                    update_console(f"Corriendo algoritmos de agrupamiento para K={k_clusters}...")
                    st.session_state.ml_engine.run_clustering(k_clusters)
                    
                    update_console("Iniciando entrenamiento en paralelo de los modelos...")
                    st.session_state.ml_engine.run_classification(logger=update_console)
                    
                    st.session_state.ready = True
                    update_console("✅ ¡Análisis terminado con éxito!")
                except Exception as e:
                    update_console(f"[ERROR CRÍTICO]: {str(e)}")
                    update_console(traceback.format_exc())
        except Exception as e:
            st.error(f"Error al abrir el archivo: {e}")

# --- DESPLIEGUE DE RESULTADOS ---
with col_main:
    if st.session_state.ready:
        engine = st.session_state.ml_engine
        
        # --- GENERACIÓN DE REPORTE DE EXPORTACIÓN (PDF-READY HTML) ---
        metrics_rows = ""
        for name, metrics in engine.class_res.items():
            metrics_rows += f"""
            <tr>
                <td style='padding:8px; border:1px solid #ddd; font-weight:bold;'>{name}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['Accuracy']:.4f}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['Precision']:.4f}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['Specificity']:.4f}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['Recall/Sensitivity']:.4f}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['F1-Score']:.4f}</td>
                <td style='padding:8px; border:1px solid #ddd; text-align:center;'>{metrics['CV_Accuracy']:.4f}</td>
            </tr>
            """
            
        html_report = f"""
        <html>
        <head>
            <style>
                .stApp {{ background-color: #0e1117; color: #fafafa; }}
                [data-testid="stSidebar"] {{ background-color: #161b22; border-right: 1px solid #333; }}
                h1, h2, h3, .stSubheader, p, label {{ color: #ffffff !important; font-family: 'Inter', sans-serif; }}
                [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ color: #e0e0e0 !important; }}
                div.stButton > button:first-child {{
                    background-color: #00bcd4 !important;
                    color: #000000 !important;
                    border: none;
                    border-radius: 4px;
                    font-weight: bold;
                    transition: background-color 0.3s ease;
                }}
                div.stButton > button:first-child:hover {{ background-color: #00d4ff !important; }}
                [data-testid="stMetricValue"] {{ color: #00bcd4 !important; }}
                div.stInfo, div.stSuccess {{
                    background-color: #1a222f !important;
                    color: #e0e0e0 !important;
                    border-left: 5px solid #00bcd4 !important;
                }}
            </style>
        </head>
        <body>
            <h1>📈 Reporte Ejecutivo de Modelado Predictivo y Clustering</h1>
            <p><strong>Estado del Target:</strong> {'Convertido de Continuo a Categórico' if engine.target_discretized else 'Categórico Original'}</p>
            <h2>1. Variables y Limpieza</h2>
            <ul>
                <li><strong>Variables Numéricas:</strong> {', '.join(engine.col_types['num'])}</li>
                <li><strong>Variables Categóricas:</strong> {', '.join(engine.col_types['cat'])}</li>
            </ul>
            <h2>2. Rendimiento de Modelos Predictivos</h2>
            <table style="width:100%; border-collapse:collapse;">
                <thead>
                    <tr style="background-color:#161b22;">
                        <th>Modelo</th><th>Accuracy</th><th>Precision</th><th>Specificity</th><th>Sensitivity / Recall</th><th>F1-Score</th><th>CV Train Accuracy</th>
                    </tr>
                </thead>
                <tbody>{metrics_rows}</tbody>
            </table>
        </body>
        </html>
        """

        st.subheader("📥 Exportación de Resultados")
        st.download_button(
            label="💾 Descargar Reporte Completo (Listo para imprimir a PDF)",
            data=html_report,
            file_name="Reporte_Machine_Learning.html",
            mime="text/html"
        )
        st.markdown("---")

        t_tabs = st.tabs(["🧹 Limpieza y Partición", "🧩 Segmentación", "🌳 Modelos de Clasificación", "📊 Métricas y Curvas ROC"])
        
        # TAB 1: LIMPIEZA
        with t_tabs[0]:
            st.subheader("Tratamiento de Datos y Control de Fuga")
            if engine.target_discretized:
                st.warning(f"ℹ️ El target seleccionado era numérico continuo. Se discretizó en rangos utilizando cuantiles ({', '.join(engine.target_bins_labels)}).")
            
            st.write("**Variables Numéricas Predictoras Identificadas (Permanecen continuas para el entrenamiento):**", engine.col_types["num"])
            st.write("**Variables Categóricas Predictoras Identificadas:**", engine.col_types["cat"])
            st.write("**Valores Nulos Imputados por Columna:**")
            st.json(engine.missing_status)

            # --- INTERPRETACIÓN DINÁMICA TAB 1 ---
            total_nulos = sum(engine.missing_status.values())
            msg_imputacion = ("El dataset está limpio y libre de valores faltantes estructurales." if total_nulos == 0 
                              else f"Se detectaron y corrigieron un total de {total_nulos} valores nulos mediante técnicas de imputación robusta.")
            
            st.info(f"""
            ### 💡 Interpretación Analítica de Datos
            * **Fidelidad Morfológica:** {msg_imputacion} Conservar las variables continuas en su naturaleza numérica exacta (como las dimensiones y factores de forma) permite a los algoritmos trazar hiperplanos geométricos de alta precisión.
            * **Preparación del Target:** Al asegurar que únicamente el Target sea mapeado de forma categórica (detectando `{engine.n_classes}` clases independientes), el flujo cumple rigurosamente las condiciones para activar las métricas discretas de evaluación y matrices probabilísticas.
            """)

        # TAB 2: SEGMENTACIÓN
        with t_tabs[1]:
            st.subheader("Análisis y Visualización de Clústeres (Estructura de Datos)")
            c_m1, c_m2 = st.columns(2)
            km_sil = engine.clustering_res['kmeans_sil']
            hc_sil = engine.clustering_res['hc_sil']
            c_m1.metric("Silhouette Score (K-Means)", f"{km_sil:.4f}")
            c_m2.metric("Silhouette Score (Jerárquico)", f"{hc_sil:.4f}")
            
            st.markdown("### Representación Geométrica de Segmentos (PCA 2D)")
            X_pca = engine.clustering_res['X_pca']
            
            fig_cl, (ax_km, ax_hc) = plt.subplots(1, 2, figsize=(14, 6))
            fig_cl.patch.set_facecolor('#0e1117')
            ax_km.set_facecolor('#161b22')
            ax_hc.set_facecolor('#161b22')
            
            ax_km.scatter(X_pca[:, 0], X_pca[:, 1], c=engine.clustering_res['kmeans_labels'], cmap='coolwarm', s=25, alpha=0.7)
            ax_km.set_title("Clústeres K-Means", color='white', fontsize=12)
            ax_km.tick_params(colors='white', labelsize=9)
            ax_km.grid(True, color='#333333', linestyle='--', alpha=0.5)
            
            ax_hc.scatter(X_pca[:, 0], X_pca[:, 1], c=engine.clustering_res['hc_labels'], cmap='viridis', s=25, alpha=0.7)
            ax_hc.set_title("Clústeres Jerárquicos", color='white', fontsize=12)
            ax_hc.tick_params(colors='white', labelsize=9)
            ax_hc.grid(True, color='#333333', linestyle='--', alpha=0.5)
            st.pyplot(fig_cl)
            
            st.markdown("### Valores Promedio de Variables Numéricas por Clúster")
            st.dataframe(engine.clustering_res['profile_kmeans'])

            # --- INTERPRETACIÓN DINÁMICA TAB 2 ---
            mejor_clusterer = "K-Means" if km_sil > hc_sil else "Jerárquico"
            max_sil = max(km_sil, hc_sil)
            if max_sil > 0.5:
                calidad_segmentos = "alta cohesión y excelente separación espacial. Los clústeres reflejan grupos morfológicos naturales muy marcados."
            elif max_sil > 0.25:
                calidad_segmentos = "una estructura aceptable. Existen densidades claras, pero también zonas compartidas o solapamientos geométricos entre grupos adyacentes."
            else:
                calidad_segmentos = "una estructura difusa. Las variables morfológicas tienden a distribuirse uniformemente, forzando divisiones artificiales."

            st.info(f"""
            ### 💡 Interpretación de la Segmentación (Clustering)
            * **Diagnóstico de Algoritmos:** El modelo **{mejor_clusterer}** ofrece el mejor desempeño sobre este dataset con un Silhouette Score de `{max_sil:.4f}`.
            * **Densidad Estructural:** Este puntaje indica que las variables predictoras manifiestan {calidad_segmentos}
            * **Interpretación de Perfiles:** Al inspeccionar la tabla de promedios por clúster, puedes identificar qué grupo aglutina las instancias de mayores dimensiones (áreas/perímetros mayores) versus las estructuras más compactas u oblongas.
            """)

        # TAB 3: CLASIFICACIÓN
        with t_tabs[2]:
            st.subheader("Rendimiento Computacional de Modelos Predictivos")
            results_table = []
            for name, metrics in engine.class_res.items():
                results_table.append({
                    "Modelo": name,
                    "Accuracy": f"{metrics['Accuracy']:.4f}",
                    "Precision": f"{metrics['Precision']:.4f}",
                    "Specificity": f"{metrics['Specificity']:.4f}",
                    "Recall / Sens.": f"{metrics['Recall/Sensitivity']:.4f}",
                    "F1-Score": f"{metrics['F1-Score']:.4f}",
                    "CV (Train)": f"{metrics['CV_Accuracy']:.4f}",
                    "AUC ROC": f"{metrics['AUC']:.4f}" if metrics['AUC'] else "N/A"
                })
            st.table(pd.DataFrame(results_table).set_index("Modelo"))

            # --- INTERPRETACIÓN DINÁMICA TAB 3 ---
            # Excluir el modelo Dummy para buscar al líder real
            modelos_reales = {k: v for k, v in engine.class_res.items() if "Dummy" not in k}
            best_acc_model = max(modelos_reales.keys(), key=lambda k: modelos_reales[k]['Accuracy'])
            metrics_best = modelos_reales[best_acc_model]
            gap_cv = metrics_best['Accuracy'] - metrics_best['CV_Accuracy']
            
            if gap_cv > 0.05:
                diagnostico_overfitting = f"⚠️ **Alerta de Variabilidad (Overfitting):** El modelo líder **{best_acc_model}** presenta signos de sobreajuste. Su rendimiento en test supera al de Validación Cruzada en un `{gap_cv*100:.2f}%`, lo que denota que memorizó patrones específicos del subset de entrenamiento."
            elif gap_cv < -0.05:
                diagnostico_overfitting = f"📉 **Inconsistencia de Partición:** El rendimiento en validación (CV) supera al conjunto de prueba en un `{abs(gap_cv)*100:.2f}%`. Esto sugiere que el conjunto de pruebas aislado posee instancias de frontera con una complejidad mayor a la media."
            else:
                diagnostico_overfitting = f"✅ **Estabilidad Perfecta (Alta Generalización):** El clasificador líder **{best_acc_model}** es altamente confiable. La brecha operativa con la Validación Cruzada es de apenas `{abs(gap_cv)*100:.2f}%`, asegurando un comportamiento predecible ante datos de producción nunca antes vistos."

            st.info(f"""
            ### 💡 Interpretación Comparativa de Modelos
            * **Clasificador Líder:** El algoritmo con mejor exactitud predictiva general en el dataset es **{best_acc_model}**, alcanzando un Accuracy de `{metrics_best['Accuracy']:.4f}` y un F1-Score Ponderado de `{metrics_best['F1-Score']:.4f}`.
            * **Control de Robustez:** {diagnostico_overfitting}
            * **Balance de Clases (F1-Score):** Un F1-Score cercano al Accuracy general (brecha < 0.01) confirma que el modelo maneja correctamente la clasificación multiclase sin sesgarse a favor de las categorías mayoritarias.
            """)

        # TAB 4: MÉTRICAS Y ROC
        with t_tabs[3]:
            st.subheader("Evaluación Visual Avanzada: Curvas ROC Dinámicas y Matrices de Confusión")
            
            # --- CURVA ROC AMPLIADA ---
            st.markdown("### 📈 Curva ROC Comparativa (Macro-Promediada para Multiclase)")
            fig_roc, ax_roc = plt.subplots(figsize=(12, 5.5))
            fig_roc.patch.set_facecolor('#0e1117')
            ax_roc.set_facecolor('#161b22')
            
            colors_roc = ['#AEE6F5', '#FFD1DC', '#FFF1A8', '#E0BBE4', '#B0E0A8', '#FFDFD3', '#E6C229']
            for idx, (name, metrics) in enumerate(engine.class_res.items()):
                if metrics['ROC_Data']:
                    fpr, tpr, auc_val = metrics['ROC_Data']
                    ax_roc.plot(fpr, tpr, label=f'{name} (AUC Macro = {auc_val:.4f})', color=colors_roc[idx % len(colors_roc)], linewidth=2.5)
                    
            ax_roc.plot([0, 1], [0, 1], color='#888888', alpha=0.5, linestyle=':')
            ax_roc.set_xlabel('Tasa de Falsos Positivos (1 - Especificidad)', color='white', fontsize=10)
            ax_roc.set_ylabel('Tasa de Verdaderos Positivos (Sensibilidad)', color='white', fontsize=10)
            ax_roc.tick_params(colors='white', labelsize=9)
            ax_roc.legend(loc="lower right", facecolor='#0e1117', labelcolor='white', fontsize=9.5)
            ax_roc.grid(True, color='#333333', linestyle=':', alpha=0.6)
            st.pyplot(fig_roc)

            # --- INTERPRETACIÓN DINÁMICA ROC ---
            modelos_con_auc = {k: v['AUC'] for k, v in modelos_reales.items() if v['AUC'] is not None}
            best_auc_model = max(modelos_con_auc.keys(), key=lambda k: modelos_con_auc[k])
            max_auc = modelos_con_auc[best_auc_model]

            st.success(f"""
            #### 💡 Interpretación Clave de la Curva ROC
            * **Capacidad Discriminante:** El modelo con el mayor poder global de separación de clases es **{best_auc_model}**, registrando un **AUC Macro de {max_auc:.4f}**. Esto significa matemáticamente que tiene una certeza del `{max_auc*100:.2f}%` para distinguir correctamente entre dos clases tomadas aleatoriamente.
            * **Optimización Espacial:** La ventaja de esta Macro-Curva es que condensa el rendimiento de las {engine.n_classes} clases simultáneamente. Entre más rápido ascienda la línea hacia la esquina superior izquierda (reduciendo los Falsos Positivos), mayor robustez probabilística posee el modelo frente a umbrales variables de decisión.
            """)
            
            st.markdown("---")
            st.markdown("### 📊 Matrices de Confusión con Contraste y Diagnóstico")
            
            for name, metrics in engine.class_res.items():
                st.markdown(f"#### 🏷️ Modelo: {name}")
                col_mat, col_met = st.columns([5, 5])
                
                with col_mat:
                    cm = metrics['Conf_Matrix']
                    fig_m, ax_m = plt.subplots(figsize=(6, 5))
                    fig_m.patch.set_facecolor('#0e1117')
                    
                    cax = ax_m.matshow(cm, cmap='Blues')
                    
                    for (i, j), val in np.ndenumerate(cm):
                        color_texto = 'white' if val > (cm.max() / 2) else 'black'
                        ax_m.text(j, i, str(val), ha='center', va='center', color=color_texto, fontweight='bold', fontsize=11)
                        
                    ax_m.set_xlabel("Predicción del Modelo", color='white', fontsize=10)
                    ax_m.set_ylabel("Valor Real", color='white', fontsize=10)
                    ax_m.tick_params(colors='white', labelsize=9)
                    st.pyplot(fig_m)
                    
                with col_met:
                    st.write("")
                    st.markdown(f"🔹 **Accuracy General:** `{metrics['Accuracy']:.4f}`")
                    st.markdown(f"🔹 **Precision (Weighted):** `{metrics['Precision']:.4f}`")
                    st.markdown(f"🔹 **Specificity (Promedio):** `{metrics['Specificity']:.4f}`")
                    st.markdown(f"🔹 **Recall / Sensitivity:** `{metrics['Recall/Sensitivity']:.4f}`")
                    st.markdown(f"🔹 **F1-Score Ponderado:** `{metrics['F1-Score']:.4f}`")
                    
                    # --- CÁLCULO DINÁMICO DE PEOR CONFUSIÓN ---
                    max_err = -1
                    max_i, max_j = -1, -1
                    for i in range(len(cm)):
                        for j in range(len(cm)):
                            if i != j and cm[i, j] > max_err:
                                max_err = cm[i, j]
                                max_i, max_j = i, j
                    
                    if max_err > 0:
                        try:
                            clase_real = engine.le.inverse_transform([max_i])[0]
                            clase_pred = engine.le.inverse_transform([max_j])[0]
                            error_diagnostic = f"La debilidad operativa crítica de este modelo radica en clasificar instancias reales de **{clase_real}** erróneamente como **{clase_pred}**, registrando **{max_err} fallas**."
                        except Exception:
                            error_diagnostic = f"La mayor concentración de error ocurre al predecir la clase real `{max_i}` bajo la etiqueta `{max_j}` en `{max_err}` ocasiones."
                    else:
                        error_diagnostic = "¡Eficiencia matemática perfecta! Este modelo no exhibe errores de confusión en el conjunto de validación de prueba."

                    st.info(f"""
                    **📋 Diagnóstico Automatizado de Confusión:**
                    * {error_diagnostic}
                    * **Acción Analítica:** Revisa detenidamente las variables morfológicas compartidas entre estas dos categorías, ya que sus fronteras estadísticas se superponen geométricamente y confunden los vectores de soporte del algoritmo.
                    """)
                st.markdown("<br>", unsafe_allow_html=True)
    else:
        st.info("👋 ¡Bienvenido! Por favor, ve al panel izquierdo, sube tu dataset en formato CSV y presiona 'Iniciar Procesamiento Completo'.")