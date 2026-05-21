import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, accuracy_score, precision_score, 
                             recall_score, confusion_matrix, roc_auc_score, roc_curve)

# Modelos
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

class MLModel:
    def __init__(self):
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.X_cluster = None
        self.models = {}
        self.clustering_res = {}
        self.class_res = {}
        self.col_types = {"num": [], "cat": []}
        self.le = None

    def _prepare_data(self, df_train_raw, df_test_raw, target_col, threshold):
        # 1. Transformar Target a Binario (Aprobado >= threshold)
        for df in [df_train_raw, df_test_raw]:
            if pd.api.types.is_numeric_dtype(df[target_col]):
                df[target_col] = (df[target_col] >= threshold).astype(int)

        self.le = LabelEncoder()
        self.y_train = self.le.fit_transform(df_train_raw[target_col].astype(str))
        self.y_test = self.le.transform(df_test_raw[target_col].astype(str))

        # 2. Eliminar Fuga de Datos (G1, G2) e IDs
        drop_cols = ['G1', 'G2', 'RowNumber', 'id', 'ID', 'uuid', target_col]
        X_train = df_train_raw.drop(columns=[c for c in drop_cols if c in df_train_raw.columns])
        X_test = df_test_raw.drop(columns=[c for c in drop_cols if c in df_test_raw.columns])

        self.col_types["num"] = X_train.select_dtypes(include=[np.number]).columns.tolist()
        self.col_types["cat"] = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        # 3. Imputación
        num_imp, cat_imp = SimpleImputer(strategy='mean'), SimpleImputer(strategy='most_frequent')
        
        X_train_num = pd.DataFrame(num_imp.fit_transform(X_train[self.col_types["num"]]), columns=self.col_types["num"]) if self.col_types["num"] else pd.DataFrame()
        X_test_num = pd.DataFrame(num_imp.transform(X_test[self.col_types["num"]]), columns=self.col_types["num"]) if self.col_types["num"] else pd.DataFrame()

        X_train_cat = pd.DataFrame(cat_imp.fit_transform(X_train[self.col_types["cat"]]), columns=self.col_types["cat"]) if self.col_types["cat"] else pd.DataFrame()
        X_test_cat = pd.DataFrame(cat_imp.transform(X_test[self.col_types["cat"]]), columns=self.col_types["cat"]) if self.col_types["cat"] else pd.DataFrame()

        # 4. Escalado y Dummies
        if not X_train_cat.empty:
            combined_cat = pd.concat([X_train_cat, X_test_cat], axis=0)
            combined_enc = pd.get_dummies(combined_cat, drop_first=True)
            X_train_enc = combined_enc.iloc[:len(X_train_cat)].reset_index(drop=True)
            X_test_enc = combined_enc.iloc[len(X_train_cat):].reset_index(drop=True)
        else:
            X_train_enc, X_test_enc = pd.DataFrame(), pd.DataFrame()

        if not X_train_num.empty:
            scaler = StandardScaler()
            X_train_num = pd.DataFrame(scaler.fit_transform(X_train_num), columns=self.col_types["num"])
            X_test_num = pd.DataFrame(scaler.transform(X_test_num), columns=self.col_types["num"])

        # Consolidar
        self.X_train = pd.concat([X_train_num, X_train_enc], axis=1).values
        self.X_test = pd.concat([X_test_num, X_test_enc], axis=1).values
        self.X_cluster = self.X_train.copy()

    def process_single_dataset(self, df_raw, target_col, threshold, test_size):
        df_train, df_test = train_test_split(df_raw, test_size=test_size, random_state=42)
        self._prepare_data(df_train, df_test, target_col, threshold)

    def process_two_datasets(self, df_train_raw, df_test_raw, target_col, threshold):
        self._prepare_data(df_train_raw, df_test_raw, target_col, threshold)

    def run_clustering(self, n_clusters):
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(self.X_cluster)
        
        hc = AgglomerativeClustering(n_clusters=n_clusters)
        hc_labels = hc.fit_predict(self.X_cluster)

        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(self.X_cluster)

        self.clustering_res = {
            'kmeans_sil': silhouette_score(self.X_cluster, kmeans_labels),
            'hc_sil': silhouette_score(self.X_cluster, hc_labels),
            'kmeans_labels': kmeans_labels, 'hc_labels': hc_labels, 'X_pca': X_pca
        }

    def run_classification(self, logger=None):
        self.models = {
            'Baseline (Dummy)': DummyClassifier(strategy="most_frequent"),
            'Regresión Logística': LogisticRegression(random_state=42, max_iter=1000), 
            'Árbol de Decisión': DecisionTreeClassifier(random_state=42, max_depth=5),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
            'Naive Bayes': GaussianNB(),
            'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
            'LightGBM': LGBMClassifier(random_state=42, verbose=-1)
        }

        self.class_res = {}
        for name, model in self.models.items():
            if logger: logger(f"Entrenando {name}...")
            model.fit(self.X_train, self.y_train)
            
            # Evaluación en Test
            y_pred = model.predict(self.X_test)
            acc_test = accuracy_score(self.y_test, y_pred)
            
            # Evaluación en Train (Para detectar Overfitting)
            y_pred_train = model.predict(self.X_train)
            acc_train = accuracy_score(self.y_train, y_pred_train)
            
            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            vn, fp, fn, vp = cm.ravel()
            
            precision = precision_score(self.y_test, y_pred, zero_division=0)
            recall = recall_score(self.y_test, y_pred, zero_division=0)
            specificity = vn / (vn + fp) if (vn + fp) > 0 else 0

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(self.X_test)[:, 1]
                auc_val = roc_auc_score(self.y_test, y_prob)
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                roc_data = (fpr, tpr, auc_val)
            else:
                auc_val, roc_data = None, None

            self.class_res[name] = {
                'Accuracy': acc_test, 'Train_Accuracy': acc_train,
                'Precision': precision, 'Recall': recall, 'Specificity': specificity,
                'AUC': auc_val, 'Conf_Matrix': cm, 'ROC_Data': roc_data,
                'VN': vn, 'FP': fp, 'FN': fn, 'VP': vp
            }