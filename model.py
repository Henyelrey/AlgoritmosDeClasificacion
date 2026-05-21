import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, accuracy_score, f1_score, 
                             roc_auc_score, confusion_matrix, roc_curve, 
                             precision_score, recall_score)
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
        self.df = None
        self.df_clean = None 
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.X_cluster = None
        self.models = {}
        self.clustering_res = {}
        self.class_res = {}
        
        self.col_types = {"num": [], "cat": []}
        self.missing_status = {}
        self.n_classes = 0
        self.target_discretized = False
        self.target_bins_labels = []
        self.le = None  # Almacenará el codificador de etiquetas global

    def inspect_and_clean_data(self, df, target_col):
        self.df = df.copy()
        
        if self.df[target_col].dtype in [np.number, 'int64', 'float64'] and self.df[target_col].nunique() > 10:
            try:
                self.df[target_col] = pd.qcut(self.df[target_col], q=3, labels=['Bajo', 'Medio', 'Alto']).astype(str)
                self.target_discretized = True
                self.target_bins_labels = ['Bajo', 'Medio', 'Alto']
            except ValueError:
                self.df[target_col] = pd.cut(self.df[target_col], bins=3, labels=['Bajo', 'Medio', 'Alto']).astype(str)
                self.target_discretized = True
                self.target_bins_labels = ['Bajo', 'Medio', 'Alto']
        else:
            self.target_discretized = False
            self.target_bins_labels = sorted(self.df[target_col].dropna().unique().tolist())
        
        basura = ['RowNumber', 'CustomerId', 'Surname', 'id', 'ID', 'uuid']
        cols_to_drop = [c for c in basura if c in self.df.columns and c != target_col]
        if cols_to_drop:
            self.df = self.df.drop(columns=cols_to_drop)
            
        features_df = self.df.drop(columns=[target_col])
        self.col_types["num"] = features_df.select_dtypes(include=[np.number]).columns.tolist()
        self.col_types["cat"] = features_df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        self.missing_status = self.df.isnull().sum().to_dict()

    def preprocess_and_split(self, target_col, test_size):
        X_raw = self.df.drop(columns=[target_col])
        y_raw = self.df[target_col]

        num_cols = self.col_types["num"]
        cat_cols = self.col_types["cat"]

        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X_raw, y_raw, test_size=test_size, random_state=42
        )

        num_imputer = SimpleImputer(strategy='mean')
        cat_imputer = SimpleImputer(strategy='most_frequent')

        X_train_num = pd.DataFrame(num_imputer.fit_transform(X_train_raw[num_cols]), columns=num_cols) if num_cols else pd.DataFrame()
        X_test_num = pd.DataFrame(num_imputer.transform(X_test_raw[num_cols]), columns=num_cols) if num_cols else pd.DataFrame()

        X_train_cat = pd.DataFrame(cat_imputer.fit_transform(X_train_raw[cat_cols]), columns=cat_cols) if cat_cols else pd.DataFrame()
        X_test_cat = pd.DataFrame(cat_imputer.transform(X_test_raw[cat_cols]), columns=cat_cols) if cat_cols else pd.DataFrame()

        self.df_clean = pd.concat([pd.concat([X_train_num, X_train_cat], axis=1), pd.concat([X_test_num, X_test_cat], axis=1)], axis=0).reset_index(drop=True)

        if not X_train_cat.empty:
            combined_cat = pd.concat([X_train_cat, X_test_cat], axis=0)
            combined_encoded = pd.get_dummies(combined_cat, drop_first=True)
            X_train_encoded = combined_encoded.iloc[:len(X_train_cat)].reset_index(drop=True)
            X_test_encoded = combined_encoded.iloc[len(X_train_cat):].reset_index(drop=True)
        else:
            X_train_encoded, X_test_encoded = pd.DataFrame(), pd.DataFrame()

        if not X_train_num.empty:
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_num), columns=num_cols)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test_num), columns=num_cols)
        else:
            X_train_scaled, X_test_scaled = pd.DataFrame(), pd.DataFrame()

        self.X_train = pd.concat([X_train_scaled, X_train_encoded], axis=1).values
        self.X_test = pd.concat([X_test_scaled, X_test_encoded], axis=1).values

        all_features = pd.concat([X_raw[num_cols], X_raw[cat_cols]], axis=1)
        all_num = pd.DataFrame(num_imputer.fit_transform(all_features[num_cols]), columns=num_cols) if num_cols else pd.DataFrame()
        all_cat = pd.DataFrame(cat_imputer.fit_transform(all_features[cat_cols]), columns=cat_cols) if cat_cols else pd.DataFrame()
        all_cat_encoded = pd.get_dummies(all_cat, drop_first=True) if not all_cat.empty else pd.DataFrame()
        all_num_scaled = pd.DataFrame(scaler.fit_transform(all_num), columns=num_cols) if not all_num.empty else pd.DataFrame()
        self.X_cluster = pd.concat([all_num_scaled, all_cat_encoded], axis=1).values

        self.le = LabelEncoder()
        self.y_train = self.le.fit_transform(y_train_raw.astype(str))
        self.y_test = self.le.transform(y_test_raw.astype(str))
        self.n_classes = len(np.unique(self.y_train))

    def run_clustering(self, n_clusters):
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(self.X_cluster)
        
        hc = AgglomerativeClustering(n_clusters=n_clusters)
        hc_labels = hc.fit_predict(self.X_cluster)

        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(self.X_cluster)

        df_km = self.df_clean.copy()
        df_km['Cluster'] = kmeans_labels
        profile_kmeans = df_km.groupby('Cluster')[self.col_types["num"]].mean()

        df_hc = self.df_clean.copy()
        df_hc['Cluster'] = hc_labels
        profile_hc = df_hc.groupby('Cluster')[self.col_types["num"]].mean()

        self.clustering_res = {
            'kmeans_sil': silhouette_score(self.X_cluster, kmeans_labels),
            'hc_sil': silhouette_score(self.X_cluster, hc_labels),
            'kmeans_labels': kmeans_labels,
            'hc_labels': hc_labels,
            'X_pca': X_pca,
            'profile_kmeans': profile_kmeans,
            'profile_hc': profile_hc
        }

    def run_classification(self, logger=None):
        self.models = {
            'Baseline (Dummy)': DummyClassifier(strategy="most_frequent"),
            'Árbol de Decisión': DecisionTreeClassifier(random_state=42, max_depth=5),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
            'Regresión Logística': LogisticRegression(random_state=42, max_iter=1000), 
            'Naive Bayes': GaussianNB(),
            'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=-1),
            'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)
        }

        for name, model in self.models.items():
            if logger: logger(f"Entrenando {name}...")
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            
            if logger: logger(f"Validación Cruzada para {name}...")
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy', n_jobs=-1)
            cv_mean = cv_scores.mean()

            cm = confusion_matrix(self.y_test, y_pred)
            
            if self.n_classes == 2:
                tn, fp, fn, tp = cm.ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            else:
                specs, sens = [], []
                for i in range(self.n_classes):
                    tp_i = cm[i, i]
                    fn_i = np.sum(cm[i, :]) - tp_i
                    fp_i = np.sum(cm[:, i]) - tp_i
                    tn_i = np.sum(cm) - tp_i - fn_i - fp_i
                    specs.append(tn_i / (tn_i + fp_i) if (tn_i + fp_i) > 0 else 0)
                    sens.append(tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0)
                specificity = np.mean(specs)
                sensitivity = np.mean(sens)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(self.X_test)
                if self.n_classes == 2:
                    y_prob_pos = y_prob[:, 1]
                    auc_val = roc_auc_score(self.y_test, y_prob_pos)
                    fpr, tpr, _ = roc_curve(self.y_test, y_prob_pos)
                    roc_data = (fpr, tpr, auc_val)
                else:
                    auc_val = roc_auc_score(self.y_test, y_prob, multi_class='ovr')
                    y_test_bin = label_binarize(self.y_test, classes=range(self.n_classes))
                    fpr_grid = np.linspace(0.0, 1.0, 1000)
                    mean_tpr = np.zeros_like(fpr_grid)
                    
                    for i in range(self.n_classes):
                        fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
                        mean_tpr += np.interp(fpr_grid, fpr_i, tpr_i)
                        
                    mean_tpr /= self.n_classes
                    mean_tpr[0] = 0.0
                    roc_data = (fpr_grid, mean_tpr, auc_val)
            else:
                auc_val, roc_data = None, None

            self.class_res[name] = {
                'Accuracy': accuracy_score(self.y_test, y_pred),
                'Precision': precision_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'Specificity': specificity,
                'Recall/Sensitivity': sensitivity,
                'F1-Score': f1_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'AUC': auc_val,
                'CV_Accuracy': cv_mean,
                'Conf_Matrix': cm,
                'ROC_Data': roc_data
            }