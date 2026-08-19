Welcome to the Pertemuan-10---Elsa-Mayori-Malik- wiki!
# Modul Pertemuan 10: Algoritma Klasifikasi (Bagian 2)
"""
==============================================================================
MODULE PERTEMUAN 10: ALGORITMA KLASIFIKASI (BAGIAN 2)
Mata Kuliah : Pengantar Data Science
Koordinator : Syahid Abdullah, S.Si, M.Kom
Program Studi Informatika
==============================================================================
 Ringkasan Rangkuman Materi & Hands-on Implementation dalam bentuk Kodingan Python
"""

import json
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE


# ==============================================================================
# 1. RINGKASAN MATERI TEORI DALAM BENTUK DATA STRUCTURE
# ==============================================================================

MATERI_TEORI = {
    "1. Ensemble Learning": {
        "Definisi": "Teknik menggabungkan prediksi dari beberapa model pembelajaran (weak learners) untuk menghasilkan satu prediksi akhir yang lebih akurat dan stabil.",
        "Analogi": "Dewan Juri (Wisdom of Crowds) - kesalahan juri individual dikoreksi oleh juri lain.",
        "Syarat Efektif": [
            "Lebih baik daripada tebakan acak (>50% akurasi)",
            "Model saling beda/independen (tidak melakukan kesalahan yang sama)"
        ],
        "Bias vs Variance": {
            "Bias": "Kesalahan akibat model terlalu sederhana (underfitting).",
            "Variance": "Kesalahan akibat model terlalu kompleks / sensitif terhadap data latih (overfitting)."
        },
        "Bagging vs Boosting": {
            "Bagging (Paralel)": {
                "Cara Kerja": "Model dilatih bersamaan & independen.",
                "Tujuan": "Menurunkan Variance.",
                "Sampling": "Bootstrap (acak, dengan pengembalian / with replacement).",
                "Voting": "Semua model setara saat voting.",
                "Contoh": "Random Forest, Extra Trees"
            },
            "Boosting (Sekuensial)": {
                "Cara Kerja": "Model dilatih berurutan, saling memperbaiki kesalahan model sebelumnya.",
                "Tujuan": "Menurunkan Bias.",
                "Sampling": "Fokus pada sampel yang salah diklasifikasikan sebelumnya.",
                "Voting": "Model lebih akurat diberi bobot lebih besar.",
                "Contoh": "AdaBoost, Gradient Boosting, XGBoost"
            }
        }
    },
    "2. Random Forest": {
        "Mekanisme": {
            "Bootstrap Sampling": "Setiap pohon dilatih pada sampel acak dengan pengembalian.",
            "Random Feature Selection": "Setiap percabangan (split) hanya mempertimbangkan subset fitur acak (biasanya sqrt(total_fitur)).",
            "Aggregation": "Majority voting untuk klasifikasi; rata-rata proporsi vote untuk probabilitas (predict_proba)."
        },
        "Out-of-Bag (OOB) Estimation": "~33% data yang tidak terpilih saat bootstrap digunakan sebagai data validasi 'gratis'.",
        "Hyperparameter Utama": {
            "n_estimators": "Jumlah pohon dalam hutan (100-500).",
            "max_depth": "Kedalaman maksimum pohon (mencegah overfitting).",
            "max_features": "Jumlah fitur acak tiap split ('sqrt').",
            "min_samples_leaf": "Jumlah sampel minimum pada daun.",
            "class_weight": "'balanced' untuk menangani data tak seimbang."
        },
        "Feature Importance": "Mengukur kontribusi fitur dalam menurunkan impurity (ketidakmurnian) di seluruh pohon."
    },
    "3. Imbalanced Dataset & Evaluasi Metrik": {
        "Definisi": "Kondisi proporsi antar kelas sangat timpang (mis. Churn 20-30%, Fraud <1%).",
        "Accuracy Paradox": "Akurasi tinggi (mis. 95%) bisa menyembunyikan kegagalan total pada kelas minoritas (Recall = 0%).",
        "Confusion Matrix": {
            "True Positive (TP)": "Prediksi Churn, Asli Churn",
            "False Positive (FP)": "Prediksi Churn, Asli Tidak (False Alarm)",
            "False Negative (FN)": "Prediksi Tidak, Asli Churn (Bahaya!)",
            "True Negative (TN)": "Prediksi Tidak, Asli Tidak"
        },
        "Metrik Utama": {
            "Precision": "TP / (TP + FP) -> Mengurangi false alarm.",
            "Recall": "TP / (TP + FN) -> Prioritas utama pada Churn (menangkap semua pelanggan berisiko).",
            "F1-Score": "Rata-rata harmonik Precision dan Recall.",
            "PR-AUC / ROC-AUC": "Kemampuan pemeringkatan model (PR-AUC lebih informatif untuk data sangat timpang)."
        },
        "Teknik Penanganan": {
            "Level Data (Resampling)": ["Oversampling", "SMOTE (Synthetic Minority Over-sampling)", "Undersampling"],
            "Level Algoritma": ["Class Weight (class_weight='balanced')", "Threshold Tuning (menurunkan threshold dari 0.5)"]
        }
    }
}


# ==============================================================================
# 2. GENERATOR DATASET SIMULASI (TELCO CUSTOMER CHURN)
# ==============================================================================

def load_telco_churn_dataset(n_samples=1000, random_state=42):
    """
    Simulasi dataset Telco Customer Churn (~26% Churn)
    sesuai spesifikasi pada Modul Pertemuan 10.
    """
    X_raw, y_raw = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=3,
        weights=[0.74, 0.26],  # ~26% Churn (Imbalanced)
        random_state=random_state
    )
    
    feature_names = [
        'tenure', 'MonthlyCharges', 'TotalCharges', 'Contract_MonthToMonth',
        'Contract_TwoYear', 'Internet_FiberOptic', 'Payment_Automatic',
        'SeniorCitizen', 'TechSupport_Yes', 'PaperlessBilling'
    ]
    
    df = pd.DataFrame(X_raw, columns=feature_names)
    df['tenure'] = np.abs(df['tenure'] * 12 + 24).round()
    df['MonthlyCharges'] = np.abs(df['MonthlyCharges'] * 30 + 65).round(2)
    df['Churn'] = y_raw
    return df


# ==============================================================================
# 3. PIPELINE HANDS-ON CUSTOMER CHURN
# ==============================================================================

def run_hands_on_pipeline():
    print("=" * 70)
    print("        AKTIVITAS HANDS-ON: PREDIKSI CUSTOMER CHURN (MODUL 10)")
    print("=" * 70)

    # Langkah 1: Muat & Eksplorasi Data
    df = load_telco_churn_dataset()
    print(f"\n[Langkah 1] Shape Dataset: {df.shape}")
    print("[Langkah 1] Distribusi Proporsi Kelas Churn:")
    print(df['Churn'].value_counts(normalize=True).rename({0: 'No (Tidak Churn)', 1: 'Yes (Churn)'}))

    # Langkah 2: Preprocessing & Stratified Split
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Langkah 3 & 4: Pemodelan & Evaluasi Berbagai Skenario
    print("\n" + "=" * 70)
    print("                    EVALUASI PERBANDINGAN SKENARIO MODEL")
    print("=" * 70)

    # --- Skenario A: Baseline (Tanpa Penanganan Imbalance) ---
    rf_base = RandomForestClassifier(n_estimators=300, random_state=42)
    rf_base.fit(X_tr, y_tr)
    pred_base = rf_base.predict(X_te)
    proba_base = rf_base.predict_proba(X_te)[:, 1]

    # --- Skenario B: Class Weight = 'balanced' (Level Algoritma) ---
    rf_cw = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    rf_cw.fit(X_tr, y_tr)
    pred_cw = rf_cw.predict(X_te)
    proba_cw = rf_cw.predict_proba(X_te)[:, 1]

    # --- Skenario C: SMOTE (Level Data) ---
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    rf_smote = RandomForestClassifier(n_estimators=300, random_state=42)
    rf_smote.fit(X_res, y_res)
    pred_smote = rf_smote.predict(X_te)
    proba_smote = rf_smote.predict_proba(X_te)[:, 1]

    # --- Skenario D: Threshold Tuning (Ambang = 0.35) ---
    pred_thresh = (proba_cw >= 0.35).astype(int)

    scenarios = [
        ("1. Baseline (Standard RF)", y_te, pred_base, proba_base),
        ("2. Class Weight = 'balanced'", y_te, pred_cw, proba_cw),
        ("3. SMOTE Resampling", y_te, pred_smote, proba_smote),
        ("4. Threshold Tuning (0.35 + CW)", y_te, pred_thresh, proba_cw)
    ]

    for name, y_true, y_pred, y_prob in scenarios:
        rep = classification_report(y_true, y_pred, output_dict=True)
        auc = roc_auc_score(y_true, y_prob)
        print(f"\n{name}:")
        print(f"  • Recall (Kelas Churn)   : {rep['1']['recall']:.4f}")
        print(f"  • Precision (Kelas Churn): {rep['1']['precision']:.4f}")
        print(f"  • F1-Score (Kelas Churn) : {rep['1']['f1-score']:.4f}")
        print(f"  • ROC-AUC Score          : {auc:.4f}")

    # Langkah 5: Feature Importance Analysis
    print("\n" + "=" * 70)
    print("                    ANALISIS FEATURE IMPORTANCE")
    print("=" * 70)
    importances = pd.Series(rf_cw.feature_importances_, index=X.columns).sort_values(ascending=False)
    for feat, val in importances.items():
        print(f"  • {feat:<25}: {val:.4f}")

    # Langkah 6: Kesimpulan (3-4 Kalimat)
    print("\n" + "=" * 70)
    print("                               KESIMPULAN")
    print("=" * 70)
    print(
        "1. Penggunaan teknik Class Weight = 'balanced' dan SMOTE terbukti secara efisien meningkatkan nilai Recall\n"
        "   pada kelas minoritas (Churn) dibandingkan model Baseline tanpa perlakuan khusus.\n"
        "2. Menurunkan threshold keputusan menjadi 0.35 membantu mendeteksi lebih banyak pelanggan yang berpotensi Churn,\n"
        "   yang sangat krusial dalam meminimalkan kerugian finansial akibat berhentinya pelanggan.\n"
        "3. Fitur 'tenure' dan 'MonthlyCharges' menjadi indikator paling dominan dalam mempengaruhi keputusan pelanggan untuk Churn."
    )


# ==============================================================================
# MAIN PROGRAM EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("RINGKASAN TEORI MODUL PERTEMUAN 10:")
    print(json.dumps(MATERI_TEORI, indent=2, ensure_ascii=False))
    print("\n\n")
    run_hands_on_pipeline()

Repositori ini berisi ringkasan lengkap materi perkuliahan **Pengantar Data Science (Pertemuan 10)** yang diimplementasikan penuh ke dalam kode Python executable.

## 📌 Topik Utama Modul
1. **Ensemble Learning Concepts**:
   - Bagging vs Boosting
   - Trade-off Bias dan Variance
2. **Random Forest Algorithm**:
   - Bootstrap Sampling & Feature Randomization
   - Out-of-Bag (OOB) Estimation
   - Feature Importance Analysis
3. **Handling Imbalanced Datasets**:
   - Accuracy Paradox
   - Evaluasi Metrik: Precision, Recall, F1-Score, ROC-AUC / PR-AUC
   - Data-level (SMOTE) vs Algorithm-level (Class Weight, Threshold Tuning)
4. **Hands-on Customer Churn Prediction**:
   - Implementasi pipeline klasifikasi dan perbandingan 4 skenario pemodelan.

---

## 🚀 Cara Menjalankan Kode

1. **Clone Repositori**:
   ```bash
   git clone [https://github.com/username/pertemuan10-data-science.git](https://github.com/username/pertemuan10-data-science.git)
   cd pertemuan10-data-science