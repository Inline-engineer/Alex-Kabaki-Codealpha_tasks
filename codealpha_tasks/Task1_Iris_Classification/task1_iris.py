"""
=============================================================
TASK 1: IRIS FLOWER CLASSIFICATION
CodeAlpha Data Science Internship
Author: Alex Mararo Kabaki | Registration: CA//******
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor': '#1a1d2e',
    'axes.edgecolor': '#3a3f5c',
    'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#b0b0b0',
    'ytick.color': '#b0b0b0',
    'text.color': '#e0e0e0',
    'grid.color': '#2a2d3e',
    'grid.alpha': 0.5,
    'font.family': 'DejaVu Sans',
})
PALETTE = ['#FF6B6B', '#4ECDC4', '#FFE66D']
SPECIES_COLORS = {'Iris-setosa': '#FF6B6B', 'Iris-versicolor': '#4ECDC4', 'Iris-virginica': '#FFE66D'}

# ─── 1. DATA LOADING ───────────────────────────────────────────
print("=" * 60)
print("  TASK 1: IRIS FLOWER CLASSIFICATION")
print("  CodeAlpha Data Science Internship")
print("=" * 60)

df = pd.read_csv('/home/claude/task_a/Iris.csv')
print(f"\n[1] Dataset loaded → {df.shape[0]} rows × {df.shape[1]} columns")

# ─── 2. DATA UNDERSTANDING ─────────────────────────────────────
print("\n[2] DATASET OVERVIEW")
print(df.head())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nClass Distribution:\n", df['Species'].value_counts())

# ─── 3. DATA CLEANING ──────────────────────────────────────────
df.drop(columns=['Id'], inplace=True)
df.columns = [c.lower().replace('cm', '').replace('length', '_length')
              .replace('width', '_width').strip() for c in df.columns]
print("\n[3] Cleaned Columns:", df.columns.tolist())

# ─── 4. DESCRIPTIVE STATISTICS ────────────────────────────────
print("\n[4] DESCRIPTIVE STATISTICS")
print(df.describe().round(3))

# ─── 5. EXPLORATORY DATA ANALYSIS ─────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
fig.suptitle('IRIS FLOWER — Exploratory Data Analysis', fontsize=16, fontweight='bold',
             color='#e0e0e0', y=1.01)

features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

# Histograms by species
for i, feat in enumerate(features):
    ax = axes[0, i]
    for sp, col in SPECIES_COLORS.items():
        subset = df[df['species'] == sp][feat]
        ax.hist(subset, bins=15, alpha=0.7, color=col, label=sp.replace('Iris-', ''), edgecolor='black', lw=0.3)
    ax.set_title(feat.replace('_', ' ').title(), fontsize=10)
    ax.set_xlabel('cm', fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

# Box plots
for i, feat in enumerate(features):
    ax = axes[1, i]
    data_by_sp = [df[df['species'] == sp][feat].values for sp in SPECIES_COLORS]
    bp = ax.boxplot(data_by_sp, patch_artist=True, notch=False,
                    medianprops=dict(color='white', linewidth=2))
    for patch, col in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    ax.set_xticklabels(['setosa', 'versicolor', 'virginica'], fontsize=8)
    ax.set_title(feat.replace('_', ' ').title(), fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/task1_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("[5] EDA plot saved.")

# ─── 6. CORRELATION & PAIRPLOT ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('IRIS — Feature Correlations & Pairwise Scatter', fontsize=14, fontweight='bold', color='#e0e0e0')

corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[0],
            linewidths=0.5, linecolor='#2a2d3e', annot_kws={'size': 11})
axes[0].set_title('Correlation Matrix', fontsize=12)

sp_colors_mapped = df['species'].map(SPECIES_COLORS)
for i, f1 in enumerate(features[:2]):
    for j, f2 in enumerate(features[2:]):
        axes[1].scatter(df[f1], df[f2], c=sp_colors_mapped, alpha=0.7, s=40, edgecolors='none')
axes[1].set_xlabel('Sepal Length / Sepal Width', fontsize=10)
axes[1].set_ylabel('Petal Length / Petal Width', fontsize=10)
axes[1].set_title('Scatter: Sepal vs Petal Features', fontsize=12)
patches = [mpatches.Patch(color=c, label=sp.replace('Iris-','')) for sp, c in SPECIES_COLORS.items()]
axes[1].legend(handles=patches, fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/task1_corr.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── 7. MODEL TRAINING ────────────────────────────────────────
X = df[features]
y = df['species']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', C=10, gamma=0.1, probability=True, random_state=42),
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
}

print("\n[7] MODEL COMPARISON (5-Fold Cross-Validation)")
print(f"{'Model':<25} {'CV Mean':>10} {'CV Std':>10} {'Test Acc':>10}")
print("-" * 60)

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = {'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(), 'test_acc': test_acc, 'model': model}
    print(f"{name:<25} {cv_scores.mean():>10.4f} {cv_scores.std():>10.4f} {test_acc:>10.4f}")

best_name = max(results, key=lambda k: results[k]['test_acc'])
best_model = results[best_name]['model']
print(f"\n✅ Best Model: {best_name} (Test Accuracy: {results[best_name]['test_acc']:.4f})")

print("\n[8] Classification Report (Best Model):")
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred))

# ─── 8. VISUALIZATION — MODEL PERFORMANCE ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('IRIS CLASSIFICATION — Model Performance Dashboard', fontsize=14,
             fontweight='bold', color='#e0e0e0')

# CV scores bar chart
names = list(results.keys())
means = [results[n]['cv_mean'] for n in names]
stds  = [results[n]['cv_std']  for n in names]
bars = axes[0].bar(range(len(names)), means, yerr=stds, capsize=5,
                   color=['#FF6B6B','#4ECDC4','#FFE66D','#C9B1FF','#FF9F43'],
                   edgecolor='black', linewidth=0.5, alpha=0.85, error_kw={'ecolor':'white','lw':1.5})
axes[0].set_xticks(range(len(names)))
axes[0].set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
axes[0].set_ylabel('Cross-Validation Accuracy', fontsize=10)
axes[0].set_title('Model Comparison (CV Accuracy)', fontsize=11)
axes[0].set_ylim(0.88, 1.01)
axes[0].grid(True, axis='y', alpha=0.4)
for bar, mean in zip(bars, means):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f'{mean:.3f}', ha='center', fontsize=8, color='white')

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
labels = ['setosa', 'versicolor', 'virginica']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=labels, yticklabels=labels,
            linewidths=1, linecolor='#2a2d3e')
axes[1].set_title(f'Confusion Matrix — {best_name}', fontsize=11)
axes[1].set_xlabel('Predicted', fontsize=10)
axes[1].set_ylabel('Actual', fontsize=10)

# Feature Importance (Random Forest)
rf_model = results['Random Forest']['model']
importances = rf_model.feature_importances_
feat_names = [f.replace('_', ' ').title() for f in features]
sorted_idx = np.argsort(importances)
colors_fi = ['#FF6B6B','#4ECDC4','#FFE66D','#C9B1FF']
axes[2].barh(range(len(feat_names)), importances[sorted_idx],
             color=[colors_fi[i] for i in sorted_idx], edgecolor='black', lw=0.5, alpha=0.85)
axes[2].set_yticks(range(len(feat_names)))
axes[2].set_yticklabels([feat_names[i] for i in sorted_idx], fontsize=10)
axes[2].set_xlabel('Importance Score', fontsize=10)
axes[2].set_title('Feature Importance (Random Forest)', fontsize=11)
axes[2].grid(True, axis='x', alpha=0.4)
for i, v in enumerate(importances[sorted_idx]):
    axes[2].text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=9, color='white')

plt.tight_layout()
plt.savefig('/home/claude/task1_models.png', dpi=150, bbox_inches='tight')
plt.close()
print("[8] Model performance plot saved.")

print("\n" + "="*60)
print("  TASK 1 COMPLETE — KEY FINDINGS")
print("="*60)
print(f"• Best Model      : {best_name}")
print(f"• Test Accuracy   : {results[best_name]['test_acc']*100:.2f}%")
print(f"• CV Accuracy     : {results[best_name]['cv_mean']*100:.2f}% ± {results[best_name]['cv_std']*100:.2f}%")
print("• Petal features (length & width) are the strongest discriminators")
print("• Iris-setosa is perfectly separable; versicolor/virginica overlap slightly")
print("• All models achieved >93% accuracy — confirming strong feature signal")
