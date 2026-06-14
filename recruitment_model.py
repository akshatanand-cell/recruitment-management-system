"""
╔══════════════════════════════════════════════════════════════╗
║   RECRUITMENT MANAGEMENT SYSTEM — DECISION TREE CLASSIFIER  ║
║   FED KIIT Skill Hunt 2026 | Akshat Anand                   ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Create visualizations folder if it doesn't exist
os.makedirs('visualizations', exist_ok=True)
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_curve, auc,
                             ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── STYLE ──
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'figure.facecolor': '#07070D',
    'axes.facecolor': '#0F0F1E',
    'axes.edgecolor': '#2A2A4A',
    'axes.labelcolor': '#E0E0E0',
    'xtick.color': '#A0A0C0',
    'ytick.color': '#A0A0C0',
    'text.color': '#E0E0E0',
    'grid.color': '#1A1A3A',
    'grid.alpha': 0.5,
})

ORANGE = '#FF6B00'; BLUE = '#4A90E2'; GREEN = '#2ECC71'
RED = '#E74C3C'; PURPLE = '#9B59B6'; CYAN = '#00BCD4'
GOLD = '#FFD700'
COLORS = [ORANGE, BLUE, GREEN, RED, PURPLE, CYAN, GOLD, '#FF69B4']

print("="*60)
print("  RECRUITMENT MANAGEMENT SYSTEM — DECISION TREE")
print("  FED KIIT Skill Hunt 2026 | Akshat Anand")
print("="*60)

# ── LOAD DATA ──
df = pd.read_csv('recruitment_data.csv')
edu_map = {0:'High School', 1:"Bachelor's", 2:"Master's", 3:'PhD'}
df['Education_Label'] = df['Education_Level'].map(edu_map)
df['Status'] = df['Selected'].map({0:'Not Selected', 1:'Selected'})

print(f"\nDataset: {df.shape} | Selected: {df['Selected'].sum()} | Not Selected: {(df['Selected']==0).sum()}")
print(df[['Age','Education_Label','Years_of_Experience','Technical_Skill_Score','Status']].head(8).to_string())

# ══════════════════════════════════════
# PLOT 1: EDA Overview
# ══════════════════════════════════════
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.patch.set_facecolor('#07070D')
fig.suptitle('RECRUITMENT DATASET — EXPLORATORY DATA ANALYSIS',
             fontsize=15, fontweight='bold', color=ORANGE, y=1.01)

features = ['Age','Years_of_Experience','Technical_Skill_Score',
            'Aptitude_Test_Score','Communication_Score','Number_of_Certifications']

for ax, feat, col in zip(axes.flat[:6], features, COLORS):
    sel   = df[df['Selected']==1][feat]
    nosel = df[df['Selected']==0][feat]
    ax.hist(nosel, bins=18, alpha=0.65, color=RED,   label='Not Selected', edgecolor='none')
    ax.hist(sel,   bins=18, alpha=0.65, color=GREEN, label='Selected',     edgecolor='none')
    ax.set_title(feat.replace('_',' '), fontsize=9, color=col, fontweight='bold')
    ax.set_facecolor('#0F0F1E')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, framealpha=0.3)
    for sp in ax.spines.values(): sp.set_color('#2A2A4A')

edu_counts = df.groupby(['Education_Label','Status']).size().unstack(fill_value=0)
edu_counts.plot(kind='bar', ax=axes[1][2], color=[RED, GREEN], edgecolor='none', alpha=0.85)
axes[1][2].set_title('Education vs Selection', fontsize=9, color=CYAN, fontweight='bold')
axes[1][2].set_facecolor('#0F0F1E')
axes[1][2].tick_params(axis='x', rotation=30)
axes[1][2].grid(True, alpha=0.3)
for sp in axes[1][2].spines.values(): sp.set_color('#2A2A4A')

sizes = df['Status'].value_counts()
axes[1][3].pie(sizes, labels=sizes.index, autopct='%1.1f%%',
               colors=[GREEN, RED], startangle=90,
               textprops={'color':'white','fontsize':10},
               wedgeprops={'edgecolor':'#07070D','linewidth':2})
axes[1][3].set_title('Selection Rate', fontsize=9, color=GOLD, fontweight='bold')
axes[1][3].set_facecolor('#07070D')

plt.tight_layout()
plt.savefig('visualizations/plot_1_eda.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("\n✅ Plot 1: EDA Overview saved")

# ══════════════════════════════════════
# PLOT 2: Correlation Heatmap
# ══════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 8))
fig.patch.set_facecolor('#07070D')
num_df = df[['Age','Education_Level','Years_of_Experience','Technical_Skill_Score',
             'Aptitude_Test_Score','Communication_Score','Number_of_Certifications',
             'Previous_Job_Experience','Selected']]
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', ax=ax,
            cmap='RdYlGn', center=0, linewidths=0.5, linecolor='#07070D',
            annot_kws={'size':9, 'color':'white'})
ax.set_facecolor('#07070D')
ax.set_title('FEATURE CORRELATION HEATMAP', fontsize=13, fontweight='bold', color=ORANGE, pad=16)
plt.tight_layout()
plt.savefig('visualizations/plot_2_correlation.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("✅ Plot 2: Correlation Heatmap saved")

# ══════════════════════════════════════
# PLOT 3: Violin Plots
# ══════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#07070D')
fig.suptitle('SCORE DISTRIBUTION: SELECTED vs NOT SELECTED',
             fontsize=13, fontweight='bold', color=ORANGE)

for ax, feat, col in zip(axes,
    ['Technical_Skill_Score','Aptitude_Test_Score','Communication_Score'],
    [BLUE, PURPLE, CYAN]):
    ax.set_facecolor('#0F0F1E')
    d0 = df[df['Selected']==0][feat]
    d1 = df[df['Selected']==1][feat]
    parts = ax.violinplot([d0, d1], positions=[0,1], showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor(col); pc.set_alpha(0.7)
    parts['cmeans'].set_color(GOLD)
    parts['cmedians'].set_color('white')
    ax.set_xticks([0,1])
    ax.set_xticklabels(['Not Selected','Selected'], fontsize=10)
    ax.set_title(feat.replace('_',' '), fontsize=11, color=col, fontweight='bold')
    ax.grid(True, alpha=0.3)
    for sp in ax.spines.values(): sp.set_color('#2A2A4A')

plt.tight_layout()
plt.savefig('visualizations/plot_3_violin.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("✅ Plot 3: Violin Plots saved")

# ══════════════════════════════════════
# PREPROCESSING & MODEL
# ══════════════════════════════════════
feat_cols = ['Age','Education_Level','Years_of_Experience','Technical_Skill_Score',
             'Aptitude_Test_Score','Communication_Score','Number_of_Certifications',
             'Previous_Job_Experience']
X = df[feat_cols]
y = df['Selected']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# GridSearch
param_grid = {
    'max_depth': [3,4,5,6,7,None],
    'min_samples_split': [2,5,10],
    'min_samples_leaf': [1,2,4],
    'criterion': ['gini','entropy']
}
gs = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
gs.fit(X_train, y_train)
best = gs.best_params_
print(f"Best params: {best}")

model = DecisionTreeClassifier(random_state=42, **best)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]
acc    = accuracy_score(y_test, y_pred)
cv_sc  = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print(f"\nTest Accuracy : {acc*100:.2f}%")
print(f"CV Accuracy   : {cv_sc.mean():.4f} ± {cv_sc.std():.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Selected','Selected']))

# ══════════════════════════════════════
# PLOT 4: Confusion Matrix + ROC
# ══════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#07070D')
fig.suptitle('MODEL EVALUATION — CONFUSION MATRIX & ROC CURVE',
             fontsize=13, fontweight='bold', color=ORANGE)

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Not Selected','Selected'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title(f'Confusion Matrix | Accuracy: {acc*100:.2f}%', color=CYAN, fontsize=11, fontweight='bold')
axes[0].set_facecolor('#0F0F1E')
for txt in axes[0].texts: txt.set_fontsize(14); txt.set_fontweight('bold')

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color=ORANGE, lw=2.5, label=f'AUC = {roc_auc:.3f}')
axes[1].plot([0,1],[0,1], color='gray', lw=1.5, linestyle='--', label='Random')
axes[1].fill_between(fpr, tpr, alpha=0.12, color=ORANGE)
axes[1].set_title(f'ROC Curve | AUC = {roc_auc:.3f}', color=GREEN, fontsize=11, fontweight='bold')
axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
axes[1].legend(fontsize=10, framealpha=0.3)
axes[1].set_facecolor('#0F0F1E')
axes[1].grid(True, alpha=0.3)
for sp in axes[1].spines.values(): sp.set_color('#2A2A4A')

plt.tight_layout()
plt.savefig('visualizations/plot_4_confusion_roc.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("✅ Plot 4: Confusion Matrix & ROC saved")

# ══════════════════════════════════════
# PLOT 5: Feature Importance
# ══════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 7))
fig.patch.set_facecolor('#07070D')
ax.set_facecolor('#0F0F1E')
importances = model.feature_importances_
feat_names  = [f.replace('_',' ') for f in feat_cols]
sorted_idx  = np.argsort(importances)
bar_colors  = [COLORS[i % len(COLORS)] for i in range(len(feat_names))]
bars = ax.barh([feat_names[i] for i in sorted_idx],
               [importances[i] for i in sorted_idx],
               color=[bar_colors[i] for i in sorted_idx],
               edgecolor='none', height=0.6, alpha=0.9)
for bar, val in zip(bars, [importances[i] for i in sorted_idx]):
    ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=10, color='white', fontweight='bold')
ax.set_title('FEATURE IMPORTANCE — WHICH FACTORS MATTER MOST?',
             fontsize=13, fontweight='bold', color=ORANGE, pad=16)
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_xlim(0, max(importances)*1.18)
ax.grid(True, axis='x', alpha=0.3)
for sp in ax.spines.values(): sp.set_color('#2A2A4A')
plt.tight_layout()
plt.savefig('visualizations/plot_5_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("✅ Plot 5: Feature Importance saved")

# ══════════════════════════════════════
# PLOT 6: Decision Tree Visual
# ══════════════════════════════════════
fig, ax = plt.subplots(figsize=(24, 12))
fig.patch.set_facecolor('#FAFAFA')
plot_tree(model, feature_names=feat_names, class_names=['Not Selected','Selected'],
          filled=True, rounded=True, fontsize=8, ax=ax, max_depth=3)
ax.set_title('DECISION TREE VISUALIZATION (Top 3 Levels)',
             fontsize=15, fontweight='bold', color='#0D3B66', pad=20)
plt.tight_layout()
plt.savefig('visualizations/plot_6_tree.png', dpi=120, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print("✅ Plot 6: Decision Tree saved")

# ══════════════════════════════════════
# PLOT 7: Depth Analysis
# ══════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#07070D')
fig.suptitle('MODEL VALIDATION & DEPTH ANALYSIS', fontsize=13, fontweight='bold', color=ORANGE)

cv_folds = [f'Fold {i+1}' for i in range(5)]
bar_c = [GREEN if v >= cv_sc.mean() else BLUE for v in cv_sc]
axes[0].bar(cv_folds, cv_sc, color=bar_c, alpha=0.85, edgecolor='none')
axes[0].axhline(cv_sc.mean(), color=ORANGE, lw=2, linestyle='--', label=f'Mean: {cv_sc.mean():.3f}')
axes[0].set_ylim(0.7, 1.0)
axes[0].set_title('5-Fold Cross Validation', color=CYAN, fontsize=11, fontweight='bold')
axes[0].set_facecolor('#0F0F1E')
axes[0].legend(fontsize=10, framealpha=0.3)
axes[0].grid(True, alpha=0.3)
for sp in axes[0].spines.values(): sp.set_color('#2A2A4A')

depths = range(1, 12)
tr_acc, te_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    m.fit(X_train, y_train)
    tr_acc.append(m.score(X_train, y_train))
    te_acc.append(m.score(X_test, y_test))

axes[1].plot(depths, tr_acc, 'o-', color=BLUE,   lw=2, label='Train', markersize=6)
axes[1].plot(depths, te_acc, 's-', color=ORANGE, lw=2, label='Test',  markersize=6)
best_d = best.get('max_depth') or 7
if best_d: axes[1].axvline(best_d, color=GREEN, linestyle='--', lw=1.5, label=f'Best Depth={best_d}')
axes[1].set_xlabel('Tree Depth'); axes[1].set_ylabel('Accuracy')
axes[1].set_title('Depth vs Accuracy (Overfitting Check)', color=GREEN, fontsize=11, fontweight='bold')
axes[1].legend(fontsize=10, framealpha=0.3)
axes[1].set_facecolor('#0F0F1E')
axes[1].grid(True, alpha=0.3)
for sp in axes[1].spines.values(): sp.set_color('#2A2A4A')

plt.tight_layout()
plt.savefig('visualizations/plot_7_validation.png', dpi=150, bbox_inches='tight', facecolor='#07070D')
plt.close()
print("✅ Plot 7: Validation Analysis saved")

# ══════════════════════════════════════
# LIVE PREDICTIONS
# ══════════════════════════════════════
print("\n" + "="*60)
print("  🎯 LIVE CANDIDATE PREDICTION DEMO")
print("="*60)

candidates = [
    {"Name":"Candidate A — Strong Profile","Age":26,"Education_Level":2,"Years_of_Experience":3,
     "Technical_Skill_Score":88,"Aptitude_Test_Score":85,"Communication_Score":82,
     "Number_of_Certifications":4,"Previous_Job_Experience":1},
    {"Name":"Candidate B — Average Profile","Age":30,"Education_Level":1,"Years_of_Experience":2,
     "Technical_Skill_Score":62,"Aptitude_Test_Score":58,"Communication_Score":55,
     "Number_of_Certifications":1,"Previous_Job_Experience":0},
    {"Name":"Candidate C — Top Performer","Age":28,"Education_Level":3,"Years_of_Experience":5,
     "Technical_Skill_Score":95,"Aptitude_Test_Score":92,"Communication_Score":90,
     "Number_of_Certifications":6,"Previous_Job_Experience":1},
    {"Name":"Candidate D — Fresh Graduate","Age":22,"Education_Level":1,"Years_of_Experience":0,
     "Technical_Skill_Score":72,"Aptitude_Test_Score":78,"Communication_Score":70,
     "Number_of_Certifications":2,"Previous_Job_Experience":0},
]

for c in candidates:
    name = c.pop("Name")
    pred = model.predict(pd.DataFrame([c]))[0]
    prob = model.predict_proba(pd.DataFrame([c]))[0]
    print(f"\n  {name}")
    print(f"  Result    : {'✅ SELECTED' if pred==1 else '❌ NOT SELECTED'}")
    print(f"  Confidence: Selected={prob[1]*100:.1f}% | Not Selected={prob[0]*100:.1f}%")

# Save predictions
res = X_test.copy()
res['Actual'] = y_test.values
res['Predicted'] = y_pred
res['Probability_Selected'] = y_prob.round(3)
res['Correct'] = (res['Actual'] == res['Predicted'])
res.to_csv('model_predictions.csv', index=False)

print(f"\n{'='*60}")
print(f"  FINAL RESULTS")
print(f"{'='*60}")
print(f"  Test Accuracy : {acc*100:.2f}%")
print(f"  ROC-AUC Score : {roc_auc:.4f}")
print(f"  CV Score      : {cv_sc.mean():.4f} ± {cv_sc.std():.4f}")
print(f"  Best Params   : {best}")
print(f"\n  FED KIIT Skill Hunt 2026 | Akshat Anand 🧡")
