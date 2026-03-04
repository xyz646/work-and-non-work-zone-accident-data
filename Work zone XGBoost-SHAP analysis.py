#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
from xgboost import plot_tree, plot_importance

data = pd.read_excel("xxxxxx") # Replace the file path with the actual path.

feature_columns = data.columns.tolist()[:-1]  
target_column = data.columns.tolist()[-1]    

X = data[feature_columns] 
y = data[target_column]    

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining Set: {X_train.shape}, Test Set: {X_test.shape}")

params = {
    'booster': 'gbtree',
    'objective': 'binary:logistic', 
    'eval_metric': 'logloss',
    'max_depth': 3,               
    'learning_rate': 0.1, 
    'subsample': 0.8,
    'lambda': 1,  
    'alpha': 0,
    'seed': 42                     
}

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_columns)
dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_columns)

# Train the model
num_rounds = 1000  
model = xgb.train(
    params, 
    dtrain, 
    num_rounds, 
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=10,
    verbose_eval=20
)

y_pred = model.predict(dtest)
y_pred_labels = np.round(y_pred)  

print(f"\nTop 10 Prediction Results: {y_pred_labels[:10]}")
print(f"Top 10 Actual Tags: {y_test[:10].values}")

accuracy = accuracy_score(y_test, y_pred_labels)
print(f"Accuracy rate: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred_labels)
print("\nConfusion Matrix:")
print(cm)

class_names = [str(cls) for cls in np.unique(y)]  
report = classification_report(y_test, y_pred_labels, target_names=class_names)
print("\nClassification Report:")
print(report)

# Confusion Matrix Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, 
            yticklabels=class_names)
plt.xlabel('Prediction Label')
plt.ylabel('Authenticity Label')
plt.title('Confusion Matrix')

all_features = X.columns.tolist()
importance = model.get_score(importance_type='weight')
importance_full = {feature: importance.get(feature, 0) for feature in all_features}

print("\nThe Importance of All Features:")
for feature, score in importance_full.items():
    print(f"{feature}: {score}")


# In[ ]:


import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import load_diabetes
get_ipython().run_line_magic('matplotlib', 'inline')

# SHAP Analysis
explainer = shap.TreeExplainer(model)
shap_values_train = explainer.shap_values(X_train)

plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values_train, X_train, feature_names=all_features, show=False)

fig = plt.gcf()
ax = plt.gca()

for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
             ax.get_xticklabels() + ax.get_yticklabels()):
    item.set_fontsize(18)
        
for child in ax.get_children():
    if hasattr(child, 'colorbar'):
        colorbar = child.colorbar
        if colorbar:
          
            colorbar.set_label(colorbar.get_label().get_text(), fontsize=22)
          
            colorbar.ax.tick_params(labelsize=22)

plt.tight_layout()
plt.show()


# In[ ]:


import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train) 

feature_names = X.columns.tolist()

features_to_plot = ['xxxx']  #Feature Name

plt.figure(figsize=(15, 10))

# Generate SHAP dependence plot
for i, feature in enumerate(features_to_plot):
    plt.subplot(2, 4, i+1) 
    
    feature_idx = feature_names.index(feature)
    
    shap.dependence_plot(
        feature_idx, 
        shap_values, 
        X_train, 
        feature_names=feature_names,
        dot_size=50,
        interaction_index=None,  
        show=False  
    )

    ax = plt.gca()

    unique_values = sorted(X_train[feature].unique())

    if len(unique_values) == 2:  
        plt.xticks(unique_values, ['No', 'Yes'])
    elif len(unique_values) <= 5: 
        plt.xticks(unique_values, [str(val) for val in unique_values])
    else:  
        current_ticks, _ = plt.xticks()  
        new_ticks = np.linspace(min(current_ticks), max(current_ticks), 5)
        plt.xticks(new_ticks, [f"{val:.1f}" for val in new_ticks])
    
    plt.title(f'SHAP dependence plot: {feature}')
plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
plt.tight_layout()
plt.savefig('single_feature_shap_dependence.png', dpi=300)
plt.show()

