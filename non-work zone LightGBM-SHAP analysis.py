#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

data = pd.read_excel("xxxxx") # Replace the file path with the actual path.

X = data.iloc[:, :-1]  
y = data.iloc[:, -1]   

print(f"Dataset Shape: {data.shape}")
print(f"Feature Name: {X.columns.tolist()}")
print(f"Target Category: {np.unique(y)}")

dftrain, dftest = train_test_split(data, test_size=0.2, random_state=42)

# Create LightGBM dataset
lgb_train = lgb.Dataset(dftrain.drop('Target variable', axis=1), label=dftrain['Target variable'])
lgb_valid = lgb.Dataset(dftest.drop('Target variable', axis=1), label=dftest['Target variable'], reference=lgb_train)

boost_round = 50
early_stop_rounds = 10

params = {
    'boosting_type': 'gbdt',
    'objective': 'binary', 
    'metric': 'binary_logloss',  
    'num_leaves':100,
    'learning_rate': 0.7,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq':1,
    'verbose': -1  
}

results = {}

gbm = lgb.train(
    params,
    lgb_train,
    num_boost_round=boost_round,
    valid_sets=[lgb_train, lgb_valid],
    valid_names=['train', 'validate'],
    callbacks=[lgb.early_stopping(early_stop_rounds), lgb.record_evaluation(results)]
)

y_pred_train = gbm.predict(dftrain.drop('Target variable', axis=1), num_iteration=gbm.best_iteration)
y_pred_test = gbm.predict(dftest.drop('Target variable', axis=1), num_iteration=gbm.best_iteration)

y_pred_train_class = np.round(y_pred_train).astype(int)
y_pred_test_class = np.round(y_pred_test).astype(int)

print('train accuracy: {:.5}'.format(accuracy_score(dftrain['Target variable'], y_pred_train_class)))
print('valid accuracy: {:.5}\n'.format(accuracy_score(dftest['Target variable'], y_pred_test_class)))

y_test = dftest['Target variable']  
y_pred = gbm.predict(dftest.drop('Target variable', axis=1), num_iteration=gbm.best_iteration)
y_pred_class = (y_pred >= 0.5).astype(int)  

accuracy = accuracy_score(y_test, y_pred_class)
print(f"Accuracy rate: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred_class)
print("\nConfusion Matrix:")
print(cm)

class_names = [str(cls) for cls in np.unique(y)] 
report = classification_report(y_test, y_pred_class, target_names=class_names)
print("\nClassification Report:")
print(report)

importance = gbm.feature_importance(importance_type='split')
print("\nFeature Importance:")
features = dftest.drop('Target variable', axis=1).columns
for feature, score in zip(features, importance):
    print(f"{feature}: {score}")


# In[ ]:


all_features = dftrain.drop('Target variable', axis=1).columns.tolist()

X_train = dftrain.drop('Target variable', axis=1).values  

# SHAP analysis
explainer = shap.TreeExplainer(gbm)
shap_values_train = explainer.shap_values(X_train)  

if isinstance(shap_values_train, list):
    shap_values_train = shap_values_train[1]  

plt.figure(figsize=(24, 22))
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
            
            colorbar.set_label(colorbar.get_label().get_text(), fontsize=18)
            
            colorbar.ax.tick_params(labelsize=18)

plt.tight_layout()
plt.show()


# In[ ]:


import shap
explainer = shap.TreeExplainer(gbm)
shap_values = explainer.shap_values(dftest.drop('Target variable', axis=1))
feature_names = dftest.drop('Target variable', axis=1).columns.tolist()
feature_to_plot = 'xxxxx' # Feature Name 

plt.figure(figsize=(10, 8))

# Plot SHAP Dependency Graph
shap.dependence_plot(
    feature_to_plot,
    shap_values,
    dftest.drop('Target variable', axis=1),
    feature_names=feature_names,
    dot_size=50,
    interaction_index=None,  
    show=False 
)

plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5)

unique_values = sorted(dftest[feature_to_plot].unique())
if len(unique_values) == 2:
    plt.xticks(unique_values, ['No', 'Yes'])
elif len(unique_values) <= 5: 
    plt.xticks(unique_values, [str(val) for val in unique_values])
else:
    current_ticks = plt.xticks()[0]
    new_ticks = np.linspace(min(current_ticks), max(current_ticks), 5)
    plt.xticks(new_ticks, [f"{val:.1f}" for val in new_ticks])

plt.title(f'SHAP dependence plot for {feature_to_plot}')
plt.tight_layout()
plt.savefig('single_feature_shap_dependence.png', dpi=300)
plt.show()

