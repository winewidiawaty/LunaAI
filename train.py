#------------------ALGORITMA RANDOM FOREST REGRESSOR------------------
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error

# df = pd.read_csv("Menstural_cyclelength.csv")
# df = df.sort_values(by=['new_id', 'cycle_number'])
# df['next_cycle_length'] = df.groupby('new_id')['cycle_length'].shift(-1)
# df_clean = df.dropna(subset=['age', 'cycle_number', 'cycle_length','next_cycle_length']).copy()

# x = df_clean[['age', 'cycle_number', 'cycle_length']]
# y = df_clean['next_cycle_length']
# X_train, X_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

# # model = RandomForestRegressor(n_estimators=100, random_state=42)
# model = RandomForestRegressor(
#     n_estimators=200,
#     max_depth=10,
#     min_samples_split=5, 
#     random_state=42
#     )
# model.fit(X_train, y_train)

# pred_eval = model.predict(X_test)
# print(f"MAE Model: {mean_absolute_error(y_test, pred_eval):.2f} hari")

# joblib.dump(model, "models/rf_cycle_model.pkl")
# print("Model berhasil disimpan ke models/rf_cycle_model.pkl")

#------------------ALGORITMA GRADIENT BOOSTING REGRESSOR------------------
# import pandas as pd
# import numpy as np
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import GradientBoostingRegressor
# from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

# df = pd.read_csv("Menstural_cyclelength.csv")
# df = df.sort_values(by=['new_id', 'cycle_number'])
# df['next_cycle_length'] = df.groupby('new_id')['cycle_length'].shift(-1)
# df['user_mean_cycle'] = df.groupby('new_id')['cycle_length'].transform('mean')
# df['diff_from_mean'] = df['cycle_length'] - df['user_mean_cycle']
# df['age_group'] = pd.cut(df['age'], bins=[0,18,25,35,100], labels=[1,2,3,4]).astype(float)
# df_clean = df.dropna(subset=['age','cycle_number','cycle_length','next_cycle_length','user_mean_cycle']).copy()

# features = ['age','cycle_number','cycle_length','user_mean_cycle','diff_from_mean','age_group']
# x = df_clean[features]
# y = df_clean['next_cycle_length']
# X_train, X_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

# model = GradientBoostingRegressor(
#     n_estimators=150,
#     learning_rate=0.05,
#     max_depth=3, 
#     random_state=42
#     )

# model.fit(X_train, y_train)
# pred_eval = model.predict(X_test)
# mae = mean_absolute_error(y_test, pred_eval)
# rmse = np.sqrt(mean_absolute_error(y_test,pred_eval))
# r2 = r2_score(y_test, pred_eval)

# print("RESULT EVALUASI")
# print(f"MAE : {mae:.2f} hari")
# print(f"RMSE : {rmse:.2f} hari")
# print(f"R2 : {r2:.2f} hari")

# joblib.dump(model, "models/rf_cycle_model.pkl")
# print("Model berhasil disimpan ke models/rf_cycle_model.pkl")

#------------------ALGORITMA XGBOOST------------------
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df = pd.read_csv("Menstural_cyclelength.csv")
df = df.sort_values(by=['new_id', 'cycle_number'])
df['next_cycle_length'] = df.groupby('new_id')['cycle_length'].shift(-1)
df['user_mean_cycle'] = df.groupby('new_id')['cycle_length'].transform('mean')
df['diff_from_mean'] = df['cycle_length'] - df['user_mean_cycle']
df['age_group'] = pd.cut(df['age'], bins=[0,18,25,35,100], labels=[1,2,3,4]).astype(float)
df_clean = df.dropna(subset=['age','cycle_number','cycle_length','next_cycle_length','user_mean_cycle']).copy()

features = ['age','cycle_number','cycle_length','user_mean_cycle','diff_from_mean','age_group']
x = df_clean[features]
y = df_clean['next_cycle_length']
X_train, X_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=3, 
    random_state=42
    )

model.fit(X_train, y_train)
pred_eval = model.predict(X_test)
mae = mean_absolute_error(y_test, pred_eval)
rmse = np.sqrt(mean_squared_error(y_test,pred_eval))
r2 = r2_score(y_test, pred_eval)

print("RESULT EVALUASI")
print(f"MAE : {mae:.2f} hari")
print(f"RMSE : {rmse:.2f} hari")
print(f"R2 : {r2:.2f} hari")

joblib.dump(model, "models/rf_cycle_model.pkl")
print("Model berhasil disimpan ke models/rf_cycle_model.pkl")