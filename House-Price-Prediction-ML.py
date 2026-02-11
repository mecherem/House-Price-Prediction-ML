import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# ==========================================
# 1. DATASET CREATION / VERİ SETİ OLUŞTURMA
# ==========================================
# Defining our house data with English labels / Verileri İngilizce başlıklarla tanımlıyoruz
data = {
    'SqMeter': [50, 80, 100, 120, 150, 200, 250, 300, 85, 110, 140, 170],
    'RoomCount': [1, 2, 3, 3, 4, 5, 6, 7, 2, 3, 3, 4],
    'BuildingAge': [20, 10, 5, 1, 15, 2, 25, 8, 12, 4, 10, 3],
    'Price': [1500, 2500, 3500, 4200, 4800, 7000, 7500, 9500, 2700, 3800, 4500, 5500]
}

# Converting dictionary to a DataFrame / Sözlüğü DataFrame yapısına çeviriyoruz
df = pd.DataFrame(data)

# ==========================================
# 2. FEATURE SELECTION / ÖZELLİK SEÇİMİ
# ==========================================
# X: Independent variables (features) / X: Bağımsız değişkenler (özellikler)
X = df[['SqMeter', 'RoomCount', 'BuildingAge']] 

# y: Dependent variable (target price) / y: Bağımlı değişken (hedef fiyat)
y = df['Price'] 

# Splitting data: 80% for training, 20% for testing / Veriyi %80 eğitim, %20 test olarak ayırıyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. MODELING / MODELLEME
# ==========================================
# Initializing the Random Forest algorithm / Random Forest algoritmasını başlatıyoruz
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Training the model with training data / Modeli eğitim verileriyle eğitiyoruz
model.fit(X_train, y_train)

# ==========================================
# 4. PERFORMANCE METRICS / BAŞARI ÖLÇÜTÜ
# ==========================================
# Predicting test data to check accuracy / Doğruluğu kontrol etmek için test verilerini tahmin ediyoruz
predictions = model.predict(X_test)

# Calculating R2 Score (1.0 is perfect) / R2 Skorunu hesaplıyoruz (1.0 mükemmeldir)
score = r2_score(y_test, predictions)
print(f"Model R2 Score / Başarı Skoru: {score:.2f}")

# ==========================================
# 5. VISUALIZATION / GÖRSELLEŞTİRME
# ==========================================
plt.figure(figsize=(10, 6))

# Plotting actual vs predicted values / Gerçek ve tahmin edilen değerleri çizdiriyoruz
sns.regplot(x=y_test, y=predictions, scatter_kws={'color':'blue'}, line_kws={'color':'red'})

plt.xlabel("Actual Price / Gerçek Fiyat ($)")
plt.ylabel("Predicted Price / Tahmin Edilen Fiyat ($)")
plt.title("House Price Prediction Analysis / Ev Fiyat Tahmin Analizi")
plt.show()
