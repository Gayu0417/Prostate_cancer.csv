import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
import joblib

df = pd.read_csv('Prostate_Cancer.csv') # Load Data
print("Original Data Loaded:", df.shape)

df = df.drop_duplicates() # Data Cleaning
df = df.fillna(df.median(numeric_only=True))
df = df.fillna(df.mode().iloc[0])
print("After Cleaning:",df.shape)
# pre-processing
for c in df.select_dtypes(include='object'): # Convert String → Number
 df[c] = LabelEncoder().fit_transform(df[c])
print("After Encoding:",df.head())

corr = df.corr()['fractal_dimension'].abs() # Feature Selection (keep only useful features)
features = corr[corr>0.1].index.drop('fractal_dimension')
print("co-relations:\n",corr,"\nSelected Features:",list(features))

x = df[features] # Split Data for training
y = df['fractal_dimension']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression() #  Train & Evaluate
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print("R2 Score:",r2_score(y_test,y_pred))
print("Mean Squared Error:", mean_squared_error(y_test,y_pred))

joblib.dump(model, 'Cancer_model.pkl')  # Save the model as .pkl automatically
print("Cancer_model.pkl file created successfully!")