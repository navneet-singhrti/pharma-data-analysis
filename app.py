import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer


df = pd.read_csv("pharma_realistic_10000.csv")


# Basic info
print(df.info())
print(df.isnull().sum())

# Handling missing values
# Clean missing values properly
df = df.ffill().bfill()

# Verify
print("Missing values after cleaning:")
print(df.isnull().sum())

# Convert categorical columns
df['is_combination_drug'] = df['is_combination_drug'].astype(int)

# Create new features
df['drug_type'] = df['num_ingredients'].apply(lambda x: 'Combination' if x > 1 else 'Single')

# Length of drug name
df['name_length'] = df['active_ingredient'].apply(len)
# -----------------------------
# 📊 ADVANCED TABLE VISUALIZATION
# -----------------------------

# Create summary table (better than raw data)
summary_table = df.groupby('active_ingredient').agg({
    'num_ingredients': 'mean',
    'name_length': 'mean',
    'is_combination_drug': 'sum'
}).reset_index()

summary_table.columns = [
    'Drug Name',
    'Avg Ingredients',
    'Avg Name Length',
    'Combination Count'
]

# Select top 10 drugs
summary_table = summary_table.sort_values(
    by='Combination Count',
    ascending=False
).head(10)

# Display table in console
print("\nTop 10 Drug Summary Table:\n")
print(summary_table)

# Plot table
plt.figure(figsize=(12,5))

plt.table(
    cellText=summary_table.values,
    colLabels=summary_table.columns,
    loc='center',
    cellLoc='center'
)

plt.axis('off')
plt.title("Top 10 Drugs Summary Table (Industry Level)")

plt.show()
summary_table.to_excel("drug_summary.xlsx", index=False)
# -----------------------------
# 📊 TOP DRUGS BAR PLOT
# -----------------------------
top_drugs = df['active_ingredient'].value_counts().head(10)

plt.figure(figsize=(10,6))

top_drugs.plot(kind='bar', color='green')

plt.title("Top 10 Drugs")
plt.xlabel("Drug Name")
plt.ylabel("Count")

plt.xticks(rotation=45)
plt.show()
# -----------------------------
# 🔥 MATRIX GRAPH (Correlation Matrix)
# -----------------------------
plt.figure(figsize=(8,6))

# Select numeric columns safely
corr = df.select_dtypes(include=['int64', 'float64']).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")

plt.title("Correlation Matrix")
plt.show()
# -----------------------------
# 📊 PANDAS AREA PLOT
# -----------------------------
df[['num_ingredients', 'name_length']].head(50).plot.area(figsize=(10,6))

plt.title("Area Plot (Pandas)")
plt.show()
df['risk_level'] = df['num_ingredients'].apply(lambda x: 'High' if x > 2 else 'Low')
# -----------------------------
# 📊 TABLE VISUALIZATION
# -----------------------------
plt.figure(figsize=(10,4))

table_data = df[['active_ingredient', 'drug_type', 'risk_level']].head(10)

plt.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    loc='center'
)

plt.axis('off')
plt.title("Sample Drug Data Table")

plt.show()
# -----------------------------
# 📊 BAR PLOT - Risk Level
# -----------------------------
# -----------------------------
# CREATE risk_level FIRST ✅
# -----------------------------
df['risk_level'] = df['num_ingredients'].apply(
    lambda x: 'High' if x > 2 else 'Low'
)

# -----------------------------
# THEN PLOT ✅
# -----------------------------
plt.figure(figsize=(8,6))

sns.countplot(
    data=df,
    x='risk_level',
    hue='risk_level',
    palette='coolwarm',
    legend=False
)

plt.title("Risk Level Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Count")

plt.show()
# -----------------------------
# 📊 ADVANCED PAIR PLOT
# -----------------------------
sns.pairplot(
    df,
    vars=['num_ingredients', 'name_length'],
    hue='drug_type',
    palette='Set2',
    diag_kind='kde'
)

plt.suptitle("Pair Plot Analysis", y=1.02)

plt.show()
sns.scatterplot(
    data=df,
    x='num_ingredients',
    y='name_length',
    hue='drug_type'
)

plt.title("Advanced Scatter Plot")
plt.show()

df['drug_type'].value_counts().plot(kind='bar')
plt.title("Drug Type Distribution")
plt.show()
df['is_combination_drug'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Combination Drug Ratio")
plt.show()
top_drugs = df['active_ingredient'].value_counts().head(10)
top_drugs.plot(kind='barh')
plt.title("Top 10 Drugs")
plt.show()
print("Combination Drug %:", df['is_combination_drug'].mean()*100)
X = df[['num_ingredients', 'name_length']]
y = df['is_combination_drug']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
print("Accuracy:", model.score(X_test, y_test))
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
def recommend_drug(n):
    return df.sample(n)[['active_ingredient', 'drug_type']]
df['risk_level'] = df['num_ingredients'].apply(lambda x: 'High' if x > 2 else 'Low')
vectorizer = TfidfVectorizer()
X_text = vectorizer.fit_transform(df['active_ingredient'])
top_drugs = df['active_ingredient'].value_counts().head(5)

# Convert to values
values = top_drugs.values
labels = top_drugs.index

# Calculate cumulative values
cumulative = np.cumsum(values)

# Create figure
plt.figure(figsize=(10,6))

# Plot bars
for i in range(len(values)):
    if i == 0:
        plt.bar(labels[i], values[i])
    else:
        plt.bar(labels[i], values[i], bottom=cumulative[i-1])

# Add total bar
total = cumulative[-1]
plt.bar('Total', total)

# Labels
plt.title("Waterfall Chart - Top Drug Contribution")
plt.xlabel("Drugs")
plt.ylabel("Count")

plt.xticks(rotation=45)
plt.show()
