import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

#Step 1 → Load dataset (Employee.csv)
df = pd.read_csv(r"C:\Users\Virendar\OneDrive\Desktop\5th Sem\DM_Project\Employee.csv")
print(df.head())
print(df.shape)


#Step 2 → Drop target column (LeaveOrNot)
df_clean = df.drop(columns=["LeaveOrNot"], errors='ignore')
print(df_clean.head())
print(df.shape)


#Step 3 → Identify numeric & categorical columns
num_cols = df_clean.select_dtypes(include="number").columns.tolist()
cat_cols = df_clean.select_dtypes(include="object").columns.tolist()
print("Numeric:", num_cols)
print("Categorical:", cat_cols)



#Step 4 → Handle missing values
# numeric → mean
for c in num_cols:
    df_clean[c] = df_clean[c].fillna(df_clean[c].mean())

# categorical → most frequent value
for c in cat_cols:
    df_clean[c] = df_clean[c].fillna(df_clean[c].mode()[0])
    
    

#Step 5 → Convert categorical to numbers (One-hot encoding)
df_model = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)



#Step 6 → Scale numeric values
scaler = StandardScaler()
X = scaler.fit_transform(df_model)



# Step 6.1 → Find optimal number of clusters (Elbow Method)
inertia = []
K = range(2, 9)  
for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    inertia.append(km.inertia_)   # inertia = sum of squared distances
plt.plot(K, inertia, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method to Determine Optimal K")
plt.show()


#Step 7 → Apply K-means (3 clusters)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)
df_clean["cluster"] = clusters
print(df_clean["cluster"].value_counts())


#Step 8 → visualization using PCA Plot
pca = PCA(n_components=2)
reduced = pca.fit_transform(X)
plt.scatter(reduced[:,0], reduced[:,1], c=clusters)
plt.title("K-means Employee Segmentation")
plt.show()


#Step 9 → Save final dataset and the dataset used in the model
df_model.to_csv(r"C:\Users\Virendar\OneDrive\Desktop\5th Sem\DM_Project\Employee_Model.csv", index=False)
df_clean.to_csv(r"C:\Users\Virendar\OneDrive\Desktop\5th Sem\DM_Project\Employee_Clustered.csv", index=False)




