#!/usr/bin/env python
# coding: utf-8

# #  Student Performance Prediction Using Machine Learning

# In[10]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# # 1. Problem Statement
# Predict students' final examination scores based on their study habits, attendance, AI tool usage, sleeping hours, 
# and previous academic performance.

# In[11]:


df2=pd.read_csv("student_study_habits_ai_impact.csv")


# #  Project Objective
# 
# Predict students' final exam scores.
# Analyze factors associated with academic performance.
# Identify patterns in students' study habits.
# Build a Machine Learning regression model.

# # Problem Type
# 
# * Machine Learning --> Supervised Learning Model 
# * Task --> Regression (outcome in Percentage
# * Domain: Education Technology (EdTech)
# * Technical Domain: Data Science and Machine Learning
# * Subdomain: Predictive Analytics
# * Problem Type: Supervised Machine Learning (Regression)
# * Target Value Final_Exam_Score

# #  Dataset Information
# 
# Total records: 5,000 students.
# Total columns: 8.
# Data includes study hours, attendance, AI usage, sleep hours, previous GPA, and exam scores.
# Target variable: Final_Exam_Score.

# In[12]:


df2


# In[13]:


df2.shape


# In[14]:


df2.info()


# 

# In[15]:


cols = [
    'Study_Hours_Per_Day',
    'Attendance_Percentage',
    'AI_Tools_Usage_Hours',
    'Sleep_Hours_Per_Night',
    'Previous_GPA'
]

for col in cols:
    sns.histplot(df2[col], kde=True)
    plt.title(col)
    plt.show()


# # A. Exploratory Data Analysis (EDA)
# 
# 
# 
# ✅ Checked missing values using isnull().sum().
# 
# ✅ Explored missing-value treatment using median.
# 
# ✅ Created correlation heatmaps.
# 
# ✅ Created boxplots to identify outliers.

# In[16]:


df2.isna().sum()


# In[17]:


df2.duplicated().sum()
# No Duplicates Value


# In[ ]:





#missing value filled by median of that particular column so it does not affect by outliers
#used median imputation to handle missing numerical values because the median is robust to outliers and helps preserve
#the central tendency of the data
# In[18]:


df3=df2.fillna(df2.median(numeric_only=True))


# In[19]:


df3


# In[20]:


df3.isna().sum()


# In[21]:


df3["AI_Usage_Purpose"].unique()


# In[22]:


plt.figure(figsize=(10, 6))
plt.title("AI Usage Purpose")
sns.countplot(df3,x=df3["AI_Usage_Purpose"])

#Most of Student use AI tools for Understanding the Concepts
#approx 1k student Not using Ai for study
#750 student using Ai tool to solve the Assignment
# In[25]:


plt.figure(figsize=(10, 6))

sns.boxplot(data=df3.select_dtypes(include="number"))

plt.xticks(rotation=30)
plt.show()

#Boxplot Insights
#Study Hours: Most students study 3–6 hours daily, with a few high outliers.
##Attendance: Most students have 74–90% attendance, with some low outliers.
#AI Usage: Most students use AI tools for 0.5–2 hours, with several high outliers.
#Sleep Hours: Most students sleep 6–8 hours, with a few outliers.
#Previous GPA: GPA values are relatively consistent, with no significant outliers.
# In[26]:


plt.title("Correlation among the input and output column")
sns.heatmap(df3[["Study_Hours_Per_Day","Attendance_Percentage","AI_Tools_Usage_Hours","Previous_GPA","Final_Exam_Score"]].corr(),annot=True,cmap="coolwarm")

#from heat map there is only strong positive correlation between Study hours perday and final_exam_score
#Study Hours (0.81): Strong positive correlation with exam scores.
#Attendance (0.23): Weak positive correlation.
#Previous GPA (0.23): Weak positive correlation.
#AI Usage (0.14): Very weak positive correlation.
#Other Features: Almost no correlation with each other.
# # Feature engineering
#Performed One Hot Encoding for Purpose_Of_AI used by student 
# In[27]:


df_encoded = pd.get_dummies(
    df3,
    columns=['AI_Usage_Purpose'],
    dtype=int
)
df_encoded.head()


# I used One-Hot Encoding because the AI_Usage_Purpose column contains categorical (text) values, and machine learning algorithms generally require numerical inputs.
# 
# #  Why One-Hot Encoding?
# Converts text into numbers (0 and 1).
# Avoids creating a false ranking between categories.
# Helps machine learning models understand different purposes of AI usage.
# Allows us to analyze how each AI usage purpose relates to students' final exam scores.

# In[28]:


sns.heatmap(df_encoded[["AI_Usage_Purpose_Concept Understanding","AI_Usage_Purpose_Direct Assignment Solving","AI_Usage_Purpose_Not Used","AI_Usage_Purpose_Summarization","Final_Exam_Score"]].corr(),annot=True)


# Key Insights from Correlation Heatmap
# Concept Understanding (0.22): Weak positive correlation with exam scores.
# Direct Assignment Solving (-0.15): Weak negative correlation with exam performance.
# AI Not Used (-0.13): Weak negative correlation with exam scores.
# Summarization (0.002): Almost no correlation with exam scores.
# Overall: Using AI for concept understanding shows the strongest positive relationship with exam performance.

# In[29]:


x=df_encoded[["Study_Hours_Per_Day","Attendance_Percentage","AI_Tools_Usage_Hours","Sleep_Hours_Per_Night","Previous_GPA","AI_Usage_Purpose_Concept Understanding","AI_Usage_Purpose_Direct Assignment Solving","AI_Usage_Purpose_Not Used","AI_Usage_Purpose_Summarization"]]
y=df_encoded["Final_Exam_Score"]


# In[ ]:


x


# # Split Data

# In[30]:


from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# In[39]:


print("X_train:", x_train.shape)
print("X_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# In[ ]:







from sklearn.preprocessing import  StandardScaler
scale=StandardScaler()
x_train_scaled=scale.fit_transform(x_train)
x_test_scaled=scale.transform(x_test)


# In[45]:


x_train_scaled
x_test_scaled


# # Linear Regression

# In[46]:


from sklearn.linear_model import LinearRegression
linear=LinearRegression()
linear.fit(x_train_scaled,y_train)


# In[49]:


y_predi=linear.predict(x_test_scaled)


# In[57]:


from sklearn import metrics
print("Mean Absolute Error",metrics.mean_absolute_error(y_test,y_predi))
print("Mean Square Error",metrics.mean_squared_error(y_test,y_predi))
print("Root mean Squared Error",metrics.root_mean_squared_error(y_test,y_predi))


# In[169]:


from sklearn.metrics import r2_score
print("R2 ",metrics.r2_score(y_test,y_predi)*100)


# In[65]:


from sklearn.metrics import r2_score

y_train_pred = linear.predict(x_train_scaled)
y_test_pred = linear.predict(x_test_scaled)

print("Training R2:",
      r2_score(y_train, y_train_pred))

print("Testing R2:",
      r2_score(y_test, y_test_pred))


# # KNN Algorithms

# In[160]:


from sklearn.neighbors import KNeighborsRegressor
KNNreg= KNeighborsRegressor()
KNNreg.fit(x_train_scaled,y_train)


# In[163]:


y_predict_KNN=KNNreg.predict(x_test_scaled)


# In[164]:


print("Mean Absolute Error :",metrics.mean_absolute_error(y_test,y_predict_KNN))
print("Root Mean Squred Error: ",metrics.root_mean_squared_error(y_test,y_predict_KNN))
print("Mean Squared Error",metrics.mean_squared_error(y_test,y_predict_KNN))
print("R2 score",metrics.r2_score(y_test,y_predict_KNN)*100)



# In[ ]:





# # SVR

# In[76]:


from sklearn.svm import SVR
svr=SVR()
svr.fit(x_train_scaled,y_train)


# In[77]:


y_predict_svr=svr.predict(x_test_scaled)


# In[94]:


print("Mean Absolute Error :",metrics.mean_absolute_error(y_test,y_predict_svr))
print("Root Mean Squred Error: ",metrics.root_mean_squared_error(y_test,y_predict_svr))
print("Mean Squared Error",metrics.mean_squared_error(y_test,y_predict_svr))
print("R2 score",metrics.r2_score(y_test,y_predict_svr)*100)


# In[96]:


from sklearn.metrics import r2_score

y_train_pred = svr.predict(x_train_scaled)
y_test_pred = svr.predict(x_test_scaled)

print("Training R2:",
      r2_score(y_train, y_train_pred))

print("Testing R2:",
      r2_score(y_test, y_test_pred))


# # Decision Tree

# In[126]:


from sklearn.tree import DecisionTreeRegressor
trees=DecisionTreeRegressor()
trees.fit(x_train_scaled,y_train)


# In[125]:


y_predict_Desc_tree=trees.predict(x_test_scaled)


# In[132]:


print("Mean_Absolute_Error:  ",metrics.mean_absolute_error(y_test,y_predict_Desc_tree))
print("Root_Mean_Squred_error:  ",metrics.root_mean_squared_error(y_test,y_predict_Desc_tree))
print("Mean_squared_error:  ",metrics.mean_squared_error(y_test,y_predict_Desc_tree))
print("R2 score for Test: ",metrics.r2_score(y_test,y_predict_Desc_tree)*100)



# # Random Forest

# In[129]:


from sklearn.ensemble import RandomForestRegressor
rnf=RandomForestRegressor()


# In[130]:


rnf.fit(x_train_scaled,y_train)


# In[136]:


y_predict_enf=rnf.predict(x_test_scaled)


# In[154]:


print("Mean Absolute Error: ",metrics.mean_absolute_error(y_test,y_predict_enf))
print("Root_Mean_Squared_Error",metrics.root_mean_squared_error(y_test,y_predict_enf))
print("Mean_squared_error",metrics.mean_squared_error(y_test,y_predict_enf))
print("R2 Score: ",metrics.r2_score(y_test,y_predict_enf)*100)


# In[170]:


Evol=pd.DataFrame({
    "Algorithms":["linear_Reg","SVR","Descision_Tree","Random_Fores","KNN"],
    "MAE Score":[metrics.mean_absolute_error(y_test,y_predi),metrics.mean_absolute_error(y_test,y_predict_svr),metrics.mean_absolute_error(y_test,y_predict_Desc_tree),metrics.mean_absolute_error(y_test,y_predict_enf),metrics.mean_absolute_error(y_test,y_predict_KNN)]
  ,"R2_SCore":[metrics.r2_score(y_test,y_predi)*100,metrics.r2_score(y_test,y_predict_svr)*100,metrics.r2_score(y_test,y_predict_Desc_tree)*100, metrics.r2_score(y_test,y_predict_enf)*100,metrics.r2_score(y_test,y_predict_KNN)*100,]
})


# In[171]:


Evol


# # Linear Regression  has more Less Error

# In[ ]:
print("Project completed successfully!")



