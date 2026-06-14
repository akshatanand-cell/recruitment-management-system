import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

age = np.random.randint(21, 45, n)
education = np.random.choice([0, 1, 2, 3], n, p=[0.1, 0.3, 0.4, 0.2])
experience = np.clip(np.random.normal(5, 3, n).astype(int), 0, 20)
technical_score = np.random.randint(40, 100, n)
aptitude_score = np.random.randint(40, 100, n)
communication_score = np.random.randint(40, 100, n)
certifications = np.random.randint(0, 8, n)
prev_experience = np.random.choice([0, 1], n, p=[0.35, 0.65])

score = (
    (education * 8) +
    (experience * 2) +
    (technical_score * 0.35) +
    (aptitude_score * 0.25) +
    (communication_score * 0.2) +
    (certifications * 3) +
    (prev_experience * 10) +
    np.random.normal(0, 5, n)
)

threshold = np.percentile(score, 45)
selected = (score >= threshold).astype(int)

df = pd.DataFrame({
    'Age': age,
    'Education_Level': education,
    'Years_of_Experience': experience,
    'Technical_Skill_Score': technical_score,
    'Aptitude_Test_Score': aptitude_score,
    'Communication_Score': communication_score,
    'Number_of_Certifications': certifications,
    'Previous_Job_Experience': prev_experience,
    'Selected': selected
})

df.to_csv('recruitment_data.csv', index=False)
print(f"Dataset: {len(df)} records | Selected: {selected.sum()} | Not Selected: {n-selected.sum()}")
