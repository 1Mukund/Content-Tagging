import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# === CONFIGURATION ===
tone_tags = ['Aspirational', 'Informative', 'Inclusive', 'Urgent', 'Conversational',
'Empathetic', 'Elegant', 'Energetic', 'Lifestyle focused', 'Professional',
'Direct', 'FOMO driven', 'Real time', 'Warm', 'Reassuring',
'Action Oriented', 'Promotional', 'Investment Oriented', 'Emotional',
'Exclusive', 'Exciting']

content_tag_column = 'Content Tags'
required_fields = ["Message", "Campaign Type", "Target Project"]

# === STEP 1: Load Data ===
train_df = pd.read_excel("labeled_data.xlsx", engine='openpyxl')
raw_df = pd.read_excel("raw_data.xlsx", engine='openpyxl')

# === STEP 2: Clean Columns ===
train_df.columns = train_df.columns.str.strip()
raw_df.columns = raw_df.columns.str.strip()

# === STEP 3: Drop Incomplete Rows ===
train_df.dropna(subset=required_fields + [content_tag_column], inplace=True)
raw_df.dropna(subset=required_fields, inplace=True)
train_df.reset_index(drop=True, inplace=True)
raw_df.reset_index(drop=True, inplace=True)

# === STEP 4: Clean Tone Tags ===
train_df[tone_tags] = train_df[tone_tags].fillna(0).infer_objects().astype(int)

# === STEP 5: Drop Tone Tags with Only Zeros ===
used_tone_tags = [tag for tag in tone_tags if train_df[tag].sum() > 0]
if not used_tone_tags:
    raise ValueError("❌ No tone tags have any positive samples. Cannot train tone model.")

# === STEP 6: Prepare Inputs and Targets ===
X_train = train_df[required_fields]
y_tone = train_df[used_tone_tags]
y_content = train_df[content_tag_column]

# === STEP 7: Build Preprocessor ===
vectorizer = TfidfVectorizer(max_features=500)
ohe = OneHotEncoder(handle_unknown='ignore')
preprocessor = ColumnTransformer([
    ("tfidf", vectorizer, "Message"),
    ("onehot", ohe, ["Campaign Type", "Target Project"])
])

# === STEP 8: Train Models ===
tone_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", MultiOutputClassifier(LogisticRegression(max_iter=1000)))
])
tone_model.fit(X_train, y_tone)

content_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier())
])
content_model.fit(X_train, y_content)

# === STEP 9: Predict on Raw Data ===
predicted_tones = []
predicted_content_tags = []

for _, row in raw_df.iterrows():
    test_input = pd.DataFrame([{
        "Message": row["Message"],
        "Campaign Type": row["Campaign Type"],
        "Target Project": row["Target Project"]
    }])
    
    tone_preds = tone_model.predict(test_input)[0]
    tone_labels = [tag for tag, val in zip(used_tone_tags, tone_preds) if val == 1]
    predicted_tones.append(", ".join(tone_labels))
    
    content_pred = content_model.predict(test_input)[0]
    predicted_content_tags.append(content_pred)

# === STEP 10: Save Predictions ===
raw_df["Predicted Tones"] = predicted_tones
raw_df["Predicted Content Tag"] = predicted_content_tags
raw_df.to_excel("predicted_output.xlsx", index=False, engine='openpyxl')

print("✅ Predictions saved to predicted_output.xlsx")