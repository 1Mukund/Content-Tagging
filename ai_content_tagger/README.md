# 🏷️ AI-Powered Content Tagger

A Streamlit web app that combines **Unsupervised ML** + **AI (OpenAI/Gemini)** for automatic campaign message tagging.

## Features

- 📁 **File Upload**: Support for Excel (.xlsx, .xls) and CSV files
- 🤖 **ML Analysis**: K-Means clustering + LDA topic modeling
- 🧠 **AI Analysis**: OpenAI GPT or Google Gemini for intelligent tagging
- 🏷️ **Auto Tagging**: Content tags, tone tags, and summaries
- 💾 **Export**: Download tagged results as Excel

## Installation

```bash
cd ai_content_tagger
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

## Usage

1. Upload your Excel/CSV file with campaign messages
2. Select the column containing messages
3. (Optional) Add OpenAI or Gemini API key for AI analysis
4. Click "Run Analysis"
5. Download the tagged results

## Analysis Types

### ML Analysis (No API needed)
- **Clustering**: Groups similar messages
- **Topic Modeling**: Discovers content themes
- **Semantic Tags**: Keyword-based categorization

### AI Analysis (API key required)
- **Content Tags**: AI-generated content categories
- **Tone Tags**: Emotional/stylistic analysis
- **Summary**: Brief message summary