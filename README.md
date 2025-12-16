# 🏷️ AI-Powered Campaign Content Tagger

A Streamlit web application that combines **Unsupervised Machine Learning** + **AI (OpenAI/Gemini/Llama)** for automatic campaign message tagging and tone analysis.

## ✨ Features

- 📁 **File Upload**: Support for Excel (.xlsx, .xls) and CSV files
- 🤖 **ML Analysis**: K-Means clustering + LDA topic modeling (no API needed)
- 🧠 **AI Analysis**: Multiple AI providers supported:
  - OpenAI GPT-3.5
  - Google Gemini Pro
  - Llama (via Ollama - local)
  - Llama (via Groq - cloud)
- 🏷️ **Auto Tagging**: Content tags, tone tags, and summaries
- 📝 **Customizable Prompts**: Edit AI prompts to fit your needs
- 💾 **Export**: Download tagged results as Excel

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/content-tagger.git
cd content-tagger
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r ai_content_tagger/requirements.txt
```

### 4. Run the app
```bash
streamlit run ai_content_tagger/app.py
```

## 📊 How It Works

### ML Analysis (No API Required)
- **K-Means Clustering**: Groups similar messages together
- **LDA Topic Modeling**: Discovers hidden content themes
- **Semantic Tagging**: Keyword-based categorization

### AI Analysis (API Key Required)
- **Content Tags**: AI-generated content categories
- **Tone Tags**: Emotional/stylistic analysis
- **Summary**: Brief message summary
- **New Tag Suggestions**: AI can suggest custom tags

## 🏷️ Available Tags

### Content Tags
| Campaign Type | Audience |
|--------------|----------|
| Promotional, Product_Launch, Product_Update | B2B, B2C |
| Educational, Onboarding, Re-engagement | Premium_Users |
| Transactional, Reminder, Event | New_Users |
| Newsletter, Survey_Feedback, Referral | Existing_Users |
| Loyalty_Rewards, Seasonal, Announcement, Support | |

### Tone Tags
- Urgent, Professional, Friendly, Aspirational
- Informative, Empathetic, Exclusive, Playful
- Direct, Persuasive, Reassuring, Exciting
- FOMO_Driven, Grateful

## 📁 Input File Format

Your Excel/CSV file should have at least a column with messages:

| Message | Campaign Type (optional) | Target Project (optional) |
|---------|-------------------------|--------------------------|
| Get 50% off all products! | Promotional | Project A |
| Welcome to our platform! | Onboarding | Project B |

## 🔧 Configuration

### Using Ollama (Local Llama)
```bash
# Install Ollama from ollama.ai
ollama serve
ollama pull llama3
```

### Using Groq (Free Cloud Llama)
Get free API key from: https://console.groq.com

## 📄 License

MIT License

## 🤝 Contributing

Pull requests are welcome!