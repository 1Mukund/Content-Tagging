import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
import os
import requests
from io import BytesIO

# Optional AI imports
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

st.set_page_config(
    page_title="AI Content Tagger",
    page_icon="🏷️",
    layout="wide"
)

st.title("🏷️ AI-Powered Content Tagger")
st.markdown("Upload your campaign messages and get automatic AI + ML based content tags")

# ============ DEFAULT PROMPT ============
DEFAULT_PROMPT = """You are an expert marketing content analyzer specializing in campaign message classification. Your task is to analyze marketing messages and provide accurate, consistent tagging.

## YOUR TASK:
Analyze the given marketing message and classify it with appropriate tags.

## CONTENT TAGS (Select 1-3 most relevant):
Choose from these predefined categories OR suggest a new relevant tag if none fit:

**Campaign Type Tags:**
- Promotional: Sales, discounts, offers, deals, coupons
- Product_Launch: New product/feature announcements
- Product_Update: Updates, improvements, enhancements to existing products
- Educational: Tips, guides, tutorials, how-to content
- Onboarding: Welcome messages, getting started, first-time user content
- Re-engagement: Win-back campaigns, inactive user outreach
- Transactional: Order confirmations, receipts, shipping updates
- Reminder: Payment reminders, appointment reminders, renewal notices
- Event: Webinars, workshops, conferences, live events
- Newsletter: Regular updates, news digests, weekly/monthly roundups
- Survey_Feedback: Feedback requests, surveys, reviews
- Referral: Refer-a-friend, affiliate programs
- Loyalty_Rewards: Points, rewards, membership benefits
- Seasonal: Holiday campaigns, festive offers, seasonal content
- Announcement: Company news, policy changes, important updates
- Support: Help content, FAQ, customer service

**Audience Tags:**
- B2B: Business-to-business content
- B2C: Business-to-consumer content
- Premium_Users: Content for paid/premium customers
- New_Users: Content targeting new customers
- Existing_Users: Content for current customers

## TONE TAGS (Select 1-3 most relevant):
- Urgent: Creates time pressure, immediate action needed
- Professional: Formal, business-like communication
- Friendly: Warm, approachable, conversational
- Aspirational: Inspiring, motivational, goal-oriented
- Informative: Educational, fact-based, explanatory
- Empathetic: Understanding, supportive, caring
- Exclusive: VIP treatment, special access, limited availability
- Playful: Fun, humorous, light-hearted
- Direct: Straightforward, no-nonsense, clear
- Persuasive: Convincing, compelling, sales-focused
- Reassuring: Calming, trust-building, confidence-inspiring
- Exciting: Energetic, enthusiastic, dynamic
- FOMO_Driven: Fear of missing out, scarcity-based
- Grateful: Thankful, appreciative

## RULES:
1. ONLY analyze what is explicitly present in the message
2. DO NOT assume or infer information not clearly stated
3. If unsure about a tag, DO NOT include it
4. Select the MOST relevant tags, not all possible tags
5. If the message doesn't fit predefined tags well, suggest a new descriptive tag
6. Keep summary factual and based only on message content

## OUTPUT FORMAT (Follow exactly):
TAGS: [comma-separated content tags]
TONE: [comma-separated tone tags]
SUMMARY: [One sentence factual summary of the message]
NEW_TAG: [Only if you suggest a new tag not in the predefined list, otherwise write "None"]

## EXAMPLE:
Message: "Flash Sale! 50% off all items for the next 24 hours only. Don't miss out!"

TAGS: Promotional, Seasonal
TONE: Urgent, FOMO_Driven, Exciting
SUMMARY: Limited-time 50% discount offer valid for 24 hours.
NEW_TAG: None"""

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")

# AI Provider Selection
ai_provider = st.sidebar.selectbox(
    "Select AI Provider",
    ["None (ML Only)", "OpenAI", "Google Gemini", "Llama (Ollama)", "Llama (Groq)"]
)

api_key = None
llama_url = None

if ai_provider == "OpenAI":
    api_key = st.sidebar.text_input("OpenAI API Key", type="password")
elif ai_provider == "Google Gemini":
    api_key = st.sidebar.text_input("Gemini API Key", type="password")
elif ai_provider == "Llama (Ollama)":
    llama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434")
    st.sidebar.caption("Make sure Ollama is running with: `ollama run llama3`")
elif ai_provider == "Llama (Groq)":
    api_key = st.sidebar.text_input("Groq API Key", type="password")
    st.sidebar.caption("Get free API key from: https://console.groq.com")

# ML Configuration
st.sidebar.subheader("ML Settings")
n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 5)
n_topics = st.sidebar.slider("Number of Topics", 2, 10, 5)

# Custom Prompt Section
st.sidebar.subheader("📝 AI Prompt")
with st.sidebar.expander("Customize AI Prompt"):
    custom_prompt = st.text_area(
        "Edit the prompt used for AI analysis:",
        value=DEFAULT_PROMPT,
        height=200
    )
    st.caption("Use this to customize what the AI analyzes")

# ============ ML FUNCTIONS ============
def run_ml_analysis(messages, n_clusters, n_topics):
    """Run unsupervised ML analysis"""
    
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )
    
    X = vectorizer.fit_transform(messages)
    feature_names = vectorizer.get_feature_names_out()
    
    # K-Means Clustering
    actual_clusters = min(n_clusters, len(messages))
    kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    # Get cluster keywords
    cluster_keywords = {}
    for i in range(actual_clusters):
        center = kmeans.cluster_centers_[i]
        top_indices = center.argsort()[-5:][::-1]
        cluster_keywords[i] = [feature_names[idx] for idx in top_indices]
    
    # LDA Topic Modeling
    actual_topics = min(n_topics, len(messages))
    lda = LatentDirichletAllocation(n_components=actual_topics, random_state=42, max_iter=50)
    topic_distributions = lda.fit_transform(X)
    topic_labels = np.argmax(topic_distributions, axis=1)
    
    # Get topic keywords
    topic_keywords = {}
    for i in range(actual_topics):
        top_indices = lda.components_[i].argsort()[-5:][::-1]
        topic_keywords[i] = [feature_names[idx] for idx in top_indices]
    
    # Semantic tags based on keywords
    tag_rules = {
        'Promotional': ['sale', 'discount', 'offer', 'deal', 'save', '%', 'off'],
        'Product_Launch': ['new', 'launch', 'introducing', 'announce', 'release'],
        'Educational': ['learn', 'tip', 'guide', 'how', 'tutorial', 'help'],
        'Urgent': ['urgent', 'hurry', 'limited', 'expires', 'deadline', 'now'],
        'Exclusive': ['exclusive', 'vip', 'member', 'special', 'select'],
        'Appreciation': ['thank', 'thanks', 'appreciate', 'grateful'],
        'Onboarding': ['welcome', 'getting started', 'first', 'begin'],
        'Update': ['update', 'change', 'improve', 'enhance', 'upgrade'],
        'Reminder': ['reminder', 'don\'t forget', 'remember'],
        'Event': ['event', 'webinar', 'workshop', 'conference', 'join us']
    }
    
    semantic_tags = []
    for msg in messages:
        msg_lower = msg.lower()
        found = [tag for tag, keywords in tag_rules.items() 
                 if any(kw in msg_lower for kw in keywords)]
        semantic_tags.append(', '.join(found) if found else 'General')
    
    return {
        'cluster_labels': cluster_labels,
        'topic_labels': topic_labels,
        'semantic_tags': semantic_tags,
        'cluster_keywords': cluster_keywords,
        'topic_keywords': topic_keywords
    }

# ============ AI RESPONSE PARSER ============
def parse_ai_response(result):
    """Parse AI response to extract tags, tone, summary, and new tags"""
    tags = tone = summary = new_tag = ""
    for line in result.split('\n'):
        line = line.strip()
        if line.upper().startswith('TAGS:'):
            tags = line[5:].strip()
        elif line.upper().startswith('TONE:'):
            tone = line[5:].strip()
        elif line.upper().startswith('SUMMARY:'):
            summary = line[8:].strip()
        elif line.upper().startswith('NEW_TAG:'):
            new_tag = line[8:].strip()
    
    # Append new tag to tags if it's not "None"
    if new_tag and new_tag.lower() != 'none' and new_tag not in tags:
        tags = f"{tags}, {new_tag}" if tags else new_tag
    
    return tags, tone, summary

# ============ AI FUNCTIONS ============
def analyze_with_openai(messages, api_key, prompt):
    """Analyze messages using OpenAI"""
    openai.api_key = api_key
    
    ai_tags, ai_tones, ai_summaries = [], [], []
    progress = st.progress(0)
    
    for i, msg in enumerate(messages):
        try:
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Analyze this marketing message:\n\n{msg}"}
                ],
                max_tokens=150,
                temperature=0.3
            )
            result = response.choices[0].message.content
            tags, tone, summary = parse_ai_response(result)
            
        except Exception as e:
            tags, tone, summary = f"Error: {str(e)}", "", ""
        
        ai_tags.append(tags)
        ai_tones.append(tone)
        ai_summaries.append(summary)
        progress.progress((i + 1) / len(messages))
    
    return ai_tags, ai_tones, ai_summaries

def analyze_with_gemini(messages, api_key, prompt):
    """Analyze messages using Google Gemini"""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-pro')
    
    ai_tags, ai_tones, ai_summaries = [], [], []
    progress = st.progress(0)
    
    for i, msg in enumerate(messages):
        try:
            full_prompt = f"{prompt}\n\nMessage: {msg}"
            response = model.generate_content(full_prompt)
            result = response.text
            tags, tone, summary = parse_ai_response(result)
            
        except Exception as e:
            tags, tone, summary = f"Error: {str(e)}", "", ""
        
        ai_tags.append(tags)
        ai_tones.append(tone)
        ai_summaries.append(summary)
        progress.progress((i + 1) / len(messages))
    
    return ai_tags, ai_tones, ai_summaries

def analyze_with_ollama(messages, ollama_url, prompt):
    """Analyze messages using local Llama via Ollama"""
    ai_tags, ai_tones, ai_summaries = [], [], []
    progress = st.progress(0)
    
    for i, msg in enumerate(messages):
        try:
            response = requests.post(
                f"{ollama_url}/api/generate",
                json={
                    "model": "llama3",
                    "prompt": f"{prompt}\n\nMessage: {msg}",
                    "stream": False
                },
                timeout=60
            )
            result = response.json().get('response', '')
            tags, tone, summary = parse_ai_response(result)
            
        except Exception as e:
            tags, tone, summary = f"Error: {str(e)}", "", ""
        
        ai_tags.append(tags)
        ai_tones.append(tone)
        ai_summaries.append(summary)
        progress.progress((i + 1) / len(messages))
    
    return ai_tags, ai_tones, ai_summaries

def analyze_with_groq(messages, api_key, prompt):
    """Analyze messages using Llama via Groq API (fast inference)"""
    ai_tags, ai_tones, ai_summaries = [], [], []
    progress = st.progress(0)
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    for i, msg in enumerate(messages):
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json={
                    "model": "llama-3.1-70b-versatile",
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": f"Analyze this marketing message:\n\n{msg}"}
                    ],
                    "max_tokens": 150,
                    "temperature": 0.3
                },
                timeout=30
            )
            result = response.json()['choices'][0]['message']['content']
            tags, tone, summary = parse_ai_response(result)
            
        except Exception as e:
            tags, tone, summary = f"Error: {str(e)}", "", ""
        
        ai_tags.append(tags)
        ai_tones.append(tone)
        ai_summaries.append(summary)
        progress.progress((i + 1) / len(messages))
    
    return ai_tags, ai_tones, ai_summaries

# ============ MAIN APP ============
# File Upload Section
st.header("📁 Upload Your Data")

uploaded_file = st.file_uploader(
    "Upload Excel or CSV file with messages",
    type=['xlsx', 'xls', 'csv'],
    help="File should contain a column with campaign messages"
)

if uploaded_file:
    # Load data
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file, engine='openpyxl')
    
    st.success(f"✅ Loaded {len(df)} rows")
    
    # Show preview
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(10))
    
    # Select message column
    message_column = st.selectbox(
        "Select the column containing messages",
        df.columns.tolist()
    )
    
    # Show message stats
    messages_preview = df[message_column].fillna('').astype(str).tolist()
    non_empty_count = sum(1 for m in messages_preview if len(str(m).strip()) > 0 and str(m).strip().lower() != 'nan')
    st.info(f"📊 Found {non_empty_count} non-empty messages out of {len(messages_preview)} total rows")
    
    # Run Analysis Button
    if st.button("🚀 Run Analysis", type="primary"):
        messages = df[message_column].fillna('').astype(str).tolist()
        
        # Filter empty messages
        valid_indices = [i for i, m in enumerate(messages) if len(str(m).strip()) > 0 and str(m).strip().lower() != 'nan']
        valid_messages = [str(messages[i]).strip() for i in valid_indices]
        
        if len(valid_messages) < 2:
            st.error(f"❌ Need at least 2 non-empty messages. Found only {len(valid_messages)}.")
            st.warning("💡 Check if you selected the correct column.")
        else:
            st.info(f"🔍 Analyzing {len(valid_messages)} messages...")
            
            # Run ML Analysis
            with st.spinner("Running ML Analysis..."):
                ml_results = run_ml_analysis(valid_messages, n_clusters, n_topics)
            
            # Initialize result columns
            df['ML_Cluster'] = None
            df['ML_Topic'] = None
            df['ML_Semantic_Tags'] = None
            
            for idx, orig_idx in enumerate(valid_indices):
                df.loc[orig_idx, 'ML_Cluster'] = ml_results['cluster_labels'][idx]
                df.loc[orig_idx, 'ML_Topic'] = ml_results['topic_labels'][idx]
                df.loc[orig_idx, 'ML_Semantic_Tags'] = ml_results['semantic_tags'][idx]
            
            # Run AI Analysis if configured
            if ai_provider != "None (ML Only)":
                with st.spinner(f"Running {ai_provider} Analysis..."):
                    if ai_provider == "OpenAI" and api_key:
                        ai_tags, ai_tones, ai_summaries = analyze_with_openai(valid_messages, api_key, custom_prompt)
                    elif ai_provider == "Google Gemini" and api_key:
                        ai_tags, ai_tones, ai_summaries = analyze_with_gemini(valid_messages, api_key, custom_prompt)
                    elif ai_provider == "Llama (Ollama)" and llama_url:
                        ai_tags, ai_tones, ai_summaries = analyze_with_ollama(valid_messages, llama_url, custom_prompt)
                    elif ai_provider == "Llama (Groq)" and api_key:
                        ai_tags, ai_tones, ai_summaries = analyze_with_groq(valid_messages, api_key, custom_prompt)
                    else:
                        st.warning("⚠️ Please provide API key or URL for AI analysis")
                        ai_tags = ai_tones = ai_summaries = None
                
                if ai_tags:
                    df['AI_Content_Tags'] = None
                    df['AI_Tone_Tags'] = None
                    df['AI_Summary'] = None
                    
                    for idx, orig_idx in enumerate(valid_indices):
                        df.loc[orig_idx, 'AI_Content_Tags'] = ai_tags[idx]
                        df.loc[orig_idx, 'AI_Tone_Tags'] = ai_tones[idx]
                        df.loc[orig_idx, 'AI_Summary'] = ai_summaries[idx]
            
            # Display Results
            st.header("📊 Analysis Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🎯 Cluster Analysis")
                for cluster_id, keywords in ml_results['cluster_keywords'].items():
                    count = sum(ml_results['cluster_labels'] == cluster_id)
                    st.write(f"**Cluster {cluster_id}** ({count} messages)")
                    st.write(f"Keywords: {', '.join(keywords)}")
            
            with col2:
                st.subheader("📚 Topic Analysis")
                for topic_id, keywords in ml_results['topic_keywords'].items():
                    count = sum(ml_results['topic_labels'] == topic_id)
                    st.write(f"**Topic {topic_id}** ({count} messages)")
                    st.write(f"Keywords: {', '.join(keywords)}")
            
            # Show tagged data
            st.subheader("🏷️ Tagged Messages")
            st.dataframe(df)
            
            # Download button
            st.subheader("💾 Download Results")
            
            output = BytesIO()
            df.to_excel(output, index=False, engine='openpyxl')
            output.seek(0)
            
            st.download_button(
                label="📥 Download Tagged Excel",
                data=output,
                file_name="tagged_messages.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            
            st.success("✅ Analysis Complete!")

else:
    st.info("👆 Upload an Excel or CSV file to get started")
    
    st.subheader("📝 Expected File Format")
    sample_df = pd.DataFrame({
        'Message': [
            'Get 50% off on all products! Limited time offer.',
            'Welcome to our platform! Here\'s how to get started.',
            'New feature launched: Advanced analytics dashboard.'
        ],
        'Campaign Type': ['Promotional', 'Onboarding', 'Product Update'],
        'Target Project': ['Project A', 'Project B', 'Project A']
    })
    st.dataframe(sample_df)
    
    # Show current prompt
    st.subheader("🤖 Current AI Prompt")
    with st.expander("View Full Prompt", expanded=False):
        st.code(DEFAULT_PROMPT, language="text")
    st.caption("You can customize this prompt in the sidebar under 'AI Prompt'")
    
    # Show available tags
    st.subheader("🏷️ Available Tags Reference")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Content Tags:**
        - Promotional, Product_Launch, Product_Update
        - Educational, Onboarding, Re-engagement
        - Transactional, Reminder, Event
        - Newsletter, Survey_Feedback, Referral
        - Loyalty_Rewards, Seasonal, Announcement, Support
        - B2B, B2C, Premium_Users, New_Users, Existing_Users
        """)
    with col2:
        st.markdown("""
        **Tone Tags:**
        - Urgent, Professional, Friendly
        - Aspirational, Informative, Empathetic
        - Exclusive, Playful, Direct
        - Persuasive, Reassuring, Exciting
        - FOMO_Driven, Grateful
        """)