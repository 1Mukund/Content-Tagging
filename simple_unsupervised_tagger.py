import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from collections import Counter

def unsupervised_content_tagging(messages, n_clusters=5, n_topics=5):
    """
    Simple unsupervised content tagging using clustering and topic modeling
    
    Args:
        messages: List of message texts
        n_clusters: Number of clusters for K-means
        n_topics: Number of topics for LDA
    
    Returns:
        Dictionary with cluster labels, topic labels, and auto-generated tags
    """
    
    print(f"🔍 Analyzing {len(messages)} messages...")
    
    # 1. Text Vectorization
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    X = vectorizer.fit_transform(messages)
    feature_names = vectorizer.get_feature_names_out()
    
    print(f"✅ Created {X.shape[1]} text features")
    
    # 2. K-Means Clustering
    print(f"\n🎯 Running K-Means clustering ({n_clusters} clusters)...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    # Analyze clusters
    print("📊 Cluster Analysis:")
    cluster_counts = Counter(cluster_labels)
    for cluster_id, count in sorted(cluster_counts.items()):
        print(f"  Cluster {cluster_id}: {count} messages")
        
        # Show top terms for each cluster
        center = kmeans.cluster_centers_[cluster_id]
        top_indices = center.argsort()[-5:][::-1]
        top_terms = [feature_names[idx] for idx in top_indices]
        print(f"    Top terms: {', '.join(top_terms)}")
    
    # 3. Topic Modeling (LDA)
    print(f"\n📚 Running Topic Modeling ({n_topics} topics)...")
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=100
    )
    
    topic_distributions = lda.fit_transform(X)
    topic_labels = np.argmax(topic_distributions, axis=1)
    
    # Analyze topics
    print("📊 Topic Analysis:")
    for topic_idx in range(n_topics):
        top_indices = lda.components_[topic_idx].argsort()[-5:][::-1]
        top_terms = [feature_names[idx] for idx in top_indices]
        topic_count = sum(topic_labels == topic_idx)
        print(f"  Topic {topic_idx} ({topic_count} messages): {', '.join(top_terms)}")
    
    # 4. Generate Semantic Tags
    print(f"\n🏷️  Generating semantic tags...")
    
    # Define keyword-based tag mapping
    tag_keywords = {
        'Promotional': ['sale', 'discount', 'offer', 'deal', 'save', 'percent', '%'],
        'Product_Launch': ['new', 'launch', 'introducing', 'announce', 'release'],
        'Educational': ['learn', 'tip', 'guide', 'how', 'tutorial', 'help'],
        'Urgent': ['urgent', 'hurry', 'limited', 'expires', 'deadline', 'act now'],
        'Exclusive': ['exclusive', 'vip', 'member', 'special', 'select'],
        'Appreciation': ['thank', 'thanks', 'appreciate', 'grateful'],
        'Onboarding': ['welcome', 'getting started', 'first', 'begin'],
        'Update': ['update', 'change', 'improve', 'enhance', 'upgrade']
    }
    
    semantic_tags = []
    for message in messages:
        message_lower = message.lower()
        found_tags = []
        
        for tag, keywords in tag_keywords.items():
            if any(keyword in message_lower for keyword in keywords):
                found_tags.append(tag)
        
        if not found_tags:
            found_tags = ['General']
        
        semantic_tags.append(', '.join(found_tags))
    
    # 5. Create combined auto-tags
    auto_tags = []
    for i in range(len(messages)):
        cluster = cluster_labels[i]
        topic = topic_labels[i]
        semantic = semantic_tags[i]
        
        # Create descriptive tag
        auto_tag = f"Cluster_{cluster}_Topic_{topic}_{semantic}"
        auto_tags.append(auto_tag)
    
    results = {
        'cluster_labels': cluster_labels,
        'topic_labels': topic_labels,
        'semantic_tags': semantic_tags,
        'auto_tags': auto_tags,
        'cluster_counts': dict(cluster_counts),
        'models': {
            'kmeans': kmeans,
            'lda': lda,
            'vectorizer': vectorizer
        }
    }
    
    return results

# Example usage function
def analyze_campaign_messages(file_path, message_column='Message'):
    """
    Load data and run unsupervised content tagging
    """
    try:
        # Load data
        df = pd.read_excel(file_path, engine='openpyxl')
        messages = df[message_column].fillna('').astype(str).tolist()
        
        print(f"📁 Loaded {len(messages)} messages from {file_path}")
        
        # Run analysis
        results = unsupervised_content_tagging(messages)
        
        # Add results to dataframe
        df['cluster_label'] = results['cluster_labels']
        df['topic_label'] = results['topic_labels']
        df['semantic_tags'] = results['semantic_tags']
        df['auto_generated_tags'] = results['auto_tags']
        
        # Save results
        output_file = 'unsupervised_tagged_messages.xlsx'
        df.to_excel(output_file, index=False, engine='openpyxl')
        
        print(f"\n✅ Results saved to {output_file}")
        print(f"📊 Summary:")
        print(f"  - {len(set(results['cluster_labels']))} clusters discovered")
        print(f"  - {len(set(results['topic_labels']))} topics discovered")
        print(f"  - {len(set(results['semantic_tags']))} unique semantic tag combinations")
        
        return df, results
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None, None

if __name__ == "__main__":
    # Test with sample data if no file provided
    sample_messages = [
        "Get 50% off on all products! Limited time offer.",
        "Welcome to our platform! Here's how to get started.",
        "New feature launched: Advanced analytics dashboard.",
        "Thank you for being a loyal customer.",
        "Urgent: Your account expires in 24 hours.",
        "Learn how to maximize your productivity with our tips.",
        "Exclusive offer for VIP members only.",
        "Update: We've improved our mobile app performance."
    ]
    
    print("🧪 Testing with sample messages...")
    results = unsupervised_content_tagging(sample_messages, n_clusters=3, n_topics=3)
    
    print(f"\n📋 Sample Results:")
    for i, msg in enumerate(sample_messages):
        print(f"  Message: '{msg[:50]}...'")
        print(f"  Tags: {results['auto_tags'][i]}")
        print()