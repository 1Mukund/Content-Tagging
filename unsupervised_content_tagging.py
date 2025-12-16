import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import seaborn as sns

class UnsupervisedContentTagger:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        self.models = {}
        self.feature_names = None
        
    def load_data(self, file_path, text_column='Message'):
        """Load data from Excel file"""
        self.df = pd.read_excel(file_path, engine='openpyxl')
        self.text_column = text_column
        
        # Clean text data
        self.df[text_column] = self.df[text_column].fillna('').astype(str)
        self.texts = self.df[text_column].tolist()
        
        # Vectorize text
        self.X = self.vectorizer.fit_transform(self.texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"✅ Loaded {len(self.texts)} messages")
        print(f"✅ Created {self.X.shape[1]} features")
        
    def cluster_analysis(self, n_clusters=5, method='kmeans'):
        """Perform clustering to discover content groups"""
        print(f"\n🔍 Running {method} clustering with {n_clusters} clusters...")
        
        if method == 'kmeans':
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = model.fit_predict(self.X)
            self.models['kmeans'] = model
            
        elif method == 'dbscan':
            model = DBSCAN(eps=0.5, min_samples=3)
            labels = model.fit_predict(self.X.toarray())
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            self.models['dbscan'] = model
            
        # Add cluster labels to dataframe
        self.df[f'{method}_cluster'] = labels
        
        # Analyze clusters
        self._analyze_clusters(labels, method, n_clusters)
        
        return labels
    
    def topic_modeling(self, n_topics=5, method='lda'):
        """Discover topics using LDA or NMF"""
        print(f"\n📚 Running {method.upper()} topic modeling with {n_topics} topics...")
        
        if method == 'lda':
            model = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=100
            )
        elif method == 'nmf':
            model = NMF(
                n_components=n_topics,
                random_state=42,
                max_iter=200
            )
            
        # Fit model
        topic_distributions = model.fit_transform(self.X)
        self.models[method] = model
        
        # Get dominant topic for each document
        dominant_topics = np.argmax(topic_distributions, axis=1)
        self.df[f'{method}_topic'] = dominant_topics
        
        # Analyze topics
        self._analyze_topics(model, method, n_topics)
        
        return topic_distributions, dominant_topics
    
    def _analyze_clusters(self, labels, method, n_clusters):
        """Analyze and display cluster characteristics"""
        print(f"\n📊 {method.upper()} Cluster Analysis:")
        print(f"Number of clusters found: {n_clusters}")
        
        # Cluster sizes
        cluster_counts = Counter(labels)
        for cluster_id, count in sorted(cluster_counts.items()):
            if cluster_id == -1:
                print(f"  Noise points: {count}")
            else:
                print(f"  Cluster {cluster_id}: {count} messages")
        
        # Top terms for each cluster
        if method == 'kmeans':
            centers = self.models[method].cluster_centers_
            for i in range(n_clusters):
                top_indices = centers[i].argsort()[-10:][::-1]
                top_terms = [self.feature_names[idx] for idx in top_indices]
                print(f"\n  Cluster {i} top terms: {', '.join(top_terms)}")
    
    def _analyze_topics(self, model, method, n_topics):
        """Analyze and display topic characteristics"""
        print(f"\n📊 {method.upper()} Topic Analysis:")
        
        for topic_idx in range(n_topics):
            if method == 'lda':
                top_indices = model.components_[topic_idx].argsort()[-10:][::-1]
            else:  # nmf
                top_indices = model.components_[topic_idx].argsort()[-10:][::-1]
                
            top_terms = [self.feature_names[idx] for idx in top_indices]
            print(f"\n  Topic {topic_idx}: {', '.join(top_terms)}")
    
    def auto_generate_tags(self, method='combined'):
        """Automatically generate content tags based on discovered patterns"""
        print(f"\n🏷️  Auto-generating tags using {method} approach...")
        
        if method == 'combined':
            # Use both clustering and topic modeling
            if 'kmeans' in self.df.columns and 'lda_topic' in self.df.columns:
                # Create combined tags
                tags = []
                for _, row in self.df.iterrows():
                    cluster = row['kmeans_cluster']
                    topic = row['lda_topic']
                    tag = f"C{cluster}_T{topic}"
                    tags.append(tag)
                
                self.df['auto_tags'] = tags
                
        # Generate semantic tags based on top terms
        self._generate_semantic_tags()
        
        return self.df['auto_tags'].tolist()
    
    def _generate_semantic_tags(self):
        """Generate human-readable semantic tags"""
        semantic_tags = []
        
        # Define tag mapping based on common marketing terms
        tag_mapping = {
            'sale': 'Promotional',
            'discount': 'Promotional', 
            'offer': 'Promotional',
            'new': 'Product Launch',
            'launch': 'Product Launch',
            'update': 'Product Update',
            'feature': 'Feature Highlight',
            'thank': 'Appreciation',
            'welcome': 'Onboarding',
            'urgent': 'Urgent',
            'limited': 'Scarcity',
            'exclusive': 'Exclusive',
            'free': 'Free Offer',
            'learn': 'Educational',
            'tip': 'Educational'
        }
        
        for text in self.texts:
            text_lower = text.lower()
            found_tags = []
            
            for keyword, tag in tag_mapping.items():
                if keyword in text_lower:
                    found_tags.append(tag)
            
            if not found_tags:
                found_tags = ['General']
                
            semantic_tags.append(', '.join(set(found_tags)))
        
        self.df['semantic_tags'] = semantic_tags
    
    def visualize_results(self):
        """Create visualizations of the discovered patterns"""
        print("\n📈 Creating visualizations...")
        
        # 1. Cluster distribution
        if 'kmeans_cluster' in self.df.columns:
            plt.figure(figsize=(12, 4))
            
            plt.subplot(1, 2, 1)
            cluster_counts = self.df['kmeans_cluster'].value_counts().sort_index()
            plt.bar(cluster_counts.index, cluster_counts.values)
            plt.title('Cluster Distribution')
            plt.xlabel('Cluster ID')
            plt.ylabel('Number of Messages')
            
            # 2. Topic distribution
            if 'lda_topic' in self.df.columns:
                plt.subplot(1, 2, 2)
                topic_counts = self.df['lda_topic'].value_counts().sort_index()
                plt.bar(topic_counts.index, topic_counts.values)
                plt.title('Topic Distribution')
                plt.xlabel('Topic ID')
                plt.ylabel('Number of Messages')
            
            plt.tight_layout()
            plt.savefig('content_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def export_results(self, output_file='unsupervised_tags.xlsx'):
        """Export results to Excel file"""
        # Select relevant columns
        output_columns = [self.text_column]
        
        # Add available analysis columns
        analysis_columns = ['kmeans_cluster', 'lda_topic', 'auto_tags', 'semantic_tags']
        for col in analysis_columns:
            if col in self.df.columns:
                output_columns.append(col)
        
        # Add original columns if they exist
        original_columns = ['Campaign Type', 'Target Project']
        for col in original_columns:
            if col in self.df.columns:
                output_columns.append(col)
        
        result_df = self.df[output_columns].copy()
        result_df.to_excel(output_file, index=False, engine='openpyxl')
        
        print(f"✅ Results exported to {output_file}")
        return result_df

# === USAGE EXAMPLE ===
def run_unsupervised_analysis(file_path, text_column='Message'):
    """Complete unsupervised content tagging pipeline"""
    
    # Initialize tagger
    tagger = UnsupervisedContentTagger()
    
    # Load data
    tagger.load_data(file_path, text_column)
    
    # Run different analyses
    print("\n" + "="*50)
    print("🤖 UNSUPERVISED CONTENT TAGGING ANALYSIS")
    print("="*50)
    
    # 1. Clustering analysis
    tagger.cluster_analysis(n_clusters=5, method='kmeans')
    tagger.cluster_analysis(n_clusters=5, method='dbscan')
    
    # 2. Topic modeling
    tagger.topic_modeling(n_topics=5, method='lda')
    tagger.topic_modeling(n_topics=5, method='nmf')
    
    # 3. Auto-generate tags
    tagger.auto_generate_tags(method='combined')
    
    # 4. Visualize results
    tagger.visualize_results()
    
    # 5. Export results
    result_df = tagger.export_results()
    
    return tagger, result_df

if __name__ == "__main__":
    # Example usage - replace with your file path
    try:
        tagger, results = run_unsupervised_analysis("raw_data.xlsx", "Message")
        print("\n🎉 Unsupervised content tagging completed successfully!")
        
    except FileNotFoundError:
        print("❌ Please provide the correct path to your data file")
        print("💡 Update the file path in the run_unsupervised_analysis() call")