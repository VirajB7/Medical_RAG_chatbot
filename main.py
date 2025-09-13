import os
import pandas as pd
import numpy as np
import streamlit as st
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss
import json
from typing import List, Dict, Tuple
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalRAGChatbot:
    def __init__(self, openai_api_key: str, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the Medical RAG Chatbot
        
        Args:
            openai_api_key: OpenAI API key
            model_name: Sentence transformer model name
        """
        self.openai_api_key = openai_api_key
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        # Initialize sentence transformer for embeddings
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize FAISS index
        self.index = None
        self.documents = []
        self.metadata = []
        
        logger.info(f"Initialized RAG Chatbot with embedding dimension: {self.embedding_dim}")
    
    def load_medical_data(self, file_path: str) -> pd.DataFrame:
        """
        Load medical FAQ data from CSV or JSON file
        
        Args:
            file_path: Path to the data file
            
        Returns:
            pandas.DataFrame: Loaded data
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.json'):
                df = pd.read_json(file_path)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
            
            logger.info(f"Loaded {len(df)} records from {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_documents(self, df: pd.DataFrame, question_col: str = "question", answer_col: str = "answer") -> List[str]:
        """
        Preprocess documents for embedding
        
        Args:
            df: DataFrame containing FAQ data
            question_col: Column name for questions
            answer_col: Column name for answers
            
        Returns:
            List[str]: Preprocessed documents
        """
        documents = []
        metadata = []
        
        for idx, row in df.iterrows():
            # Combine question and answer for better context
            document = f"Question: {row[question_col]}\nAnswer: {row[answer_col]}"
            documents.append(document)
            
            # Store metadata
            metadata.append({
                'index': idx,
                'question': row[question_col],
                'answer': row[answer_col]
            })
        
        self.documents = documents
        self.metadata = metadata
        
        logger.info(f"Preprocessed {len(documents)} documents")
        return documents
    
    def create_embeddings(self, documents: List[str]) -> np.ndarray:
        """
        Create embeddings for documents using sentence transformer
        
        Args:
            documents: List of documents to embed
            
        Returns:
            np.ndarray: Document embeddings
        """
        logger.info("Creating embeddings...")
        embeddings = self.embedding_model.encode(documents, convert_to_numpy=True)
        logger.info(f"Created embeddings with shape: {embeddings.shape}")
        return embeddings
    
    def build_index(self, embeddings: np.ndarray):
        """
        Build FAISS index for similarity search
        
        Args:
            embeddings: Document embeddings
        """
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def retrieve_relevant_documents(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve relevant documents for a given query
        
        Args:
            query: User query
            top_k: Number of top documents to retrieve
            
        Returns:
            List[Dict]: Retrieved documents with metadata
        """
        if self.index is None:
            raise ValueError("Index not built. Call setup_knowledge_base first.")
        
        # Encode query
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Search for similar documents
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Prepare results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result['similarity_score'] = float(score)
                result['rank'] = i + 1
                results.append(result)
        
        logger.info(f"Retrieved {len(results)} documents for query: '{query[:50]}...'")
        return results
    
    def generate_answer(self, query: str, retrieved_docs: List[Dict]) -> str:
        """
        Generate answer using OpenAI GPT based on retrieved documents
        
        Args:
            query: User query
            retrieved_docs: Retrieved relevant documents
            
        Returns:
            str: Generated answer
        """
        # Prepare context from retrieved documents
        context = "\n\n".join([
            f"Context {i+1}:\nQ: {doc['question']}\nA: {doc['answer']}"
            for i, doc in enumerate(retrieved_docs)
        ])
        
        # Create prompt
        prompt = f"""You are a helpful medical assistant chatbot. Answer the user's question based on the provided medical knowledge base context. 

Important guidelines:
- Provide accurate, helpful information based on the context
- If the context doesn't contain enough information, say so clearly
- Always recommend consulting healthcare professionals for serious concerns
- Be empathetic and professional
- Keep answers clear and concise

Context from Medical Knowledge Base:
{context}

User Question: {query}

Answer:"""

        try:
            # Generate response using OpenAI
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful medical assistant chatbot. Provide accurate information based on the given context while being empathetic and professional."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=5000,
                temperature=0.7
            )
            
            answer = response.choices[0].message.content.strip()
            logger.info("Generated answer using OpenAI GPT")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return f"I apologize, but I encountered an error while generating a response. Please try again or consult a healthcare professional for medical advice."
    
    def setup_knowledge_base(self, file_path: str, question_col: str = "question", answer_col: str = "answer"):
        """
        Complete setup of knowledge base from data file
        
        Args:
            file_path: Path to the medical FAQ data file
            question_col: Column name for questions
            answer_col: Column name for answers
        """
        logger.info("Setting up knowledge base...")
        
        # Load and preprocess data
        df = self.load_medical_data(file_path)
        documents = self.preprocess_documents(df, question_col, answer_col)
        
        # Create embeddings and build index
        embeddings = self.create_embeddings(documents)
        self.build_index(embeddings)
        
        logger.info("Knowledge base setup complete!")
    
    def chat(self, query: str, top_k: int = 3) -> Dict:
        """
        Main chat function that handles the complete RAG pipeline
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            
        Returns:
            Dict: Response containing answer and metadata
        """
        try:
            # Retrieve relevant documents
            retrieved_docs = self.retrieve_relevant_documents(query, top_k)
            
            # Generate answer
            answer = self.generate_answer(query, retrieved_docs)
            
            return {
                'answer': answer,
                'retrieved_documents': retrieved_docs,
                'query': query,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in chat function: {str(e)}")
            return {
                'answer': "I apologize, but I encountered an error. Please try again or consult a healthcare professional.",
                'retrieved_documents': [],
                'query': query,
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }

def create_sample_data():
    """Create sample medical FAQ data if not available"""
    sample_data = [
        {
            "question": "What are the early symptoms of diabetes?",
            "answer": "Early symptoms of diabetes include frequent urination, excessive thirst, unexplained weight loss, extreme hunger, blurred vision, slow-healing cuts and bruises, and frequent infections. If you experience these symptoms, consult a healthcare professional for proper diagnosis and testing."
        },
        {
            "question": "Can children take paracetamol?",
            "answer": "Yes, children can take paracetamol (acetaminophen) but only in age-appropriate doses. For children under 3 months, consult a doctor first. Always follow the dosing instructions on the package or as prescribed by a healthcare professional. Never exceed the recommended dose, and avoid giving it with other medications containing paracetamol."
        },
        {
            "question": "What foods are good for heart health?",
            "answer": "Heart-healthy foods include: fatty fish (salmon, sardines), leafy greens (spinach, kale), whole grains (oats, brown rice), berries, avocados, nuts and seeds, olive oil, and legumes. Limit processed foods, saturated fats, and excessive sodium. A Mediterranean-style diet is often recommended for heart health."
        },
        {
            "question": "How much water should I drink daily?",
            "answer": "The general recommendation is about 8 glasses (64 ounces) of water per day, but individual needs vary based on activity level, climate, and overall health. Listen to your body - thirst is a good indicator. Increase intake during exercise, hot weather, or illness."
        },
        {
            "question": "What are the symptoms of high blood pressure?",
            "answer": "High blood pressure is often called the 'silent killer' because it usually has no symptoms. When symptoms do occur, they may include headaches, dizziness, chest pain, difficulty breathing, or nosebleeds. Regular blood pressure monitoring is important for early detection."
        }
    ]
    
    df = pd.DataFrame(sample_data)
    df.to_csv('sample_medical_faqs.csv', index=False)
    return 'sample_medical_faqs.csv'

# Streamlit App
def main():
    st.set_page_config(
        page_title="Medical FAQ Chatbot",
        page_icon="🏥",
        layout="wide"
    )
    
    st.title("🏥 Medical FAQ Chatbot")
    st.markdown("*A RAG-based chatbot for medical questions*")
    
    # Sidebar for configuration
    st.sidebar.header("Configuration")
    
    # OpenAI API Key input
    api_key = st.sidebar.text_input(
        "OpenAI API Key",
        type="password",
        help="Enter your OpenAI API key"
    )
    
    if not api_key:
        st.warning("Please enter your OpenAI API key in the sidebar to continue.")
        st.info("You can get your API key from https://platform.openai.com/api-keys")
        return
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Medical FAQ Data",
        type=['csv', 'json'],
        help="Upload a CSV or JSON file with medical FAQ data"
    )
    
    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = None
    
    # Setup knowledge base
    if st.sidebar.button("Setup Knowledge Base") or st.session_state.chatbot is None:
        with st.spinner("Setting up knowledge base..."):
            try:
                # Initialize chatbot
                st.session_state.chatbot = MedicalRAGChatbot(api_key)
                
                # Use uploaded file or create sample data
                if uploaded_file is not None:
                    # Save uploaded file temporarily
                    with open("temp_data.csv", "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    data_file = "temp_data.csv"
                else:
                    # Create sample data
                    data_file = create_sample_data()
                    st.info("Using sample medical FAQ data. Upload your own file for better results.")
                
                # Setup knowledge base
                st.session_state.chatbot.setup_knowledge_base(data_file)
                st.success("Knowledge base setup complete!")
                
            except Exception as e:
                st.error(f"Error setting up knowledge base: {str(e)}")
                return
    
    # Chat interface
    if st.session_state.chatbot is not None:
        st.header("Ask a Medical Question")
        
        # Initialize chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Chat input
        query = st.text_input(
            "Enter your question:",
            placeholder="e.g., What are the symptoms of diabetes?",
            key="query_input"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            ask_button = st.button("Ask Question", type="primary")
        with col2:
            if st.button("Clear History"):
                st.session_state.chat_history = []
                st.rerun()
        
        # Process query
        if ask_button and query:
            with st.spinner("Searching knowledge base and generating answer..."):
                response = st.session_state.chatbot.chat(query)
                st.session_state.chat_history.append(response)
        
        # Display chat history
        if st.session_state.chat_history:
            st.header("Chat History")
            
            for i, response in enumerate(reversed(st.session_state.chat_history)):
                with st.expander(f"Q: {response['query'][:100]}...", expanded=(i == 0)):
                    st.markdown(f"**Question:** {response['query']}")
                    st.markdown(f"**Answer:** {response['answer']}")
                    
                    # Show retrieved documents
                    if response.get('retrieved_documents'):
                        with st.expander("📚 Source Documents"):
                            for j, doc in enumerate(response['retrieved_documents']):
                                st.markdown(f"""
                                **Source {j+1}** (Similarity: {doc['similarity_score']:.3f})
                                - **Q:** {doc['question']}
                                - **A:** {doc['answer'][:200]}...
                                """)
                    
                    st.markdown(f"*Generated at: {response['timestamp']}*")
    
    # Information section
    with st.expander("ℹ️ About this Chatbot"):
        st.markdown("""
        This RAG-based Medical FAQ Chatbot uses:
        - **Retrieval-Augmented Generation (RAG)** pipeline
        - **FAISS** for vector similarity search
        - **Sentence Transformers** for document embeddings
        - **OpenAI GPT** for answer generation
        
        **How it works:**
        1. Your question is converted to a vector embedding
        2. Similar medical FAQ entries are retrieved from the knowledge base
        3. GPT generates a comprehensive answer based on the retrieved context
        
        **Disclaimer:** This chatbot provides general medical information only. 
        Always consult healthcare professionals for serious medical concerns.
        """)

if __name__ == "__main__":
    main()