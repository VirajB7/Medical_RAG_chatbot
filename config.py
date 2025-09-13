"""
Configuration file for Medical RAG Chatbot
"""

import os
from typing import Dict, Any

class Config:
    """Configuration class for the Medical RAG Chatbot"""
    
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    OPENAI_MAX_TOKENS = int(os.getenv('OPENAI_MAX_TOKENS', '500'))
    OPENAI_TEMPERATURE = float(os.getenv('OPENAI_TEMPERATURE', '0.7'))
    
    # Embedding Configuration
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
    EMBEDDING_DEVICE = os.getenv('EMBEDDING_DEVICE', 'cpu')  # or 'cuda' for GPU
    
    # Retrieval Configuration
    DEFAULT_TOP_K = int(os.getenv('DEFAULT_TOP_K', '3'))
    MIN_SIMILARITY_THRESHOLD = float(os.getenv('MIN_SIMILARITY_THRESHOLD', '0.1'))
    
    # Data Configuration
    DEFAULT_DATA_FILE = os.getenv('DEFAULT_DATA_FILE', 'sample_medical_faqs.csv')
    QUESTION_COLUMN = os.getenv('QUESTION_COLUMN', 'question')
    ANSWER_COLUMN = os.getenv('ANSWER_COLUMN', 'answer')
    
    # Streamlit Configuration
    STREAMLIT_PORT = int(os.getenv('STREAMLIT_PORT', '8501'))
    STREAMLIT_HOST = os.getenv('STREAMLIT_HOST', 'localhost')
    
    # Logging Configuration
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'medical_chatbot.log')
    
    # Cache Configuration
    ENABLE_CACHE = os.getenv('ENABLE_CACHE', 'True').lower() == 'true'
    CACHE_TTL_SECONDS = int(os.getenv('CACHE_TTL_SECONDS', '3600'))  # 1 hour
    
    @classmethod
    def get_openai_config(cls) -> Dict[str, Any]:
        """Get OpenAI configuration as dictionary"""
        return {
            'api_key': cls.OPENAI_API_KEY,
            'model': cls.OPENAI_MODEL,
            'max_tokens': cls.OPENAI_MAX_TOKENS,
            'temperature': cls.OPENAI_TEMPERATURE
        }
    
    @classmethod
    def get_embedding_config(cls) -> Dict[str, Any]:
        """Get embedding configuration as dictionary"""
        return {
            'model_name': cls.EMBEDDING_MODEL,
            'device': cls.EMBEDDING_DEVICE
        }
    
    @classmethod
    def get_retrieval_config(cls) -> Dict[str, Any]:
        """Get retrieval configuration as dictionary"""
        return {
            'top_k': cls.DEFAULT_TOP_K,
            'min_similarity': cls.MIN_SIMILARITY_THRESHOLD
        }
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate essential configuration"""
        if not cls.OPENAI_API_KEY:
            print("❌ OPENAI_API_KEY is required")
            return False
        
        if cls.DEFAULT_TOP_K <= 0:
            print("❌ DEFAULT_TOP_K must be positive")
            return False
        
        if not 0 <= cls.OPENAI_TEMPERATURE <= 2:
            print("❌ OPENAI_TEMPERATURE must be between 0 and 2")
            return False
        
        return True
    
    @classmethod
    def print_config(cls):
        """Print current configuration (hiding sensitive data)"""
        print("🔧 Current Configuration:")
        print(f"   OpenAI Model: {cls.OPENAI_MODEL}")
        print(f"   Embedding Model: {cls.EMBEDDING_MODEL}")
        print(f"   Top-K Retrieval: {cls.DEFAULT_TOP_K}")
        print(f"   Temperature: {cls.OPENAI_TEMPERATURE}")
        print(f"   API Key: {'✅ Set' if cls.OPENAI_API_KEY else '❌ Missing'}")

# Environment-specific configurations
class DevelopmentConfig(Config):
    """Development environment configuration"""
    LOG_LEVEL = 'DEBUG'
    ENABLE_CACHE = False

class ProductionConfig(Config):
    """Production environment configuration"""
    LOG_LEVEL = 'WARNING'
    ENABLE_CACHE = True
    OPENAI_TEMPERATURE = 0.5  # More deterministic responses

class TestingConfig(Config):
    """Testing environment configuration"""
    LOG_LEVEL = 'ERROR'
    OPENAI_MODEL = 'gpt-3.5-turbo'  # Use cheaper model for testing
    DEFAULT_TOP_K = 2  # Faster for testing

# Configuration factory
def get_config():
    """Get configuration based on environment"""
    env = os.getenv('ENVIRONMENT', 'development').lower()
    
    if env == 'production':
        return ProductionConfig()
    elif env == 'testing':
        return TestingConfig()
    else:
        return DevelopmentConfig()

# System prompts
SYSTEM_PROMPTS = {
    'default': """You are a helpful medical assistant chatbot. Answer the user's question based on the provided medical knowledge base context. 

Important guidelines:
- Provide accurate, helpful information based on the context
- If the context doesn't contain enough information, say so clearly
- Always recommend consulting healthcare professionals for serious concerns
- Be empathetic and professional
- Keep answers clear and concise
- Never provide specific medical diagnoses or treatment recommendations
- Always remind users that this is general information only""",
    
    'pediatric': """You are a helpful pediatric medical assistant. When answering questions about children's health, always emphasize age-appropriate information and the importance of consulting pediatricians.""",
    
    'emergency': """You are a medical assistant for emergency situations. Always prioritize directing users to emergency services for serious symptoms while providing helpful general information."""
}

# Sample medical categories for enhanced retrieval
MEDICAL_CATEGORIES = [
    'symptoms',
    'treatment',
    'medication',
    'prevention',
    'nutrition',
    'pediatric',
    'emergency',
    'chronic_conditions',
    'mental_health',
    'general_health'
]