# 🏥 Medical FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) based chatbot that answers medical questions using a knowledge base of medical FAQs. Built with Streamlit, OpenAI GPT, FAISS, and Sentence Transformers.

## 🚀 Features

- **RAG Pipeline**: Combines document retrieval with LLM generation
- **Vector Search**: Uses FAISS for fast similarity search
- **Medical Knowledge Base**: Processes medical FAQ datasets
- **Interactive UI**: Clean Streamlit interface for easy interaction
- **Document Sources**: Shows which documents were used for each answer
- **Extensible**: Easy to add new medical FAQ datasets

## 🛠️ Technical Architecture

### RAG Pipeline Components:
1. **Document Processing**: Loads and preprocesses medical FAQ data
2. **Embedding Generation**: Uses Sentence Transformers to create vector embeddings
3. **Vector Database**: FAISS index for efficient similarity search
4. **Retrieval**: Finds most relevant FAQ entries for user queries
5. **Generation**: OpenAI GPT generates contextualized answers

### Technology Stack:
- **Frontend**: Streamlit
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Vector DB**: FAISS (Facebook AI Similarity Search)
- **LLM**: OpenAI GPT-3.5-turbo
- **Data Processing**: Pandas, NumPy

## 📦 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- OpenAI API key (get from: https://platform.openai.com/api-keys)

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/medical-rag-chatbot.git
cd medical-rag-chatbot
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run main.py
```

## 💻 Usage

### Starting the Chatbot
1. Open your browser and navigate to the local Streamlit URL (typically `http://localhost:8501`)
2. Enter your OpenAI API key in the sidebar
3. Upload your medical FAQ dataset (CSV/JSON) or use the sample data
4. Click "Setup Knowledge Base" to initialize the RAG system
5. Start asking medical questions!

### Sample Queries
- "What are the early symptoms of diabetes?"
- "Can children take paracetamol?"
- "What foods are good for heart health?"
- "How much water should I drink daily?"
- "What are the symptoms of high blood pressure?"

### Data Format
Your CSV file should have at minimum these columns:
- `question`: The medical question
- `answer`: The corresponding answer

Example CSV format:
```csv
question,answer
"What are the symptoms of diabetes?","Early symptoms include frequent urination, excessive thirst..."
"Is paracetamol safe for children?","Yes, but only in age-appropriate doses..."
```

## 🏗️ Design Choices & Implementation Details

### 1. Embedding Model Selection
- **Chosen**: `all-MiniLM-L6-v2`
- **Rationale**: Lightweight, fast, good performance for semantic similarity
- **Alternative**: Could use `all-mpnet-base-v2` for better accuracy but slower speed

### 2. Vector Database
- **Chosen**: FAISS with Inner Product similarity
- **Rationale**: Fast, memory-efficient, no external dependencies
- **Alternative**: ChromaDB, Pinecone, or Weaviate for production systems

### 3. Retrieval Strategy
- **Top-K Retrieval**: Default k=3 documents
- **Similarity Metric**: Cosine similarity via normalized embeddings
- **Context Window**: Combines question and answer in documents for better matching

### 4. Prompt Engineering
- System prompt emphasizes medical accuracy and professional tone
- Includes safety guidelines (recommend consulting professionals)
- Context is clearly structured with numbered references

### 5. Error Handling
- Graceful degradation if API fails
- Input validation for file uploads
- Logging for debugging and monitoring

## 📊 Performance Considerations

### Scalability
- **Current**: Handles ~100-1000 FAQ entries efficiently
- **Scaling**: For larger datasets (10k+ entries), consider:
  - Chunking strategies for long documents
  - Hierarchical retrieval
  - GPU acceleration for embeddings

### Response Time
- **Embedding**: ~50ms for query encoding
- **Retrieval**: ~10ms for FAISS search
- **Generation**: ~2-5s for OpenAI API call
- **Total**: ~3-6s per query

## 🧪 Testing

### Manual Test Cases
1. **Direct FAQ Match**: Ask exact questions from the dataset
2. **Semantic Similarity**: Rephrase questions using different words
3. **Multi-topic Queries**: Questions spanning multiple medical areas
4. **Edge Cases**: Very short queries, medical jargon, typos

### Example Test Results
- ✅ "Diabetes symptoms" correctly retrieves diabetes FAQ
- ✅ "Heart healthy diet" finds nutrition-related entries
- ✅ "Kid medicine safety" matches pediatric medication info

## 🔮 Future Improvements

### Short-term Enhancements
- [ ] Conversation memory for follow-up questions
- [ ] Confidence scores for answers
- [ ] Export chat history functionality
- [ ] Better error messages and user guidance

### Long-term Features
- [ ] Multi-lingual support
- [ ] Integration with medical databases (PubMed, WHO)
- [ ] Fine-tuned medical embedding models
- [ ] Answer validation against medical guidelines
- [ ] User feedback collection and model improvement

## ⚠️ Limitations & Disclaimers

### Technical Limitations
- Depends on quality of input FAQ dataset
- Limited by OpenAI API rate limits and costs
- No real-time learning from interactions
- Context window limitations for very long documents

### Medical Disclaimers
- **Not a replacement for professional medical advice**
- Information is for educational purposes only
- Always consult healthcare professionals for serious concerns
- Responses based solely on provided FAQ dataset

## 📝 Code Quality & Structure

### Project Structure
```
medical-rag-chatbot/
├── main.py                 # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── sample_medical_faqs.csv # Sample dataset (generated)
└── .gitignore             # Git ignore file
```

### Code Quality Features
- **Type Hints**: Full type annotations for better maintainability
- **Error Handling**: Comprehensive try-catch blocks
- **Logging**: Structured logging for debugging
- **Documentation**: Detailed docstrings and comments
- **Modularity**: Separate methods for each RAG component

### Design Patterns
- **Class-based Architecture**: `MedicalRAGChatbot` encapsulates all functionality
- **Separation of Concerns**: UI logic separate from RAG logic
- **Configuration Management**: API keys and settings handled cleanly
- **State Management**: Proper Streamlit session state usage

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI for GPT API
- Hugging Face for Sentence Transformers
- Facebook AI for FAISS
- Streamlit team for the amazing framework

## 📞 Support

For issues and questions:
1. Check the GitHub Issues page
2. Review the troubleshooting section below
3. Create a new issue with detailed information

### Troubleshooting

**Issue**: "OpenAI API Error"
- **Solution**: Verify API key is correct and has available credits

**Issue**: "FAISS Installation Error"
- **Solution**: Try `pip install faiss-cpu --no-cache-dir`

**Issue**: "Memory Error with Large Dataset"
- **Solution**: Process data in chunks or use a smaller embedding model

---

*Built with ❤️ for better healthcare information accessibility*