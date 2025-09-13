#!/usr/bin/env python3
"""
Command Line Interface for Medical RAG Chatbot
Run with: python cli_chatbot.py
"""

import os
import argparse
import json
from main import MedicalRAGChatbot, create_sample_data

def print_banner():
    """Print application banner"""
    banner = """
    ╔══════════════════════════════════════════╗
    ║        🏥 Medical FAQ Chatbot CLI        ║
    ║     Retrieval-Augmented Generation       ║
    ╚══════════════════════════════════════════╝
    """
    print(banner)

def get_api_key():
    """Get OpenAI API key from environment or user input"""
    api_key = os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        print("OpenAI API key not found in environment variables.")
        api_key = input("Please enter your OpenAI API key: ").strip()
        
        if not api_key:
            print("❌ API key is required to continue.")
            exit(1)
    
    return api_key

def setup_chatbot(data_file=None):
    """Setup the chatbot with knowledge base"""
    print("\n🔧 Setting up Medical RAG Chatbot...")
    
    # Get API key
    api_key = get_api_key()
    
    try:
        # Initialize chatbot
        print("📚 Initializing chatbot...")
        chatbot = MedicalRAGChatbot(api_key)
        
        # Setup data file
        if not data_file or not os.path.exists(data_file):
            print("📝 No data file provided or file not found.")
            print("🔧 Creating sample medical FAQ data...")
            data_file = create_sample_data()
            print(f"✅ Sample data created: {data_file}")
        
        # Setup knowledge base
        print(f"🔍 Loading data from: {data_file}")
        chatbot.setup_knowledge_base(data_file)
        print("✅ Knowledge base setup complete!\n")
        
        return chatbot
        
    except Exception as e:
        print(f"❌ Error setting up chatbot: {str(e)}")
        exit(1)

def interactive_chat(chatbot):
    """Start interactive chat session"""
    print("💬 Starting interactive chat session...")
    print("Type 'quit', 'exit', or 'bye' to end the session.")
    print("Type 'help' for available commands.\n")
    
    chat_history = []
    
    while True:
        try:
            # Get user input
            query = input("\n🤔 Your question: ").strip()
            
            # Handle commands
            if query.lower() in ['quit', 'exit', 'bye']:
                print("\n👋 Thank you for using Medical FAQ Chatbot!")
                break
                
            elif query.lower() == 'help':
                print_help()
                continue
                
            elif query.lower() == 'history':
                show_history(chat_history)
                continue
                
            elif query.lower() == 'clear':
                chat_history.clear()
                print("✅ Chat history cleared.")
                continue
                
            elif not query:
                print("❌ Please enter a question.")
                continue
            
            # Process query
            print("\n🔍 Searching knowledge base...")
            response = chatbot.chat(query)
            
            # Display response
            print(f"\n🤖 **Answer:**")
            print(f"{response['answer']}\n")
            
            # Show sources (optional)
            if response.get('retrieved_documents'):
                show_sources = input("📚 Show source documents? (y/n): ").lower().strip()
                if show_sources in ['y', 'yes']:
                    print("\n📖 **Source Documents:**")
                    for i, doc in enumerate(response['retrieved_documents']):
                        print(f"\n{i+1}. Similarity: {doc['similarity_score']:.3f}")
                        print(f"   Q: {doc['question']}")
                        print(f"   A: {doc['answer'][:150]}...")
            
            # Add to history
            chat_history.append(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

def print_help():
    """Print help information"""
    help_text = """
    🆘 **Available Commands:**
    
    📝 Chat Commands:
    • Just type your medical question naturally
    • Examples: "What are symptoms of diabetes?"
              "Can children take paracetamol?"
    
    🎮 System Commands:
    • help     - Show this help message
    • history  - Show chat history
    • clear    - Clear chat history
    • quit/exit/bye - End session
    
    ⚠️  **Medical Disclaimer:**
    This chatbot provides general medical information only.
    Always consult healthcare professionals for serious concerns.
    """
    print(help_text)

def show_history(chat_history):
    """Show chat history"""
    if not chat_history:
        print("📝 No chat history available.")
        return
    
    print(f"\n📜 **Chat History** ({len(chat_history)} entries):")
    print("=" * 50)
    
    for i, entry in enumerate(chat_history, 1):
        print(f"\n{i}. Q: {entry['query']}")
        print(f"   A: {entry['answer'][:100]}...")
        print(f"   Time: {entry['timestamp']}")

def batch_process(chatbot, questions_file, output_file=None):
    """Process questions from a file in batch mode"""
    print(f"\n📦 Processing questions from: {questions_file}")
    
    try:
        # Read questions
        with open(questions_file, 'r') as f:
            if questions_file.endswith('.json'):
                data = json.load(f)
                questions = data if isinstance(data, list) else [data]
            else:
                questions = [line.strip() for line in f if line.strip()]
        
        results = []
        
        # Process each question
        for i, question in enumerate(questions, 1):
            if isinstance(question, dict):
                query = question.get('question', str(question))
            else:
                query = str(question)
                
            print(f"Processing {i}/{len(questions)}: {query[:50]}...")
            
            response = chatbot.chat(query)
            results.append(response)
        
        # Save results
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"✅ Results saved to: {output_file}")
        else:
            # Print results
            print("\n" + "="*60)
            print("BATCH PROCESSING RESULTS")
            print("="*60)
            
            for i, result in enumerate(results, 1):
                print(f"\n{i}. Q: {result['query']}")
                print(f"   A: {result['answer']}")
                print("-" * 40)
        
    except Exception as e:
        print(f"❌ Error in batch processing: {str(e)}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Medical FAQ RAG Chatbot CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli_chatbot.py                           # Interactive mode with sample data
  python cli_chatbot.py --data my_faqs.csv       # Interactive mode with custom data
  python cli_chatbot.py --batch questions.txt    # Batch process from file
  python cli_chatbot.py --batch questions.json --output results.json
        """
    )
    
    parser.add_argument(
        '--data', '-d',
        help='Path to medical FAQ data file (CSV or JSON)'
    )
    
    parser.add_argument(
        '--batch', '-b',
        help='Batch process questions from file (one per line or JSON array)'
    )
    
    parser.add_argument(
        '--output', '-o',
        help='Output file for batch processing results (JSON format)'
    )
    
    parser.add_argument(
        '--api-key',
        help='OpenAI API key (can also use OPENAI_API_KEY env var)'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Set API key if provided
    if args.api_key:
        os.environ['OPENAI_API_KEY'] = args.api_key
    
    # Setup chatbot
    chatbot = setup_chatbot(args.data)
    
    # Choose mode
    if args.batch:
        # Batch processing mode
        batch_process(chatbot, args.batch, args.output)
    else:
        # Interactive chat mode
        interactive_chat(chatbot)

if __name__ == "__main__":
    main()