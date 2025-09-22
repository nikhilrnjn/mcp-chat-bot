#!/usr/bin/env python3


from flask import Flask, render_template, request, jsonify, session
from datetime import datetime
import json
import sys
from pathlib import Path

# Import your existing PDF QA system
from enhanced_pdf_qa_system import EnhancedPDFQASystem

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this!

# Initialize PDF QA System once
print("Initializing Enhanced PDF QA System...")
qa_system = None

try:
    qa_system = EnhancedPDFQASystem(
        pdf_folder="pdfs",
        config_path="config.json"
    )
    print("PDF QA System initialized successfully!")
except Exception as e:
    print(f"Error initializing PDF QA System: {e}")
    print("Please ensure all services are running:")
    print("1. MCP Server: python mcp_server.py")
    print("2. Qdrant: docker run -p 6333:6333 qdrant/qdrant")
    print("3. Ollama: ollama serve")
    sys.exit(1)


@app.route('/')
def index():
    """Render main page"""
    # Initialize session history if not exists
    if 'history' not in session:
        session['history'] = []
    return render_template('index.html')


@app.route('/query', methods=['POST'])
def query():
    """Handle query requests"""
    try:
        data = request.json
        question = data.get('question', '').strip()

        if not question:
            return jsonify({'error': 'Please enter a question'}), 400

        # Query the system
        print(f"Processing query: {question}")
        result = qa_system.query(question)

        # Get answer
        answer = result.get('answer', 'No answer generated')

        # Store in session history (last 5)
        if 'history' not in session:
            session['history'] = []

        session['history'].insert(0, {
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().strftime('%H:%M:%S')
        })

        # Keep only last 5
        session['history'] = session['history'][:5]
        session.modified = True

        return jsonify({
            'answer': answer,
            'history': session['history']
        })

    except Exception as e:
        print(f"Error processing query: {e}")
        return jsonify({'error': f'Error: {str(e)}'}), 500


@app.route('/history')
def get_history():
    """Get session history"""
    if 'history' not in session:
        session['history'] = []
    return jsonify({'history': session['history']})


@app.route('/clear', methods=['POST'])
def clear_history():
    """Clear session history"""
    session['history'] = []
    return jsonify({'success': True})


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("PDF QA Web Interface Starting...")
    print("=" * 60)
    print("\nAccess the UI at: http://localhost:5000")
    print("\n  Make sure these services are running:")
    print("   1. MCP Server (port 8000)")
    print("   2. Qdrant (port 6333)")
    print("   3. Ollama (port 11434)")
    print("\n" + "=" * 60 + "\n")

    app.run(debug=True, host='localhost', port=5000)