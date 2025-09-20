# PDF QA System with Custom MCP Server

A sophisticated PDF question-answering system enhanced with a custom Model Context Protocol (MCP) server for intelligent context processing and domain knowledge injection.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## Overview

This system combines traditional PDF processing with modern AI enhancement techniques. It uses vector search for document retrieval and a custom MCP server for intelligent context enhancement, resulting in more accurate and contextually relevant responses.

### Key Innovation
Unlike traditional PDF QA systems, this implementation includes a **Custom MCP Server** that:
- Classifies queries by domain and intent
- Enhances PDF context with domain-specific knowledge
- Provides extensible API integration points
- Offers comprehensive logging and monitoring

## Features

### Core Functionality
- **PDF Text Extraction**: Advanced text extraction with metadata preservation
- **Semantic Search**: Vector-based similarity search using sentence transformers
- **Context Enhancement**: Domain knowledge injection via MCP server
- **Local LLM Integration**: Ollama support for local language model processing
- **Query Classification**: Automatic domain and intent detection

### Advanced Features
- **Custom MCP Protocol**: WebSocket-based enhancement server
- **Comprehensive Logging**: Multi-file logging system with performance metrics
- **Configuration Management**: JSON-based configuration with validation
- **Error Handling**: Robust error handling with fallback mechanisms
- **Extensible Architecture**: Ready for additional API integrations

### Technical Features
- **Async/Sync Bridge**: Seamless integration between async and sync components
- **Connection Management**: Robust WebSocket connection handling
- **Performance Monitoring**: Request timing and system metrics
- **Development Tools**: Setup scripts and system validation utilities

## Architecture

### System Components

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Interface   │    │  Enhanced PDF QA   │    │   MCP Server      │
│                 │    │     System       │    │                 │
│ • Interactive CLI │────│ • Query Processing │────│ • Context Enhancement│
│ • Argument Parser │    │ • Vector Search    │    │ • Query Classification│
│ • Status Display  │    │ • MCP Integration  │    │ • Domain Knowledge │
└─────────────────┘    └──────────────────┘    └─────────────────┘
           │                        │                        │
           └────────────────────────┼────────────────────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         │                          │                          │
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Vector Database  │    │   Configuration    │    │   External APIs   │
│                 │    │                  │    │                 │
│ • Qdrant        │    │ • config.json    │    │ • Ollama LLM    │
│ • Embeddings    │    │ • Logging Setup  │    │ • CEF API (Future)│
│ • Collections   │    │ • System Settings│    │ • Custom APIs   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Data Flow

1. **PDF Ingestion**: Documents processed and vectorized
2. **Query Processing**: User queries analyzed and classified
3. **Context Retrieval**: Vector search finds relevant content
4. **Enhancement**: MCP server enriches context with domain knowledge
5. **Response Generation**: LLM generates enhanced responses

## Prerequisites

### Required Services
- **Docker**: For Qdrant vector database
- **Python 3.8+**: Core runtime environment
- **Ollama** (Optional): Local LLM processing

### System Requirements
- **Memory**: 4GB RAM minimum, 8GB recommended
- **Storage**: 2GB free space for models and data
- **Network**: Internet access for initial setup

## Installation

### 1. Clone and Setup
```bash
# Create project directory
mkdir pdf_qa_mcp_system
cd pdf_qa_mcp_system

# Copy all provided Python files to this directory
# Required files:
# - enhanced_pdf_qa_system.py
# - mcp_server.py
# - mcp_client.py
# - run_system.py
# - setup_local.py
# - config.json
# - requirements.txt
```

### 2. Automated Setup
```bash
# Run the automated setup
python setup_local.py
```

### 3. Start Required Services
```bash
# Terminal 1: Start Qdrant Vector DB
docker run -p 6333:6333 qdrant/qdrant

# Terminal 2: Install and start Ollama (optional)
# Follow instructions at: https://ollama.ai/
ollama pull llama3
```

### 4. Manual Installation (if automated setup fails)
```bash
# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir -p logs pdfs data

# Copy your PDF files
cp /path/to/your/pdfs/*.pdf pdfs/
```

## Configuration

### Main Configuration (config.json)

```json
{
  "mcp_server": {
    "host": "localhost",
    "port": 8000,
    "protocol": "websocket"
  },
  "pdf_qa_integration": {
    "wait_for_mcp_server": true,
    "mcp_timeout_seconds": 30,
    "fallback_enabled": false
  },
  "enhancement": {
    "enable_domain_knowledge": true,
    "max_context_length": 4000,
    "confidence_threshold": 0.7
  },
  "apis": {
    "enabled": false,
    "cef_api": {
      "api_key": "your-api-key-here",
      "base_url": "https://api.example.com"
    }
  }
}
```

### Logging Configuration
The system creates specialized log files:
- `logs/mcp_server.log`: Server operations and connections
- `logs/query_processing.log`: Query analysis and classification
- `logs/context_enhancement.log`: Context enhancement process
- `logs/api_integration.log`: API calls and responses
- `logs/errors.log`: All errors and exceptions

## Usage

### Quick Start
```bash
# Full system startup (recommended for first use)
python run_system.py --full
```

### Step-by-Step Usage

#### 1. Start MCP Server
```bash
# Terminal 1
python mcp_server.py
```

#### 2. Process PDFs
```bash
# Terminal 2
python enhanced_pdf_