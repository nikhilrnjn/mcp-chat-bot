#!/usr/bin/env python3
"""
Custom MCP Server for PDF QA Enhancement
Provides context enhancement and query processing capabilities
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import websockets
import hashlib
import re
from dataclasses import dataclass, asdict

# Configure logging first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MCPRequest:
    """MCP Request structure"""
    id: str
    method: str
    params: Dict[str, Any]


@dataclass
class MCPResponse:
    """MCP Response structure"""
    id: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


@dataclass
class MCPTool:
    """MCP Tool definition"""
    name: str
    description: str
    parameters: Dict[str, Any]


class LoggerSetup:
    """Advanced logging configuration"""

    def __init__(self, config: Dict):
        self.config = config['logging']
        self.setup_loggers()

    def setup_loggers(self):
        """Setup multiple specialized loggers"""

        # Create logs directory
        Path("logs").mkdir(exist_ok=True)

        # Main server logger
        self.setup_file_logger('mcp_server', self.config['files']['main'])

        # Query processing logger
        self.setup_file_logger('query_processor', self.config['files']['query'])

        # Context enhancement logger
        self.setup_file_logger('context_enhancer', self.config['files']['context'])

        # API integration logger
        self.setup_file_logger('api_integrator', self.config['files']['api'])

        # Performance logger
        self.setup_file_logger('performance', self.config['files']['performance'])

        # Error logger
        self.setup_file_logger('errors', self.config['files']['errors'], level=logging.ERROR)

    def setup_file_logger(self, name: str, filename: str, level=None):
        """Setup individual file logger"""
        logger = logging.getLogger(name)
        logger.setLevel(level or getattr(logging, self.config['level']))

        # Remove existing handlers
        logger.handlers.clear()

        # File handler
        handler = logging.FileHandler(filename, mode='a', encoding='utf-8')
        formatter = logging.Formatter(self.config['format'])
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        # Console handler for main logger only
        if name == 'mcp_server':
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)


class QueryClassifier:
    """Analyzes and classifies user queries"""

    def __init__(self):
        self.logger = logging.getLogger('query_processor')

        # Domain patterns
        self.domain_patterns = {
            'business_analysis': [
                r'sales', r'revenue', r'profit', r'business', r'market', r'analysis',
                r'performance', r'metrics', r'kpi', r'financial'
            ],
            'weather_impact': [
                r'weather', r'climate', r'temperature', r'rain', r'storm', r'forecast',
                r'seasonal', r'environment'
            ],
            'technical': [
                r'technical', r'system', r'process', r'method', r'procedure', r'specification'
            ],
            'operational': [
                r'operation', r'logistics', r'supply', r'chain', r'delivery', r'shipping'
            ]
        }

        # Intent patterns
        self.intent_patterns = {
            'comparison': [r'compare', r'versus', r'vs', r'difference', r'better', r'against'],
            'trend_analysis': [r'trend', r'pattern', r'over time', r'historical', r'change'],
            'impact_analysis': [r'impact', r'effect', r'influence', r'affect', r'consequence'],
            'summary': [r'summarize', r'overview', r'summary', r'brief', r'key points'],
            'specific_data': [r'what is', r'how much', r'when', r'where', r'specific', r'exact']
        }

    def classify_query(self, query_text: str) -> Dict[str, Any]:
        """Classify query and return structured analysis"""
        start_time = time.time()
        session_id = str(uuid.uuid4())[:8]

        self.logger.info(f"[{session_id}] Starting query classification: {query_text[:100]}...")

        query_lower = query_text.lower()

        # Detect domains
        domains = []
        domain_scores = {}
        for domain, patterns in self.domain_patterns.items():
            score = sum(1 for pattern in patterns if re.search(pattern, query_lower))
            if score > 0:
                domains.append(domain)
                domain_scores[domain] = score

        # Detect intent
        intents = []
        intent_scores = {}
        for intent, patterns in self.intent_patterns.items():
            score = sum(1 for pattern in patterns if re.search(pattern, query_lower))
            if score > 0:
                intents.append(intent)
                intent_scores[intent] = score

        # Determine complexity
        complexity = self._assess_complexity(query_text)

        # Determine API needs (placeholder for now)
        api_needs = self._determine_api_needs(query_text, domains)

        result = {
            'session_id': session_id,
            'query_hash': hashlib.md5(query_text.encode()).hexdigest()[:8],
            'domains': domains,
            'domain_scores': domain_scores,
            'intents': intents,
            'intent_scores': intent_scores,
            'complexity': complexity,
            'api_needs': api_needs,
            'processing_time': time.time() - start_time,
            'timestamp': datetime.now().isoformat()
        }

        self.logger.info(
            f"[{session_id}] Query classified: domains={domains}, intents={intents}, complexity={complexity}")

        return result

    def _assess_complexity(self, query_text: str) -> str:
        """Assess query complexity"""
        word_count = len(query_text.split())
        question_marks = query_text.count('?')

        if word_count > 20 or question_marks > 1:
            return "high"
        elif word_count > 10:
            return "medium"
        else:
            return "low"

    def _determine_api_needs(self, query_text: str, domains: List[str]) -> List[str]:
        """Determine which APIs might be needed (placeholder)"""
        api_needs = []

        # Future: Smart API selection based on query analysis
        # For now, check if CEF API might be relevant
        if any(domain in ['business_analysis', 'weather_impact'] for domain in domains):
            api_needs.append('cef_api')

        return api_needs


class ContextEnhancer:
    """Enhances PDF context with domain knowledge and structuring"""

    def __init__(self, config: Dict):
        self.config = config['enhancement']
        self.logger = logging.getLogger('context_enhancer')

        # Domain knowledge base
        self.domain_knowledge = {
            'business_analysis': {
                'context_additions': [
                    "Business metrics should be analyzed considering seasonal patterns, market conditions, and competitive landscape.",
                    "Key performance indicators often correlate with external factors like economic conditions and industry trends."
                ],
                'analysis_framework': [
                    "Revenue analysis framework: Compare against targets, previous periods, and industry benchmarks.",
                    "Consider both quantitative metrics and qualitative factors affecting business performance."
                ]
            },
            'weather_impact': {
                'context_additions': [
                    "Weather patterns significantly impact various business sectors including agriculture, retail, energy, and logistics.",
                    "Historical weather data correlation with business metrics can reveal important patterns and dependencies."
                ],
                'analysis_framework': [
                    "Weather-business correlation analysis: Consider seasonal variations, extreme weather events, and long-term climate patterns.",
                    "Geographic factors and regional weather differences can significantly impact business operations."
                ]
            }
        }

    def enhance_pdf_context(self, query_analysis: Dict, pdf_chunks: List[Dict], raw_context: str) -> Dict[str, Any]:
        """Main context enhancement function"""
        start_time = time.time()
        session_id = query_analysis['session_id']

        self.logger.info(f"[{session_id}] Starting context enhancement for {len(pdf_chunks)} chunks")

        # Analyze PDF chunks
        chunk_analysis = self._analyze_pdf_chunks(pdf_chunks, session_id)

        # Add domain knowledge
        domain_enhancements = self._add_domain_knowledge(query_analysis['domains'], session_id)

        # Structure the context
        structured_context = self._structure_context(raw_context, chunk_analysis, domain_enhancements, session_id)

        # Calculate confidence scores
        confidence_metrics = self._calculate_confidence(chunk_analysis, query_analysis, session_id)

        result = {
            'enhanced_context': structured_context,
            'chunk_analysis': chunk_analysis,
            'domain_enhancements': domain_enhancements,
            'confidence_metrics': confidence_metrics,
            'processing_info': {
                'chunks_processed': len(pdf_chunks),
                'enhancement_time': time.time() - start_time,
                'session_id': session_id,
                'timestamp': datetime.now().isoformat()
            }
        }

        self.logger.info(
            f"[{session_id}] Context enhancement completed in {result['processing_info']['enhancement_time']:.2f}s")

        return result

    def _analyze_pdf_chunks(self, pdf_chunks: List[Dict], session_id: str) -> Dict[str, Any]:
        """Analyze PDF chunks for relevance and quality"""
        self.logger.info(f"[{session_id}] Analyzing PDF chunks for relevance")

        chunk_scores = []
        total_chars = 0
        sources = set()

        for i, chunk in enumerate(pdf_chunks):
            score = chunk.get('score', 0.0)
            text_length = len(chunk.get('text', ''))

            chunk_scores.append({
                'index': i,
                'score': score,
                'length': text_length,
                'filename': chunk.get('filename', 'unknown'),
                'page_number': chunk.get('page_number', 0)
            })

            total_chars += text_length
            sources.add(chunk.get('filename', 'unknown'))

        return {
            'total_chunks': len(pdf_chunks),
            'total_characters': total_chars,
            'average_score': sum(c['score'] for c in chunk_scores) / len(chunk_scores) if chunk_scores else 0,
            'sources': list(sources),
            'chunk_details': chunk_scores
        }

    def _add_domain_knowledge(self, domains: List[str], session_id: str) -> Dict[str, Any]:
        """Add relevant domain knowledge"""
        self.logger.info(f"[{session_id}] Adding domain knowledge for domains: {domains}")

        enhancements = {
            'context_additions': [],
            'analysis_frameworks': [],
            'relevant_domains': domains
        }

        for domain in domains:
            if domain in self.domain_knowledge:
                knowledge = self.domain_knowledge[domain]
                enhancements['context_additions'].extend(knowledge.get('context_additions', []))
                enhancements['analysis_frameworks'].extend(knowledge.get('analysis_framework', []))

        return enhancements

    def _structure_context(self, raw_context: str, chunk_analysis: Dict, domain_enhancements: Dict,
                           session_id: str) -> str:
        """Structure the enhanced context for optimal LLM consumption"""
        self.logger.info(f"[{session_id}] Structuring enhanced context")

        sections = []

        # Add structured header
        sections.append("=== DOCUMENT ANALYSIS CONTEXT ===")
        sections.append(f"Sources analyzed: {len(chunk_analysis['sources'])} documents")
        sections.append(f"Context confidence: {chunk_analysis['average_score']:.2f}")
        sections.append("")

        # Add domain knowledge
        if domain_enhancements['context_additions']:
            sections.append("=== DOMAIN KNOWLEDGE ===")
            for addition in domain_enhancements['context_additions']:
                sections.append(f"• {addition}")
            sections.append("")

        # Add analysis framework
        if domain_enhancements['analysis_frameworks']:
            sections.append("=== ANALYSIS FRAMEWORK ===")
            for framework in domain_enhancements['analysis_frameworks']:
                sections.append(f"• {framework}")
            sections.append("")

        # Add the original PDF context
        sections.append("=== DOCUMENT CONTENT ===")
        sections.append(raw_context)

        return "\n".join(sections)

    def _calculate_confidence(self, chunk_analysis: Dict, query_analysis: Dict, session_id: str) -> Dict[str, float]:
        """Calculate confidence metrics for the enhancement"""

        # Base confidence from PDF chunks
        base_confidence = chunk_analysis['average_score']

        # Domain knowledge confidence
        domain_confidence = min(1.0, len(query_analysis['domains']) * 0.3)

        # Overall confidence
        overall_confidence = (base_confidence + domain_confidence) / 2

        return {
            'base_confidence': base_confidence,
            'domain_confidence': domain_confidence,
            'overall_confidence': overall_confidence
        }


class CEFAPIHandler:
    """Placeholder CEF API handler"""

    def __init__(self, config: Dict):
        self.config = config['apis']['cef_api']
        self.enabled = config['apis']['enabled']
        self.logger = logging.getLogger('api_integrator')

    async def fetch_cef_data(self, query_params: Dict) -> Dict[str, Any]:
        """Placeholder for CEF API calls"""
        session_id = query_params.get('session_id', 'unknown')

        self.logger.info(f"[{session_id}] CEF API call attempted (placeholder)")

        # Placeholder response
        if self.enabled:
            # Future: Real API implementation
            self.logger.info(f"[{session_id}] CEF API would be called here with: {query_params}")
            return {
                'status': 'placeholder',
                'data': {},
                'message': 'CEF API integration not implemented yet'
            }
        else:
            self.logger.info(f"[{session_id}] CEF API disabled in configuration")
            return {
                'status': 'disabled',
                'data': {},
                'message': 'CEF API integration disabled'
            }


class CustomMCPServer:
    """Main Custom MCP Server implementation"""

    def __init__(self, config_path: str = "config.json"):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Setup logging
        self.logger_setup = LoggerSetup(self.config)
        self.logger = logging.getLogger('mcp_server')

        # Initialize components
        self.query_classifier = QueryClassifier()
        self.context_enhancer = ContextEnhancer(self.config)
        self.cef_api_handler = CEFAPIHandler(self.config)

        # Server state
        self.connected_clients = set()

        # Define available tools
        self.tools = {
            'enhance_pdf_context': MCPTool(
                name='enhance_pdf_context',
                description='Enhance PDF context with domain knowledge and structured analysis',
                parameters={
                    'type': 'object',
                    'properties': {
                        'query': {'type': 'string', 'description': 'User query'},
                        'pdf_chunks': {'type': 'array', 'description': 'PDF chunks from vector search'},
                        'context': {'type': 'string', 'description': 'Raw PDF context'}
                    },
                    'required': ['query', 'pdf_chunks', 'context']
                }
            ),
            'classify_query': MCPTool(
                name='classify_query',
                description='Classify and analyze user query for intent and domain',
                parameters={
                    'type': 'object',
                    'properties': {
                        'query_text': {'type': 'string', 'description': 'Query text to classify'}
                    },
                    'required': ['query_text']
                }
            ),
            'get_enhancement_info': MCPTool(
                name='get_enhancement_info',
                description='Get information about the enhancement process',
                parameters={
                    'type': 'object',
                    'properties': {
                        'session_id': {'type': 'string', 'description': 'Session ID for tracking'}
                    },
                    'required': ['session_id']
                }
            )
        }

        self.logger.info("Custom MCP Server initialized successfully")

    async def handle_client(self, websocket):
        """Handle WebSocket client connections"""
        client_id = str(uuid.uuid4())[:8]
        self.connected_clients.add(websocket)

        self.logger.info(f"Client {client_id} connected")

        try:
            async for message in websocket:
                try:
                    request_data = json.loads(message)
                    response = await self.handle_request(request_data, client_id)
                    await websocket.send(json.dumps(response))

                except json.JSONDecodeError as e:
                    error_response = {
                        'id': 'unknown',
                        'error': {
                            'code': -32700,
                            'message': f'Parse error: {str(e)}'
                        }
                    }
                    await websocket.send(json.dumps(error_response))

                except Exception as e:
                    self.logger.error(f"Error handling message from {client_id}: {e}")
                    error_response = {
                        'id': request_data.get('id', 'unknown') if 'request_data' in locals() else 'unknown',
                        'error': {
                            'code': -32603,
                            'message': f'Internal error: {str(e)}'
                        }
                    }
                    await websocket.send(json.dumps(error_response))

        except websockets.exceptions.ConnectionClosed:
            self.logger.info(f"Client {client_id} disconnected")
        except Exception as e:
            self.logger.error(f"Connection error for {client_id}: {e}")
        finally:
            self.connected_clients.discard(websocket)

    async def handle_request(self, request_data: Dict, client_id: str) -> Dict:
        """Handle MCP requests"""
        request_id = request_data.get('id', str(uuid.uuid4()))
        method = request_data.get('method')
        params = request_data.get('params', {})

        self.logger.info(f"[{client_id}] Handling request: {method}")

        try:
            if method == 'tools/call':
                return await self.handle_tool_call(request_id, params, client_id)
            elif method == 'tools/list':
                return await self.handle_list_tools(request_id)
            else:
                # Treat unknown methods as direct tool calls
                tool_name = method
                if tool_name in self.tools:
                    return await self.handle_tool_call(request_id, {'name': tool_name, 'arguments': params}, client_id)
                else:
                    return {
                        'id': request_id,
                        'error': {
                            'code': -32601,
                            'message': f'Method not found: {method}'
                        }
                    }

        except Exception as e:
            self.logger.error(f"Error in handle_request: {e}")
            return {
                'id': request_id,
                'error': {
                    'code': -32603,
                    'message': f'Internal error: {str(e)}'
                }
            }

    async def handle_list_tools(self, request_id: str) -> Dict:
        """Handle tools listing request"""
        tools_list = [
            {
                'name': tool.name,
                'description': tool.description,
                'parameters': tool.parameters
            }
            for tool in self.tools.values()
        ]

        return {
            'id': request_id,
            'result': {
                'tools': tools_list
            }
        }

    async def handle_tool_call(self, request_id: str, params: Dict, client_id: str) -> Dict:
        """Handle tool call requests"""
        tool_name = params.get('name')
        tool_params = params.get('arguments', {})

        if tool_name not in self.tools:
            return {
                'id': request_id,
                'error': {
                    'code': -32602,
                    'message': f'Tool not found: {tool_name}'
                }
            }

        try:
            if tool_name == 'enhance_pdf_context':
                result = await self.tool_enhance_pdf_context(tool_params, client_id)

            elif tool_name == 'classify_query':
                result = await self.tool_classify_query(tool_params, client_id)

            elif tool_name == 'get_enhancement_info':
                result = await self.tool_get_enhancement_info(tool_params, client_id)

            else:
                raise ValueError(f"Tool implementation missing: {tool_name}")

            return {
                'id': request_id,
                'result': result
            }

        except Exception as e:
            self.logger.error(f"Error executing tool {tool_name}: {e}")
            return {
                'id': request_id,
                'error': {
                    'code': -32603,
                    'message': f'Tool execution error: {str(e)}'
                }
            }

    async def tool_enhance_pdf_context(self, params: Dict, client_id: str) -> Dict:
        """Main PDF context enhancement tool"""
        query = params['query']
        pdf_chunks = params['pdf_chunks']
        context = params['context']

        # Step 1: Classify query
        query_analysis = self.query_classifier.classify_query(query)

        # Step 2: Enhance PDF context
        enhancement_result = self.context_enhancer.enhance_pdf_context(
            query_analysis, pdf_chunks, context
        )

        # Step 3: CEF API integration (placeholder)
        api_result = await self.cef_api_handler.fetch_cef_data({
            'session_id': query_analysis['session_id'],
            'query': query,
            'domains': query_analysis['domains']
        })

        # Step 4: Create enhanced prompt
        enhanced_prompt = self._create_enhanced_prompt(
            query, enhancement_result['enhanced_context'], api_result
        )

        return {
            'enhanced_context': enhancement_result['enhanced_context'],
            'enhanced_prompt': enhanced_prompt,
            'query_analysis': query_analysis,
            'chunk_analysis': enhancement_result['chunk_analysis'],
            'api_result': api_result,
            'confidence_metrics': enhancement_result['confidence_metrics'],
            'processing_info': enhancement_result['processing_info']
        }

    async def tool_classify_query(self, params: Dict, client_id: str) -> Dict:
        """Query classification tool"""
        query_text = params['query_text']
        return self.query_classifier.classify_query(query_text)

    async def tool_get_enhancement_info(self, params: Dict, client_id: str) -> Dict:
        """Get enhancement information tool"""
        session_id = params['session_id']

        # Return server stats and session info
        return {
            'session_id': session_id,
            'server_stats': {
                'connected_clients': len(self.connected_clients),
                'total_tools': len(self.tools),
                'uptime': datetime.now().isoformat()
            },
            'configuration': {
                'enhancement_enabled': self.config['enhancement']['enable_domain_knowledge'],
                'api_enabled': self.config['apis']['enabled'],
                'max_context_length': self.config['enhancement']['max_context_length']
            }
        }

    def _create_enhanced_prompt(self, query: str, enhanced_context: str, api_result: Dict) -> str:
        """Create the final enhanced prompt for LLM"""
        prompt_parts = []

        prompt_parts.append("Based on the enhanced context below, please answer the question comprehensively.")
        prompt_parts.append("The context has been analyzed and enhanced with domain knowledge for better accuracy.")
        prompt_parts.append("")

        # Add API information if available
        if api_result.get('data') and api_result['status'] != 'disabled':
            prompt_parts.append("=== EXTERNAL DATA ===")
            prompt_parts.append(f"API Status: {api_result['status']}")
            if api_result.get('message'):
                prompt_parts.append(f"API Info: {api_result['message']}")
            prompt_parts.append("")

        # Add enhanced context
        prompt_parts.append(enhanced_context)
        prompt_parts.append("")

        # Add the question
        prompt_parts.append(f"Question: {query}")
        prompt_parts.append("")
        prompt_parts.append("Please provide a comprehensive answer based on the enhanced context above:")

        return "\n".join(prompt_parts)

    async def start_server(self):
        """Start the MCP WebSocket server"""
        host = self.config['mcp_server']['host']
        port = self.config['mcp_server']['port']

        self.logger.info(f"Starting MCP Server on {host}:{port}")

        try:
            server = await websockets.serve(
                self.handle_client,
                host,
                port,
                ping_interval=20,
                ping_timeout=10
            )

            self.logger.info(f"MCP Server running on ws://{host}:{port}")
            self.logger.info(f"Available tools: {list(self.tools.keys())}")

            return server

        except Exception as e:
            self.logger.error(f"Failed to start MCP server: {e}")
            raise


async def main():
    """Main function to run the MCP Server"""
    try:
        # Create server instance
        server = CustomMCPServer()

        # Start the server
        websocket_server = await server.start_server()

        print("🚀 Custom MCP Server is running!")
        print("📋 Available tools:")
        for tool_name, tool in server.tools.items():
            print(f"   • {tool_name}: {tool.description}")
        print()
        print("Press Ctrl+C to stop the server")

        # Keep the server running
        await websocket_server.wait_closed()

    except KeyboardInterrupt:
        print("\n⏹️ Server stopped by user")
    except Exception as e:
        print(f"❌ Server error: {e}")
        logging.getLogger('errors').error(f"Server startup failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())