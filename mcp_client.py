#!/usr/bin/env python3
"""
MCP Client for PDF QA System Integration
Connects to Custom MCP Server and provides enhancement capabilities
"""

import asyncio
import json
import logging
import uuid
import websockets
import time
from typing import Dict, List, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class MCPClientError(Exception):
    """Custom exception for MCP Client errors"""
    pass

class MCPClient:
    """WebSocket client for Custom MCP Server"""

    def __init__(self, config: Dict):
        self.config = config['mcp_server']
        self.integration_config = config['pdf_qa_integration']
        self.logger = logging.getLogger('mcp_client')

        self.websocket = None
        self.connected = False
        self.server_info = {}

        # Setup basic logging if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    async def connect(self):
        """Connect to MCP Server"""
        uri = f"ws://{self.config['host']}:{self.config['port']}"
        timeout = self.integration_config['mcp_timeout_seconds']

        self.logger.info(f"Connecting to MCP Server at {uri}")

        try:
            self.websocket = await asyncio.wait_for(
                websockets.connect(uri),
                timeout=timeout
            )

            self.connected = True
            self.logger.info("Connected to MCP Server successfully")
            return True

        except Exception as e:
            self.logger.error(f"Connection failed: {e}")
            raise MCPClientError(f"Connection failed: {e}")

    async def _send_request(self, request: Dict) -> Dict:
        """Send request to MCP Server and wait for response"""
        if not self.connected or not self.websocket:
            raise MCPClientError("Not connected to MCP server")

        try:
            # Send request
            await self.websocket.send(json.dumps(request))

            # Wait for response
            response_str = await asyncio.wait_for(
                self.websocket.recv(),
                timeout=self.integration_config['mcp_timeout_seconds']
            )

            return json.loads(response_str)

        except asyncio.TimeoutError:
            raise MCPClientError("Request timeout")
        except websockets.exceptions.ConnectionClosed:
            self.connected = False
            raise MCPClientError("Connection closed")
        except Exception as e:
            raise MCPClientError(f"Request failed: {e}")

    async def enhance_pdf_context(self, query: str, pdf_chunks: List[Dict], context: str) -> Dict:
        """Main function to enhance PDF context using MCP server"""
        if not self.connected:
            if self.integration_config['wait_for_mcp_server']:
                await self.connect()
            else:
                raise MCPClientError("MCP server not connected and wait disabled")

        request = {
            'id': str(uuid.uuid4()),
            'method': 'tools/call',
            'params': {
                'name': 'enhance_pdf_context',
                'arguments': {
                    'query': query,
                    'pdf_chunks': pdf_chunks,
                    'context': context
                }
            }
        }

        self.logger.info(f"Sending context enhancement request for query: {query[:50]}...")
        start_time = time.time()

        response = await self._send_request(request)

        processing_time = time.time() - start_time
        self.logger.info(f"Context enhancement completed in {processing_time:.2f}s")

        if 'error' in response:
            error_msg = response['error'].get('message', 'Unknown error')
            self.logger.error(f"Context enhancement failed: {error_msg}")
            raise MCPClientError(f"Enhancement failed: {error_msg}")

        return response['result']

    async def classify_query(self, query_text: str) -> Dict:
        """Classify query using MCP server"""
        if not self.connected:
            await self.connect()

        request = {
            'id': str(uuid.uuid4()),
            'method': 'tools/call',
            'params': {
                'name': 'classify_query',
                'arguments': {
                    'query_text': query_text
                }
            }
        }

        response = await self._send_request(request)

        if 'error' in response:
            raise MCPClientError(f"Query classification failed: {response['error']['message']}")

        return response['result']

    async def get_server_info(self) -> Dict:
        """Get server information and stats"""
        if not self.connected:
            await self.connect()

        request = {
            'id': str(uuid.uuid4()),
            'method': 'tools/call',
            'params': {
                'name': 'get_enhancement_info',
                'arguments': {
                    'session_id': str(uuid.uuid4())
                }
            }
        }

        response = await self._send_request(request)

        if 'error' in response:
            raise MCPClientError(f"Server info request failed: {response['error']['message']}")

        return response['result']

    async def disconnect(self):
        """Disconnect from MCP Server"""
        if self.websocket and self.connected:
            await self.websocket.close()
            self.connected = False
            self.logger.info("Disconnected from MCP Server")

    def __del__(self):
        """Cleanup on object destruction"""
        if self.connected and self.websocket:
            self.logger.info("MCPClient destroyed - connection may still be open")

class AsyncMCPClient:
    """Async context manager wrapper for MCPClient"""

    def __init__(self, config: Dict):
        self.client = MCPClient(config)

    async def __aenter__(self):
        await self.client.connect()
        return self.client

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.disconnect()

class SyncMCPClient:
    """Synchronous wrapper for MCPClient for easier integration"""

    def __init__(self, config: Dict):
        self.config = config
        self.client = None
        self._loop = None
        self.logger = logging.getLogger('sync_mcp_client')

    def _get_event_loop(self):
        """Get or create event loop"""
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            return self._loop

    def _run_async(self, coro):
        """Run async function in sync context"""
        loop = self._get_event_loop()
        if loop.is_running():
            # If loop is already running, create a new thread
            import concurrent.futures
            import threading

            def run_in_new_loop():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    return new_loop.run_until_complete(coro)
                finally:
                    new_loop.close()

            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(run_in_new_loop)
                return future.result(timeout=self.config['pdf_qa_integration']['mcp_timeout_seconds'])
        else:
            return loop.run_until_complete(coro)

    def connect(self):
        """Synchronous connect"""
        if not self.client:
            self.client = MCPClient(self.config)
        return self._run_async(self.client.connect())

    def enhance_pdf_context(self, query: str, pdf_chunks: List[Dict], context: str) -> Dict:
        """Synchronous context enhancement"""
        if not self.client:
            self.connect()

        return self._run_async(
            self.client.enhance_pdf_context(query, pdf_chunks, context)
        )

    def classify_query(self, query_text: str) -> Dict:
        """Synchronous query classification"""
        if not self.client:
            self.connect()

        return self._run_async(
            self.client.classify_query(query_text)
        )

    def get_server_info(self) -> Dict:
        """Synchronous get server info"""
        if not self.client:
            self.connect()

        return self._run_async(
            self.client.get_server_info()
        )

    def disconnect(self):
        """Synchronous disconnect"""
        if self.client:
            self._run_async(self.client.disconnect())
            self.client = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

# Test function
async def test_mcp_client():
    """Test the MCP client functionality"""

    # Load config
    with open('config.json', 'r') as f:
        config = json.load(f)

    try:
        async with AsyncMCPClient(config) as client:
            # Test server info
            server_info = await client.get_server_info()
            print("Server Info:", json.dumps(server_info, indent=2))

            # Test query classification
            test_query = "What is the weather impact on our Q3 sales?"
            classification = await client.classify_query(test_query)
            print("Query Classification:", json.dumps(classification, indent=2))

            # Test context enhancement (with dummy data)
            dummy_chunks = [
                {
                    'text': 'Q3 sales increased by 15% compared to previous quarter',
                    'score': 0.89,
                    'filename': 'sales_report.pdf',
                    'page_number': 1
                }
            ]
            dummy_context = 'Sales data shows positive trends in Q3 with weather-related impacts.'

            enhancement = await client.enhance_pdf_context(
                test_query, dummy_chunks, dummy_context
            )
            print("Context Enhancement:", json.dumps(enhancement, indent=2))

            print("✅ MCP Client test completed successfully!")

    except Exception as e:
        print(f"❌ MCP Client test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_mcp_client())