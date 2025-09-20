#!/usr/bin/env python3
"""
Main System Runner for Enhanced PDF QA System
Convenient script to run the system with various options
"""

import sys
import subprocess
import time
import json
import signal
import os
from pathlib import Path
from threading import Thread
import requests


def print_header(message):
    """Print formatted header"""
    print(f"\n{'=' * 60}")
    print(f"🚀 {message}")
    print(f"{'=' * 60}")


def print_step(step, message):
    """Print formatted step"""
    print(f"\n{step}. {message}")


def print_success(message):
    """Print success message"""
    print(f"✅ {message}")


def print_warning(message):
    """Print warning message"""
    print(f"⚠️  {message}")


def print_error(message):
    """Print error message"""
    print(f"❌ {message}")


def check_service(name, host, port, path=""):
    """Check if a service is running"""
    try:
        if path:
            url = f"http://{host}:{port}{path}"
            response = requests.get(url, timeout=3)
        else:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3)
            result = sock.connect_ex((host, port))
            sock.close()
            return result == 0
        return response.status_code < 400
    except Exception:
        return False


def wait_for_service(name, host, port, path="", max_wait=30):
    """Wait for a service to become available"""
    print(f"Waiting for {name} at {host}:{port}...")

    for i in range(max_wait):
        if check_service(name, host, port, path):
            print_success(f"{name} is available")
            return True
        print(f"  Waiting... ({i + 1}/{max_wait})")
        time.sleep(1)

    print_error(f"{name} not available after {max_wait}s")
    return False


def check_prerequisites():
    """Check if all prerequisites are met"""
    print_step("1", "Checking prerequisites")

    all_good = True

    # Check if required files exist
    required_files = [
        "config.json",
        "mcp_server.py",
        "enhanced_pdf_qa_system.py",
        "mcp_client.py"
    ]

    for file in required_files:
        if Path(file).exists():
            print_success(f"Found: {file}")
        else:
            print_error(f"Missing: {file}")
            all_good = False

    # Check Qdrant
    if check_service("Qdrant", "localhost", 6333):
        print_success("Qdrant Vector DB is running")
    else:
        print_error("Qdrant Vector DB not running")
        print("  Start with: docker run -p 6333:6333 qdrant/qdrant")
        all_good = False

    # Check Ollama
    if check_service("Ollama", "localhost", 11434, "/api/tags"):
        print_success("Ollama is running")
    else:
        print_warning("Ollama not detected")
        print("  Make sure Ollama is running and llama3 model is available")

    return all_good


def start_mcp_server():
    """Start MCP Server in background"""
    print_step("2", "Starting MCP Server")

    try:
        # Start MCP server
        mcp_process = subprocess.Popen([
            sys.executable, "mcp_server.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Wait for server to start
        if wait_for_service("MCP Server", "localhost", 8000):
            return mcp_process
        else:
            mcp_process.terminate()
            return None

    except Exception as e:
        print_error(f"Failed to start MCP server: {e}")
        return None


def run_pdf_processing():
    """Run PDF processing"""
    print_step("3", "Processing PDFs")

    try:
        result = subprocess.run([
            sys.executable, "enhanced_pdf_qa_system.py", "--process"
        ], timeout=300)

        if result.returncode == 0:
            print_success("PDF processing completed")
            return True
        else:
            print_error("PDF processing failed")
            return False

    except subprocess.TimeoutExpired:
        print_error("PDF processing timed out")
        return False
    except Exception as e:
        print_error(f"PDF processing error: {e}")
        return False


def run_interactive_mode(mcp_process):
    """Run interactive mode"""
    print_step("4", "Starting Interactive Mode")

    try:
        # Start interactive mode
        subprocess.run([
            sys.executable, "enhanced_pdf_qa_system.py", "--interactive"
        ])

    except KeyboardInterrupt:
        print("\nInteractive mode stopped by user")
    except Exception as e:
        print_error(f"Interactive mode error: {e}")
    finally:
        if mcp_process:
            print("Stopping MCP server...")
            mcp_process.terminate()
            mcp_process.wait()
            print_success("MCP server stopped")


def test_system():
    """Test the system components"""
    print_header("System Test")

    # Test MCP connection
    print("Testing MCP server connection...")
    try:
        result = subprocess.run([
            sys.executable, "enhanced_pdf_qa_system.py", "--test-mcp"
        ], capture_output=True, text=True, timeout=30)

        if result.returncode == 0:
            print_success("MCP server test passed")
            print(result.stdout)
        else:
            print_error("MCP server test failed")
            print(result.stderr)

    except subprocess.TimeoutExpired:
        print_error("MCP test timed out")
    except Exception as e:
        print_error(f"MCP test error: {e}")


def run_single_query(query):
    """Run a single query"""
    print_header("Single Query Mode")

    try:
        result = subprocess.run([
            sys.executable, "enhanced_pdf_qa_system.py", "--query", query
        ], timeout=60)

        if result.returncode == 0:
            print_success("Query completed successfully")
        else:
            print_error("Query failed")

    except subprocess.TimeoutExpired:
        print_error("Query timed out")
    except Exception as e:
        print_error(f"Query error: {e}")


def show_system_status():
    """Show system status"""
    print_header("System Status")

    services = [
        ("Qdrant Vector DB", "localhost", 6333, ""),
        ("Ollama LLM", "localhost", 11434, "/api/tags"),
        ("MCP Server", "localhost", 8000, "")
    ]

    for name, host, port, path in services:
        if check_service(name, host, port, path):
            print_success(f"{name}: Running at {host}:{port}")
        else:
            print_error(f"{name}: Not available at {host}:{port}")

    # Check configuration
    if Path("config.json").exists():
        with open("config.json", "r") as f:
            config = json.load(f)

        print("\nConfiguration:")
        print(f"  • MCP Server: {config['mcp_server']['host']}:{config['mcp_server']['port']}")
        print(f"  • APIs Enabled: {config['apis']['enabled']}")
        print(f"  • Enhancement: {config['enhancement']['enable_domain_knowledge']}")

    # Check PDF files
    pdf_files = list(Path("pdfs").glob("*.pdf"))
    print(f"\nPDF Files: {len(pdf_files)} found")

    # Check processed files
    if Path("processed_files.json").exists():
        with open("processed_files.json", "r") as f:
            processed = json.load(f)
        print(f"Processed Files: {len(processed)} processed")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="Enhanced PDF QA System Runner")
    parser.add_argument("--setup", action="store_true", help="Run setup first")
    parser.add_argument("--full", action="store_true", help="Full system startup (MCP + PDF processing + interactive)")
    parser.add_argument("--process-only", action="store_true", help="Process PDFs only")
    parser.add_argument("--interactive-only", action="store_true",
                        help="Interactive mode only (assumes MCP server running)")
    parser.add_argument("--test", action="store_true", help="Test system components")
    parser.add_argument("--query", type=str, help="Run single query")
    parser.add_argument("--status", action="store_true", help="Show system status")
    parser.add_argument("--mcp-only", action="store_true", help="Start MCP server only")

    args = parser.parse_args()

    if len(sys.argv) == 1:
        # Default behavior - show help and status
        parser.print_help()
        print()
        show_system_status()
        return

    try:
        if args.setup:
            print_header("Running Setup")
            subprocess.run([sys.executable, "setup_local.py"])
            return

        if args.status:
            show_system_status()
            return

        if args.test:
            if not check_prerequisites():
                print_error("Prerequisites not met")
                return
            test_system()
            return

        if args.query:
            if not check_prerequisites():
                print_error("Prerequisites not met")
                return
            run_single_query(args.query)
            return

        if args.mcp_only:
            print_header("Starting MCP Server Only")
            subprocess.run([sys.executable, "mcp_server.py"])
            return

        if args.process_only:
            if not check_prerequisites():
                print_error("Prerequisites not met")
                return
            run_pdf_processing()
            return

        if args.interactive_only:
            print_header("Interactive Mode Only")
            subprocess.run([sys.executable, "enhanced_pdf_qa_system.py", "--interactive"])
            return

        if args.full:
            print_header("Full System Startup")

            # Check prerequisites
            if not check_prerequisites():
                print_error("Prerequisites not met. Run with --setup first")
                return

            # Start MCP server
            mcp_process = start_mcp_server()
            if not mcp_process:
                print_error("Failed to start MCP server")
                return

            try:
                # Process PDFs
                run_pdf_processing()

                # Start interactive mode
                run_interactive_mode(mcp_process)

            except Exception as e:
                print_error(f"System error: {e}")
            finally:
                if mcp_process:
                    print("Cleaning up...")
                    mcp_process.terminate()
                    mcp_process.wait()

    except KeyboardInterrupt:
        print("\nSystem stopped by user")
    except Exception as e:
        print_error(f"System error: {e}")


if __name__ == "__main__":
    main()