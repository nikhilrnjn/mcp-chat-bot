#!/usr/bin/env python3
"""
Local Setup Script for PDF QA System with MCP Server
Sets up directory structure, configuration, and validates environment
"""

import os
import json
import subprocess
import sys
from pathlib import Path
import shutil


def print_header(message):
    """Print formatted header"""
    print(f"\n{'=' * 60}")
    print(f"🔧 {message}")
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


def check_command(command):
    """Check if a command is available"""
    try:
        subprocess.run([command, "--version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def check_python_package(package):
    """Check if Python package is installed"""
    try:
        __import__(package.replace("-", "_"))
        return True
    except ImportError:
        return False


def setup_directories():
    """Create necessary directories"""
    print_step("1", "Setting up directory structure")

    directories = [
        "logs",
        "pdfs",
        "data",
        "config"
    ]

    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print_success(f"Created directory: {directory}/")


def setup_configuration():
    """Setup configuration files"""
    print_step("2", "Setting up configuration files")

    # Check if config.json already exists
    if Path("config.json").exists():
        print_warning("config.json already exists. Backing up...")
        shutil.copy("config.json", "config.json.backup")
        print_success("Backup created: config.json.backup")

    # Create default config
    default_config = {
        "mcp_server": {
            "name": "pdf-qa-enhancer",
            "version": "1.0.0",
            "host": "localhost",
            "port": 8000,
            "protocol": "websocket",
            "max_connections": 10,
            "heartbeat_interval": 30
        },
        "logging": {
            "level": "INFO",
            "format": "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
            "file_rotation": True,
            "max_file_size": "10MB",
            "backup_count": 5,
            "files": {
                "main": "logs/mcp_server.log",
                "query": "logs/query_processing.log",
                "context": "logs/context_enhancement.log",
                "api": "logs/api_integration.log",
                "performance": "logs/performance.log",
                "errors": "logs/errors.log"
            }
        },
        "enhancement": {
            "max_context_length": 4000,
            "confidence_threshold": 0.7,
            "enable_domain_knowledge": True,
            "chunk_overlap_analysis": True,
            "context_similarity_threshold": 0.8,
            "max_enhancement_time_seconds": 10
        },
        "pdf_qa_integration": {
            "wait_for_mcp_server": True,
            "mcp_timeout_seconds": 30,
            "retry_attempts": 3,
            "fallback_enabled": False
        },
        "apis": {
            "enabled": False,
            "cef_api": {
                "provider": "cef",
                "api_key": "",
                "base_url": "",
                "endpoints": {
                    "primary": "",
                    "secondary": ""
                },
                "rate_limit": 100,
                "timeout": 30,
                "retry_attempts": 2
            }
        },
        "performance": {
            "enable_metrics": True,
            "log_slow_queries": True,
            "slow_query_threshold_seconds": 2,
            "enable_profiling": False
        }
    }

    with open("config.json", "w") as f:
        json.dump(default_config, f, indent=2)

    print_success("Created config.json with default settings")


def check_system_requirements():
    """Check system requirements"""
    print_step("3", "Checking system requirements")

    requirements_met = True

    # Check Python version
    python_version = sys.version_info
    if python_version >= (3, 8):
        print_success(f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print_error(f"Python {python_version.major}.{python_version.minor} - Requires Python 3.8+")
        requirements_met = False

    # Check Docker
    if check_command("docker"):
        print_success("Docker is available")
    else:
        print_warning("Docker not found - needed for Qdrant Vector DB")
        print("  Install: https://docs.docker.com/get-docker/")
        requirements_met = False

    # Check essential Python packages
    essential_packages = [
        "numpy", "requests", "websockets", "asyncio", "pathlib"
    ]

    for package in essential_packages:
        if check_python_package(package):
            print_success(f"Package: {package}")
        else:
            print_error(f"Missing package: {package}")
            requirements_met = False

    return requirements_met


def check_optional_services():
    """Check optional services"""
    print_step("4", "Checking optional services")

    # Check Ollama
    if check_command("ollama"):
        print_success("Ollama is available")

        # Check if llama3 model is available
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if "llama3" in result.stdout:
                print_success("Llama3 model is available")
            else:
                print_warning("Llama3 model not found")
                print("  Run: ollama pull llama3")
        except subprocess.TimeoutExpired:
            print_warning("Ollama check timed out")
    else:
        print_warning("Ollama not found")
        print("  Install: https://ollama.ai/")


def setup_sample_data():
    """Setup sample data if needed"""
    print_step("5", "Setting up sample environment")

    # Check if pdfs directory has files
    pdf_files = list(Path("pdfs").glob("*.pdf"))

    if pdf_files:
        print_success(f"Found {len(pdf_files)} PDF files in pdfs/ directory")
        for pdf_file in pdf_files:
            print(f"  • {pdf_file.name}")
    else:
        print_warning("No PDF files found in pdfs/ directory")
        print("  Add your PDF files to the pdfs/ directory to get started")

    # Create sample processed_files.json if it doesn't exist
    processed_files_path = Path("processed_files.json")
    if not processed_files_path.exists():
        with open(processed_files_path, "w") as f:
            json.dump({}, f)
        print_success("Created empty processed_files.json")


def install_dependencies():
    """Install Python dependencies"""
    print_step("6", "Installing Python dependencies")

    if not Path("requirements.txt").exists():
        print_error("requirements.txt not found!")
        return False

    try:
        print("Installing dependencies... (this may take a few minutes)")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            print_success("All dependencies installed successfully")
            return True
        else:
            print_error(f"Dependency installation failed: {result.stderr}")
            return False

    except subprocess.TimeoutExpired:
        print_error("Dependency installation timed out")
        return False
    except Exception as e:
        print_error(f"Error installing dependencies: {e}")
        return False


def validate_installation():
    """Validate the installation"""
    print_step("7", "Validating installation")

    validation_passed = True

    # Check if we can import key modules
    test_imports = [
        ("fitz", "PyMuPDF"),
        ("nltk", "NLTK"),
        ("numpy", "NumPy"),
        ("qdrant_client", "Qdrant Client"),
        ("websockets", "WebSockets"),
        ("requests", "Requests")
    ]

    for module, name in test_imports:
        try:
            __import__(module)
            print_success(f"Import test: {name}")
        except ImportError as e:
            print_error(f"Import failed: {name} - {e}")
            validation_passed = False

    return validation_passed


def print_next_steps():
    """Print next steps for the user"""
    print_header("Setup Complete - Next Steps")

    print("\n🚀 To start the system:")
    print("\n1. Start Required Services:")
    print("   # Start Qdrant Vector DB")
    print("   docker run -p 6333:6333 qdrant/qdrant")
    print()
    print("   # Make sure Ollama is running with llama3")
    print("   ollama pull llama3")
    print()

    print("2. Start MCP Server (Terminal 1):")
    print("   python mcp_server.py")
    print()

    print("3. Process your PDFs (Terminal 2):")
    print("   python enhanced_pdf_qa_system.py --process")
    print()

    print("4. Test the system:")
    print("   python enhanced_pdf_qa_system.py --test-mcp")
    print("   python enhanced_pdf_qa_system.py --interactive")
    print()

    print("📁 Important files:")
    print("   • pdfs/              - Add your PDF files here")
    print("   • config.json        - System configuration")
    print("   • logs/              - System logs")
    print("   • processed_files.json - Tracks processed PDFs")
    print()

    print("🔧 Configuration:")
    print("   • Edit config.json to customize settings")
    print("   • Check logs/ directory for debugging")
    print("   • API settings in config.json (currently disabled)")


def main():
    """Main setup function"""
    print_header("PDF QA System with MCP Server - Local Setup")
    print("This script will set up your local environment")

    try:
        # Step 1: Setup directories
        setup_directories()

        # Step 2: Setup configuration
        setup_configuration()

        # Step 3: Check requirements
        if not check_system_requirements():
            print_error("System requirements not met. Please install missing components.")
            return False

        # Step 4: Check optional services
        check_optional_services()

        # Step 5: Setup sample data
        setup_sample_data()

        # Step 6: Install dependencies
        if not install_dependencies():
            print_error("Failed to install dependencies")
            return False

        # Step 7: Validate installation
        if not validate_installation():
            print_warning("Some validation checks failed, but setup may still work")

        # Print next steps
        print_next_steps()

        print_success("Setup completed successfully!")
        return True

    except KeyboardInterrupt:
        print_error("\nSetup interrupted by user")
        return False
    except Exception as e:
        print_error(f"Setup failed with error: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)