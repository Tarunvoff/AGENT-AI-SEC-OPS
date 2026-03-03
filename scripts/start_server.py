"""
Start the AISecOps Enterprise Backend Server
"""
import subprocess
import sys
from pathlib import Path

# Change to aisecops directory
aisecops_dir = Path(__file__).parent
print(f"Starting server from: {aisecops_dir}")

# Start uvic orn
cmd = [
    sys.executable,
    "-m",
    "uvicorn",
    "backend.enterprise_api:app",
    "--reload",
    "--port",
    "8000",
    "--host",
    "0.0.0.0"
]

print(f"Command: {' '.join(cmd)}")
print("\nServer starting...")
print("="*70)
print("  AISecOps Enterprise Backend")
print("="*70)
print("\nEndpoints:")
print("  - API Documentation: http://localhost:8000/docs")
print("  - Alternative Docs:  http://localhost:8000/redoc")  
print("  - Health Check:      http://localhost:8000/health")
print("\nPress Ctrl+C to stop the server\n")
print("="*70)

try:
    subprocess.run(cmd, cwd=aisecops_dir, check=True)
except KeyboardInterrupt:
    print("\n\nServer stopped by user")
except Exception as e:
    print(f"\n\nError starting server: {e}")
    sys.exit(1)
