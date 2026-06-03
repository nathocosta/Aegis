import os
import sys
import subprocess

# Get the path to this script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(BASE_DIR, ".venv")

# Detect the correct python executable path inside the virtual environment
if sys.platform == "win32":
    VENV_PYTHON = os.path.join(VENV_DIR, "Scripts", "python.exe")
else:
    VENV_PYTHON = os.path.join(VENV_DIR, "bin", "python")

def main():
    # If we are not running inside the virtual environment python, respawn the script using it
    if os.path.abspath(sys.executable) != os.path.abspath(VENV_PYTHON):
        if not os.path.exists(VENV_PYTHON):
            print("Virtual environment not found. Creating it...")
            subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
            print("Installing dependencies...")
            subprocess.run([VENV_PYTHON, "-m", "pip", "install", "--upgrade", "pip"], check=True)
            subprocess.run([VENV_PYTHON, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
            print("Setup complete!")
        
        print(f"Restarting script inside virtual environment: {VENV_PYTHON}...")
        # Run the same script but with virtual environment's python
        result = subprocess.run([VENV_PYTHON] + sys.argv)
        sys.exit(result.returncode)

    # Now we are running inside the venv!
    import uvicorn
    import webbrowser
    from threading import Timer
    
    print("\n" + "="*60)
    print("  Real-time Transaction Anomaly Detection Dashboard - AEGIS")
    print("="*60)
    print("Starting FastAPI Application Server...")
    
    def open_browser():
        print("Opening dashboard in web browser: http://127.0.0.1:8000")
        webbrowser.open("http://127.0.0.1:8000")
        
    # Open browser after 2.5 seconds to allow uvicorn server to start
    Timer(2.5, open_browser).start()
    
    # Run uvicorn server
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    main()
