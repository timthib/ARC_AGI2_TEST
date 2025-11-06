#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARC-AGI Complete Setup Script
Run this once to set up everything automatically.

This script will:
1. Check Python version
2. Create a virtual environment if it doesn't exist
3. Install all required dependencies
4. Verify the installation

RUN THIS COMMAND FIRST: python run_me_first.py
"""

import sys
import os
import subprocess
from pathlib import Path


def check_running_from_system_python():
    """Check if we're running from system Python, not from non-existent venv"""
    python_exe = Path(sys.executable)
    project_root = Path(__file__).parent.absolute()
    venv_path = project_root / "venv"
    
    # If we're trying to use venv Python but venv doesn't exist, warn user
    if "venv" in str(python_exe) and not venv_path.exists():
        print("="*70)
        print("IMPORTANT: Wrong Python!")
        print("="*70)
        print()
        print("You're trying to run this script with the virtual environment Python,")
        print("but the virtual environment doesn't exist yet!")
        print()
        print("This script needs to be run with your SYSTEM Python first,")
        print("so it can CREATE the virtual environment.")
        print()
        print("Correct way to run:")
        print(f"   python {Path(__file__).name}")
        print("   OR")
        print(f"   python3 {Path(__file__).name}")
        print()
        print("Don't use:")
        print(f"   venv/bin/python {Path(__file__).name}  (venv doesn't exist yet)")
        print()
        sys.exit(1)
    
    return True


def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 9):
        print("Error: Python 3.9 or higher is required.")
        print(f"   Current version: {sys.version}")
        return False
    print(f"Python version: {sys.version.split()[0]}")
    return True


def get_python_version_string(python_exe):
    """Get Python version string from a Python executable"""
    try:
        result = subprocess.run(
            [str(python_exe), "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, Exception):
        pass
    return None


def check_venv_python_version(venv_python_exe, current_version):
    """Check if venv Python version matches current Python version"""
    venv_version_str = get_python_version_string(venv_python_exe)
    current_version_str = f"Python {current_version.major}.{current_version.minor}.{current_version.micro}"
    
    if venv_version_str:
        # Extract version numbers for comparison
        try:
            venv_parts = venv_version_str.replace("Python ", "").split(".")
            current_parts = [current_version.major, current_version.minor, current_version.micro]
            
            # Compare major and minor versions
            if len(venv_parts) >= 2 and len(current_parts) >= 2:
                venv_major, venv_minor = int(venv_parts[0]), int(venv_parts[1])
                current_major, current_minor = current_parts[0], current_parts[1]
                
                if venv_major != current_major or venv_minor != current_minor:
                    print("WARNING: Python version mismatch detected!")
                    print(f"   Current Python: {current_version_str}")
                    print(f"   venv Python: {venv_version_str}")
                    print()
                    print("   This can cause compatibility issues.")
                    print("   To fix this:")
                    print("   1. Delete the old venv: rm -rf venv")
                    print("   2. Re-run this script with your desired Python version")
                    print("   3. Or use: python3.12 run_me_first.py")
                    print()
                    return False
        except (ValueError, IndexError):
            # If version parsing fails, just show a warning
            pass
    
    return True


def setup():
    """
    Set up the entire project environment.
    This function handles everything automatically.
    
    Returns:
        bool: True if setup was successful, False otherwise
    """
    print("="*70)
    print("ARC-AGI COMPLETE SETUP")
    print("="*70)
    print()
    
    # Check if we're running from system Python (not non-existent venv)
    check_running_from_system_python()
    
    # Get project root
    project_root = Path(__file__).parent.absolute()
    venv_dir = "venv"
    venv_path = project_root / venv_dir
    requirements_file = project_root / "requirements.txt"
    
    # Check Python version
    print("Step 1: Checking Python version...")
    if not check_python_version():
        return False
    print()
    
    # Check if venv exists
    print("Step 2: Checking virtual environment...")
    if sys.platform == "win32":
        python_exe = venv_path / "Scripts" / "python.exe"
        pip_exe = venv_path / "Scripts" / "pip.exe"
    else:
        python_exe = venv_path / "bin" / "python"
        pip_exe = venv_path / "bin" / "pip"
    
    venv_exists = venv_path.exists() and python_exe.exists()
    
    if venv_exists:
        print(f"Virtual environment found at: {venv_path}")
        # Check Python version compatibility
        if not check_venv_python_version(python_exe, sys.version_info):
            print()
            print("Setup aborted due to Python version mismatch.")
            print("   Please fix the issue above and re-run the script.")
            return False
    else:
        print(f"Virtual environment not found, will create it...")
    print()
    
    # Create venv if needed
    if not venv_exists:
        print("Step 3: Creating virtual environment...")
        try:
            print(f"   Creating venv at: {venv_path}")
            result = subprocess.run(
                [sys.executable, "-m", "venv", str(venv_path)],
                cwd=project_root,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                print(f"Failed to create virtual environment:")
                print(f"   {result.stderr}")
                return False
            
            print("Virtual environment created successfully")
            print()
            
            # Re-check paths after creation
            if sys.platform == "win32":
                python_exe = venv_path / "Scripts" / "python.exe"
                pip_exe = venv_path / "Scripts" / "pip.exe"
            else:
                python_exe = venv_path / "bin" / "python"
                pip_exe = venv_path / "bin" / "pip"
            
            if not python_exe.exists():
                print(f"Python executable not found at: {python_exe}")
                return False
        except Exception as e:
            print(f"Error creating virtual environment: {e}")
            return False
    else:
        print("Step 3: Virtual environment already exists, skipping creation")
        print()
    
    # Upgrade pip
    print("Step 4: Upgrading pip, setuptools, and wheel...")
    try:
        result = subprocess.run(
            [str(pip_exe), "install", "--upgrade", "pip", "setuptools", "wheel", "--quiet"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode != 0:
            print(f"Warning: Failed to upgrade pip (continuing anyway)")
            print(f"   {result.stderr}")
        else:
            print("pip upgraded successfully")
    except subprocess.TimeoutExpired:
        print("Warning: pip upgrade timed out (continuing anyway)")
    except Exception as e:
        print(f"Warning: Error upgrading pip: {e} (continuing anyway)")
    print()
    
    # Check if dependencies are installed
    print("Step 5: Checking dependencies...")
    try:
        result = subprocess.run(
            [str(python_exe), "-c", "import tensorflow; import numpy; import matplotlib; print('OK')"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=10
        )
        deps_installed = result.returncode == 0 and "OK" in result.stdout
    except (subprocess.TimeoutExpired, Exception):
        deps_installed = False
    
    if deps_installed:
        print("All dependencies are already installed")
        print()
        return True
    
    # Install dependencies
    if not requirements_file.exists():
        print(f"Error: requirements.txt not found at: {requirements_file}")
        return False
    
    print("Step 6: Installing dependencies from requirements.txt...")
    print(f"   This may take a few minutes...")
    print()
    
    try:
        result = subprocess.run(
            [str(pip_exe), "install", "-r", str(requirements_file)],
            cwd=project_root,
            text=True
        )
        
        if result.returncode != 0:
            print(f"Failed to install dependencies")
            print(f"   Exit code: {result.returncode}")
            return False
        
        print("Dependencies installed successfully")
        print()
    except Exception as e:
        print(f"Error installing dependencies: {e}")
        return False
    
    # Verify installation
    print("Step 7: Verifying installation...")
    try:
        # Suppress TensorFlow warnings during verification
        verify_cmd = (
            "import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'; "
            "import tensorflow as tf; import numpy; import matplotlib; "
            "import seaborn; import pandas; print('All packages imported successfully')"
        )
        result = subprocess.run(
            [str(python_exe), "-c", verify_cmd],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            print(result.stdout.strip())
            print()
        else:
            print("Warning: Verification check had issues:")
            print(result.stderr)
            print()
    except Exception as e:
        print(f"Warning: Could not verify installation: {e}")
        print()
    
    return True


def main():
    """Main entry point"""
    try:
        success = setup()
        
        if success:
            print("="*70)
            print("SETUP COMPLETE!")
            print("="*70)
            print()
            print("Your environment is ready!")
            print()
            print("Next steps:")
            print("  1. Run training scripts:")
            print("     python train_script.py")
            print("     python train_12x12.py")
            print("     python heuristic_1.py")
            print()
            print("  2. Or activate the venv manually:")
            if sys.platform == "win32":
                print("     venv\\Scripts\\activate")
            else:
                print("     source venv/bin/activate")
            print()
            sys.exit(0)
        else:
            print("="*70)
            print("SETUP FAILED")
            print("="*70)
            print()
            print("Please check the error messages above.")
            print("If the error persists, you can also try:")
            if sys.platform == "win32":
                print("   setup.bat")
            else:
                print("   ./setup.sh")
            print()
            sys.exit(1)
            
    except KeyboardInterrupt:
        print()
        print()
        print("Setup interrupted by user")
        print()
        sys.exit(1)
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
