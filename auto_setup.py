#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automatic virtual environment setup utility
Ensures the venv exists and dependencies are installed
"""

import os
import sys
import subprocess
from pathlib import Path


def ensure_venv_setup(venv_dir="venv", requirements_file="requirements.txt", project_root=None):
    """
    Ensure virtual environment exists and dependencies are installed.
    Creates venv and installs dependencies if needed.
    
    Args:
        venv_dir (str): Name of the virtual environment directory
        requirements_file (str): Path to requirements.txt
        project_root (Path): Project root directory (auto-detected if None)
    
    Returns:
        bool: True if setup was successful, False otherwise
    """
    if project_root is None:
        project_root = Path(__file__).parent.absolute()
    
    venv_path = project_root / venv_dir
    requirements_path = project_root / requirements_file
    
    # Determine Python executable path
    if sys.platform == "win32":
        python_exe = venv_path / "Scripts" / "python.exe"
        pip_exe = venv_path / "Scripts" / "pip.exe"
    else:
        python_exe = venv_path / "bin" / "python"
        pip_exe = venv_path / "bin" / "pip"
    
    # Check if venv exists
    venv_exists = venv_path.exists() and python_exe.exists()
    
    # Check if dependencies are installed (try importing tensorflow)
    deps_installed = False
    if venv_exists:
        try:
            result = subprocess.run(
                [str(python_exe), "-c", "import tensorflow"],
                capture_output=True,
                timeout=10
            )
            deps_installed = result.returncode == 0
        except (subprocess.TimeoutExpired, Exception):
            deps_installed = False
    
    # If everything is set up, return True
    if venv_exists and deps_installed:
        return True
    
    # Setup needed
    print("="*60)
    print("Setting up virtual environment...")
    print("="*60)
    
    # Create venv if it doesn't exist
    if not venv_exists:
        print(f"Creating virtual environment at '{venv_path}'...")
        try:
            subprocess.run(
                [sys.executable, "-m", "venv", str(venv_path)],
                check=True,
                cwd=project_root
            )
            print("Virtual environment created")
        except subprocess.CalledProcessError as e:
            print(f"Failed to create virtual environment: {e}")
            return False
        except Exception as e:
            print(f"Unexpected error creating venv: {e}")
            return False
    
    # Upgrade pip
    print("Upgrading pip...")
    try:
        subprocess.run(
            [str(pip_exe), "install", "--upgrade", "pip", "setuptools", "wheel"],
            check=True,
            capture_output=True,
            cwd=project_root
        )
    except subprocess.CalledProcessError:
        print("Warning: Failed to upgrade pip, continuing anyway...")
    
    # Install dependencies
    if requirements_path.exists():
        print(f"Installing dependencies from '{requirements_file}'...")
        try:
            result = subprocess.run(
                [str(pip_exe), "install", "-r", str(requirements_path)],
                check=True,
                cwd=project_root
            )
            print("Dependencies installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"Failed to install dependencies: {e}")
            print("\nYou may need to run setup manually: ./setup.sh")
            return False
    else:
        print(f"Warning: '{requirements_file}' not found, skipping dependency installation")
    
    print("="*60)
    print("Setup complete!")
    print("="*60)
    return True


def get_venv_python(venv_dir="venv", project_root=None):
    """
    Get the Python executable path from the virtual environment.
    
    Args:
        venv_dir (str): Name of the virtual environment directory
        project_root (Path): Project root directory (auto-detected if None)
    
    Returns:
        Path: Path to Python executable, or None if not found
    """
    if project_root is None:
        project_root = Path(__file__).parent.absolute()
    
    venv_path = project_root / venv_dir
    
    if sys.platform == "win32":
        python_exe = venv_path / "Scripts" / "python.exe"
    else:
        python_exe = venv_path / "bin" / "python"
    
    if python_exe.exists():
        return python_exe
    return None


def restart_with_venv(script_path, venv_dir="venv", project_root=None):
    """
    Restart the current script using the virtual environment Python.
    This is useful when you need to switch to the venv Python after setup.
    
    Args:
        script_path (str): Path to the script to run
        venv_dir (str): Name of the virtual environment directory
        project_root (Path): Project root directory (auto-detected if None)
    """
    python_exe = get_venv_python(venv_dir, project_root)
    if python_exe is None:
        return False
    
    # Restart with venv Python
    os.execv(str(python_exe), [str(python_exe)] + sys.argv)

