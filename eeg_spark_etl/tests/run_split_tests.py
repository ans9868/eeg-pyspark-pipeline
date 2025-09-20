#!/usr/bin/env python3
"""
Test runner for split functionality tests.
"""

import subprocess
import sys
from pathlib import Path

def run_test(test_file: str):
    """Run a specific test file."""
    print(f"🧪 Running {test_file}...")
    print("=" * 60)
    
    try:
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=False, 
                              text=True, 
                              cwd=Path(__file__).parent)
        
        if result.returncode == 0:
            print(f"✅ {test_file} passed!")
        else:
            print(f"❌ {test_file} failed!")
            return False
            
    except Exception as e:
        print(f"❌ Error running {test_file}: {e}")
        return False
    
    print()
    return True

def main():
    """Run all split functionality tests."""
    print("🚀 Running Split Functionality Tests...")
    print("=" * 60)
    
    tests = [
        "test_dummy_split_functionality.py",
        "test_train_test_split.py"
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if run_test(test):
            passed += 1
    
    print("=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
