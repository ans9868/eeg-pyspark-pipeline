#!/usr/bin/env python3
"""
Test runner for ANOVA F-test transformer tests.
Runs all ANOVA F-test related tests in sequence.
"""

import sys
import subprocess
from pathlib import Path

def run_test(test_file):
    """Run a single test file and return success status."""
    print(f"\n{'='*60}")
    print(f"🧪 Running: {test_file}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([
            sys.executable, test_file
        ], capture_output=True, text=True, timeout=300)  # 5 minute timeout
        
        if result.returncode == 0:
            print(f"✅ {test_file} PASSED")
            print("STDOUT:")
            print(result.stdout)
            return True
        else:
            print(f"❌ {test_file} FAILED")
            print("STDOUT:")
            print(result.stdout)
            print("STDERR:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {test_file} TIMED OUT")
        return False
    except Exception as e:
        print(f"💥 {test_file} ERROR: {e}")
        return False

def main():
    """Run all ANOVA F-test tests."""
    
    print("🧪 ANOVA F-test Transformer Test Suite")
    print("=" * 60)
    
    # Get the directory containing this script
    test_dir = Path(__file__).parent
    
    # Define test files in order of complexity
    test_files = [
        "test_anova_f_test_simple.py",
        "test_anova_f_test_modes.py", 
        "test_anova_f_test_transformer.py"
    ]
    
    # Run tests
    results = []
    for test_file in test_files:
        test_path = test_dir / test_file
        if test_path.exists():
            success = run_test(str(test_path))
            results.append((test_file, success))
        else:
            print(f"⚠️  Test file not found: {test_file}")
            results.append((test_file, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = 0
    total = len(results)
    
    for test_file, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {test_file:30}: {status}")
        if success:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All ANOVA F-test tests passed!")
        return 0
    else:
        print("💥 Some tests failed!")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
