"""
Quick test runner for StandardScaler transformer.
Run this script to test the StandardScaler functionality with dummy data.
"""

import sys
import os
from pathlib import Path

# Add the parent directory to Python path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

# Import and run the manual test
from test_standard_scaler_transformer import run_manual_test

if __name__ == "__main__":
    print("🚀 Starting StandardScaler Transformer Test...")
    print("=" * 60)
    
    try:
        run_manual_test()
        print("\n" + "=" * 60)
        print("🎉 All tests passed! StandardScaler is working correctly.")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
