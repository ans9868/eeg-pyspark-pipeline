#!/usr/bin/env python3
"""
Test runner for EEG PySpark Pipeline using pytest.

This script provides a convenient way to run tests with different configurations
and can be used both locally and in containers.
"""

import subprocess
import sys
import argparse
import os
from pathlib import Path


def run_pytest_tests(test_path="tests", verbose=False, markers=None, parallel=False, coverage=False, timeout=300):
    """
    Run pytest tests with specified options.
    
    Args:
        test_path: Path to test directory or specific test file
        verbose: Enable verbose output
        markers: Comma-separated list of pytest markers to run
        parallel: Run tests in parallel (requires pytest-xdist)
        coverage: Generate coverage report (requires pytest-cov)
        timeout: Timeout in seconds for individual tests (default: 300s = 5min)
    """
    cmd = ["python", "-m", "pytest"]
    
    # Add test path
    cmd.append(test_path)
    
    # Add verbosity
    if verbose:
        cmd.append("-v")
    else:
        cmd.append("-q")
    
    # Add markers
    if markers:
        cmd.extend(["-m", markers])
    
    # Add parallel execution
    if parallel:
        cmd.extend(["-n", "auto"])
    
    # Add coverage
    if coverage:
        cmd.extend([
            "--cov=eeg_spark_etl",
            "--cov-report=html",
            "--cov-report=term-missing"
        ])
    
    # Add timeout for individual tests (requires pytest-timeout plugin)
    if timeout:
        try:
            import pytest_timeout
            cmd.extend(["--timeout", str(timeout)])
        except ImportError:
            print(f"⚠️  Warning: pytest-timeout not found. Timeout disabled.")
    
    # Add other useful options
    cmd.extend([
        "--tb=short",  # Short traceback format
        "--strict-markers",  # Strict marker checking
        "--disable-warnings",  # Disable warnings for cleaner output
    ])
    
    print(f"🧪 Running pytest with command: {' '.join(cmd)}")
    print("=" * 80)
    
    # Run the tests
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    
    return result.returncode == 0


def run_specific_test_suite(suite_name, verbose=False, timeout=300):
    """
    Run a specific test suite.
    
    Args:
        suite_name: Name of the test suite to run
        verbose: Enable verbose output
        timeout: Timeout in seconds for individual tests
    """
    test_suites = {
        "unit": ("tests/", "unit"),
        "integration": ("tests/", "integration"), 
        "spark": ("tests/", "spark"),
        "transformers": ("tests/test_transformers.py", None),
        "data_io": ("tests/test_data_io.py", None),
        "slow": ("tests/", "slow"),
        "all": ("tests/", None)
    }
    
    if suite_name not in test_suites:
        print(f"❌ Unknown test suite: {suite_name}")
        print(f"Available suites: {', '.join(test_suites.keys())}")
        return False
    
    test_path, markers = test_suites[suite_name]
    return run_pytest_tests(test_path, verbose=verbose, markers=markers, timeout=timeout)


def main():
    """Main entry point for the test runner."""
    parser = argparse.ArgumentParser(
        description="Run EEG PySpark Pipeline tests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_tests.py                          # Run all tests
    python run_tests.py --suite unit             # Run only unit tests
    python run_tests.py --suite transformers     # Run transformer tests
    python run_tests.py --verbose                # Run with verbose output
    python run_tests.py --markers "spark and not slow"  # Run spark tests that are not slow
    python run_tests.py --coverage               # Run with coverage report
    python run_tests.py --parallel               # Run tests in parallel
        """
    )
    
    parser.add_argument(
        "--suite", "-s",
        choices=["unit", "integration", "spark", "transformers", "data_io", "slow", "all"],
        default="all",
        help="Test suite to run (default: all)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    parser.add_argument(
        "--markers", "-m",
        type=str,
        help="Pytest markers to filter tests (e.g., 'spark and not slow')"
    )
    
    parser.add_argument(
        "--parallel", "-p",
        action="store_true",
        help="Run tests in parallel (requires pytest-xdist)"
    )
    
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Generate coverage report (requires pytest-cov)"
    )
    
    parser.add_argument(
        "--test-file", "-f",
        type=str,
        help="Run specific test file"
    )
    
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=300,
        help="Timeout in seconds for individual tests (default: 300s = 5min)"
    )
    
    args = parser.parse_args()
    
    print("🚀 EEG PySpark Pipeline Test Runner")
    print("=" * 80)
    
    # Check if we're in the right directory
    if not Path("eeg_spark_etl").exists():
        print("❌ Error: eeg_spark_etl directory not found. Please run from the pipeline root directory.")
        sys.exit(1)
    
    # Check if pytest is available
    try:
        import pytest
        print(f"✅ pytest version: {pytest.__version__}")
    except ImportError:
        print("❌ Error: pytest not found. Please install pytest:")
        print("   pip install pytest")
        sys.exit(1)
    
    # Check for optional dependencies
    if args.parallel:
        try:
            import xdist
            print(f"✅ pytest-xdist available for parallel execution")
        except ImportError:
            print("⚠️  Warning: pytest-xdist not found. Parallel execution disabled.")
            args.parallel = False
    
    if args.coverage:
        try:
            import pytest_cov
            print(f"✅ pytest-cov available for coverage reporting")
        except ImportError:
            print("⚠️  Warning: pytest-cov not found. Coverage reporting disabled.")
            args.coverage = False
    
    print()
    
    # Run tests
    if args.test_file:
        # Run specific test file
        success = run_pytest_tests(
            test_path=args.test_file,
            verbose=args.verbose,
            markers=args.markers,
            parallel=args.parallel,
            coverage=args.coverage,
            timeout=args.timeout
        )
    else:
        # Run test suite
        success = run_specific_test_suite(
            suite_name=args.suite,
            verbose=args.verbose,
            timeout=args.timeout
        )
        
        # Apply additional filters if specified
        if args.markers and args.suite == "all":
            print(f"\n🔍 Applying additional marker filter: {args.markers}")
            success = run_pytest_tests(
                test_path="tests/",
                verbose=args.verbose,
                markers=args.markers,
                parallel=args.parallel,
                coverage=args.coverage,
                timeout=args.timeout
            )
    
    print("\n" + "=" * 80)
    if success:
        print("🎉 All tests passed!")
        sys.exit(0)
    else:
        print("❌ Some tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
