"""
Test script for validating Python implementation against C++ results.
Based on the test_occlusal.bat script from mesh_utils_cpp.
"""

import os
import sys
import numpy as np
import subprocess
from pathlib import Path


def run_python_test():
    """Run the Python implementation test."""
    print("Testing Python Occlusal View Transformation Matrix Calculation")
    print("=" * 60)

    # Check if sample files exist
    sample_stl = "../test_samples/gjp.stl"
    expected_result = "../test_samples/gpj_result.txt"

    if not os.path.exists(sample_stl):
        print(f"Error: Sample STL file not found at {sample_stl}")
        return False

    if not os.path.exists(expected_result):
        print(f"Error: Expected result file not found at {expected_result}")
        return False

    # Run the Python application
    print("Running Python application...")
    output_file = "test_output_python.txt"

    try:
        # Run the main.py script
        result = subprocess.run([
            sys.executable, "../main.py", "calcJawOcclusalViewTrsfMtx",
            sample_stl, output_file
        ], capture_output=True, text=True, cwd=os.getcwd())

        if result.returncode != 0:
            print(f"Error: Python application failed to run")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            return False

        print("Python application completed successfully")

        # Compare the output with expected result
        print("Comparing results...")

        if not os.path.exists(output_file):
            print(f"Error: Output file {output_file} was not created")
            return False

        # Read expected and actual results
        with open(expected_result, 'r') as f:
            expected_lines = f.readlines()

        with open(output_file, 'r') as f:
            actual_lines = f.readlines()

        # Compare matrices
        if len(expected_lines) != len(actual_lines):
            print("FAILURE: Number of lines doesn't match!")
            print(f"Expected: {len(expected_lines)} lines")
            print(f"Actual: {len(actual_lines)} lines")
            return False

        tolerance = 1e-6
        differences = []

        for i, (expected_line, actual_line) in enumerate(zip(expected_lines, actual_lines)):
            expected_values = expected_line.strip().split()
            actual_values = actual_line.strip().split()

            if len(expected_values) != len(actual_values):
                differences.append(f"Line {i+1}: Different number of values")
                continue

            for j, (exp_val, act_val) in enumerate(zip(expected_values, actual_values)):
                try:
                    exp_num = float(exp_val)
                    act_num = float(act_val)

                    if abs(exp_num - act_num) > tolerance:
                        differences.append(f"Line {i+1}, Column {j+1}: Expected {exp_num}, Got {act_num}")
                except ValueError:
                    if exp_val != act_val:
                        differences.append(f"Line {i+1}, Column {j+1}: Expected '{exp_val}', Got '{act_val}'")

        if differences:
            print("FAILURE: Transformation matrix does not match expected result!")
            print()
            print("Expected:")
            for line in expected_lines:
                print(line.strip())
            print()
            print("Actual:")
            for line in actual_lines:
                print(line.strip())
            print()
            print("Differences:")
            for diff in differences[:10]:  # Show first 10 differences
                print(f"  {diff}")
            if len(differences) > 10:
                print(f"  ... and {len(differences) - 10} more differences")

            # Clean up
            if os.path.exists(output_file):
                os.remove(output_file)
            return False
        else:
            print("SUCCESS: Transformation matrix matches expected result!")

            # Clean up
            if os.path.exists(output_file):
                os.remove(output_file)
            return True

    except Exception as e:
        print(f"Error running test: {e}")
        return False


def run_direct_comparison():
    """Run a direct comparison using the Python classes."""
    print("\nRunning Direct Python Implementation Test")
    print("=" * 50)

    try:
        # Add parent directory to path to import modules
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, parent_dir)

        from main import load_stl_mesh
        from occlusal_detection import OcclusalDetection

        # Load the sample mesh
        sample_stl = "../test_samples/gjp.stl"
        mesh = load_stl_mesh(sample_stl)

        print(f"Loaded mesh with {len(mesh.vertices)} points and {len(mesh.faces)} faces")

        # Calculate transformation matrix
        trsf_mtx = OcclusalDetection.get_auto_occlusal_view_trsf_mtx(mesh)

        if trsf_mtx is None:
            print("Error: Failed to calculate transformation matrix")
            return False

        print("Transformation Matrix:")
        for i in range(4):
            for j in range(4):
                print(f"{trsf_mtx[i, j]:.6f}", end="")
                if j < 3:
                    print(" ", end="")
            print()

        return True

    except Exception as e:
        print(f"Error in direct comparison: {e}")
        return False


def main():
    """Main test function."""
    print("Mesh Utils Python Implementation Test")
    print("=" * 40)

    # Change to the script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    # Run tests
    success1 = run_python_test()
    success2 = run_direct_comparison()

    if success1 and success2:
        print("\n" + "=" * 40)
        print("ALL TESTS PASSED!")
        print("Python implementation matches C++ results.")
        return 0
    else:
        print("\n" + "=" * 40)
        print("TESTS FAILED!")
        print("Python implementation does not match C++ results.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
