"""
Debug script to understand the differences between C++ and Python implementations.
"""

import numpy as np
import trimesh
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mesh_utils import MeshUtils
from occlusal_detection import OcclusalDetection


def debug_svd_calculation():
    """Debug the SVD calculation."""
    print("=== Debugging SVD Calculation ===")

    # Load the sample mesh
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)

    print(f"Mesh loaded: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    # Get SVD directions
    x_axis, y_axis, z_axis = MeshUtils.svd_v_matrix_directions(mesh)
    center = MeshUtils.calculate_center_of_mass(mesh)

    print(f"Center of mass: {center}")
    print(f"X-axis (first principal): {x_axis}")
    print(f"Y-axis (second principal): {y_axis}")
    print(f"Z-axis (third principal): {z_axis}")

    # Check orthogonality
    print(f"X·Y dot product: {np.dot(x_axis, y_axis):.10f}")
    print(f"X·Z dot product: {np.dot(x_axis, z_axis):.10f}")
    print(f"Y·Z dot product: {np.dot(y_axis, z_axis):.10f}")

    return mesh, x_axis, y_axis, z_axis, center


def debug_transformation():
    """Debug the transformation matrix calculation."""
    print("\n=== Debugging Transformation Matrix ===")

    mesh, x_axis, y_axis, z_axis, center = debug_svd_calculation()

    # Reverse X-axis as done in C++
    x_axis_reversed = -x_axis
    print(f"X-axis after reversal: {x_axis_reversed}")

    # Calculate transformation matrix
    transform = OcclusalDetection.calculate_transformation(center, x_axis_reversed, z_axis)

    print("Transformation Matrix:")
    for i in range(4):
        for j in range(4):
            print(f"{transform[i, j]:.6f}", end="")
            if j < 3:
                print(" ", end="")
        print()

    return transform


def debug_full_algorithm():
    """Debug the full algorithm."""
    print("\n=== Debugging Full Algorithm ===")

    # Load mesh
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)

    # Run the full algorithm
    trsf_mtx = OcclusalDetection.get_auto_occlusal_view_trsf_mtx(mesh)

    if trsf_mtx is not None:
        print("Final Transformation Matrix:")
        for i in range(4):
            for j in range(4):
                print(f"{trsf_mtx[i, j]:.6f}", end="")
                if j < 3:
                    print(" ", end="")
            print()
    else:
        print("Failed to calculate transformation matrix")


def compare_with_expected():
    """Compare with expected C++ result."""
    print("\n=== Comparing with Expected C++ Result ===")

    expected_result = "../test_samples/gpj_result.txt"

    if os.path.exists(expected_result):
        with open(expected_result, 'r') as f:
            expected_lines = f.readlines()

        print("Expected C++ Result:")
        for line in expected_lines:
            print(line.strip())

    # Get our result
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)
    trsf_mtx = OcclusalDetection.get_auto_occlusal_view_trsf_mtx(mesh)

    if trsf_mtx is not None:
        print("\nPython Result:")
        for i in range(4):
            for j in range(4):
                print(f"{trsf_mtx[i, j]:.6f}", end="")
                if j < 3:
                    print(" ", end="")
            print()


if __name__ == "__main__":
    debug_svd_calculation()
    debug_transformation()
    debug_full_algorithm()
    compare_with_expected()
