"""
Analysis of the C++ transformation to understand the correct orientation corrections.
"""

import numpy as np
import trimesh
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mesh_utils import MeshUtils
from occlusal_detection import OcclusalDetection


def analyze_cpp_transformation():
    """Analyze the C++ transformation to understand the correct corrections."""
    print("=== Analyzing C++ Transformation ===")

    # Load the sample mesh
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)

    # Get SVD directions
    x_axis, y_axis, z_axis = MeshUtils.svd_v_matrix_directions(mesh)
    center = MeshUtils.calculate_center_of_mass(mesh)

    print(f"Initial SVD axes:")
    print(f"  X-axis: {x_axis}")
    print(f"  Y-axis: {y_axis}")
    print(f"  Z-axis: {z_axis}")

    # Expected C++ result
    expected = np.array([
        [0.995247, 0.0188934, -0.0955327, -0.640613],
        [-0.077424, -0.441509, -0.89391, 8.68557],
        [-0.0590676, 0.897058, -0.437947, -24.9106],
        [0, 0, 0, 1]
    ])

    print(f"\nExpected C++ transformation matrix:")
    print(expected)

    # Extract the rotation part (first 3x3)
    expected_rotation = expected[:3, :3]
    expected_translation = expected[:3, 3]

    print(f"\nExpected rotation matrix:")
    print(expected_rotation)

    print(f"\nExpected translation:")
    print(expected_translation)

    # Analyze the relationship
    print(f"\nAnalysis:")
    print(f"Row 1 (X-axis in world): {expected_rotation[0, :]}")
    print(f"Row 2 (Y-axis in world): {expected_rotation[1, :]}")
    print(f"Row 3 (Z-axis in world): {expected_rotation[2, :]}")

    # Compare with our initial axes
    print(f"\nComparison with initial axes:")
    print(f"Our X-axis: {x_axis}")
    print(f"Our Y-axis: {y_axis}")
    print(f"Our Z-axis: {z_axis}")

    # Check if the expected axes match our axes (possibly with sign changes)
    print(f"\nSign analysis:")
    print(f"Expected X-axis vs our X-axis: {np.allclose(expected_rotation[0, :], x_axis, atol=1e-3)}")
    print(f"Expected X-axis vs our -X-axis: {np.allclose(expected_rotation[0, :], -x_axis, atol=1e-3)}")
    print(f"Expected Y-axis vs our Y-axis: {np.allclose(expected_rotation[1, :], y_axis, atol=1e-3)}")
    print(f"Expected Y-axis vs our -Y-axis: {np.allclose(expected_rotation[1, :], -y_axis, atol=1e-3)}")
    print(f"Expected Z-axis vs our Z-axis: {np.allclose(expected_rotation[2, :], z_axis, atol=1e-3)}")
    print(f"Expected Z-axis vs our -Z-axis: {np.allclose(expected_rotation[2, :], -z_axis, atol=1e-3)}")

    # Check if expected axes match combinations of our axes
    print(f"\nAxis combination analysis:")
    print(f"Expected X-axis vs our Y-axis: {np.allclose(expected_rotation[0, :], y_axis, atol=1e-3)}")
    print(f"Expected X-axis vs our Z-axis: {np.allclose(expected_rotation[0, :], z_axis, atol=1e-3)}")
    print(f"Expected Y-axis vs our X-axis: {np.allclose(expected_rotation[1, :], x_axis, atol=1e-3)}")
    print(f"Expected Y-axis vs our Z-axis: {np.allclose(expected_rotation[1, :], z_axis, atol=1e-3)}")
    print(f"Expected Z-axis vs our X-axis: {np.allclose(expected_rotation[2, :], x_axis, atol=1e-3)}")
    print(f"Expected Z-axis vs our Y-axis: {np.allclose(expected_rotation[2, :], y_axis, atol=1e-3)}")


if __name__ == "__main__":
    analyze_cpp_transformation()
