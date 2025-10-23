"""
Analyze the transformation matrix calculation to understand the OpenCASCADE behavior.
"""

import numpy as np
import trimesh
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mesh_utils import MeshUtils


def analyze_transformation_calculation():
    """Analyze how the transformation matrix should be calculated."""
    print("=== Analyzing Transformation Calculation ===")

    # Load the sample mesh
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)

    # Get SVD directions
    x_axis, y_axis, z_axis = MeshUtils.svd_v_matrix_directions(mesh)
    center = MeshUtils.calculate_center_of_mass(mesh)

    print(f"Initial axes:")
    print(f"  X-axis: {x_axis}")
    print(f"  Y-axis: {y_axis}")
    print(f"  Z-axis: {z_axis}")
    print(f"  Center: {center}")

    # Expected C++ result
    expected = np.array([
        [0.995247, 0.0188934, -0.0955327, -0.640613],
        [-0.077424, -0.441509, -0.89391, 8.68557],
        [-0.0590676, 0.897058, -0.437947, -24.9106],
        [0, 0, 0, 1]
    ])

    print(f"\nExpected C++ result:")
    print(expected)

    # Try different approaches to calculate the transformation matrix

    # Approach 1: Direct matrix construction
    print(f"\n=== Approach 1: Direct Matrix Construction ===")

    # Apply corrections based on analysis
    corrected_x = -x_axis  # Reverse X-axis
    corrected_z = -z_axis  # Reverse Z-axis

    # Create transformation matrix manually
    transform1 = np.eye(4)
    transform1[:3, 0] = corrected_x  # X-axis column
    transform1[:3, 1] = y_axis       # Y-axis column
    transform1[:3, 2] = corrected_z  # Z-axis column
    transform1[:3, 3] = center       # Translation column

    print(f"Transform 1:")
    print(transform1)
    print(f"Max difference: {np.max(np.abs(transform1 - expected)):.6f}")

    # Approach 2: Different axis ordering
    print(f"\n=== Approach 2: Different Axis Ordering ===")

    # Try using the axes in different orders
    transform2 = np.eye(4)
    transform2[:3, 0] = corrected_x  # X-axis
    transform2[:3, 1] = np.cross(corrected_z, corrected_x)  # Y-axis = Z x X
    transform2[:3, 2] = corrected_z  # Z-axis
    transform2[:3, 3] = center       # Translation

    # Normalize Y-axis
    transform2[:3, 1] = transform2[:3, 1] / np.linalg.norm(transform2[:3, 1])

    print(f"Transform 2:")
    print(transform2)
    print(f"Max difference: {np.max(np.abs(transform2 - expected)):.6f}")

    # Approach 3: Try to match the expected result exactly
    print(f"\n=== Approach 3: Reverse Engineering ===")

    # Extract the rotation part from expected result
    expected_rotation = expected[:3, :3]
    expected_translation = expected[:3, 3]

    # Try to understand the relationship
    print(f"Expected rotation matrix:")
    print(expected_rotation)

    # Check if the expected axes match our corrected axes
    print(f"\nAxis matching:")
    print(f"Expected X-axis: {expected_rotation[0, :]}")
    print(f"Our corrected X-axis: {corrected_x}")
    print(f"Match: {np.allclose(expected_rotation[0, :], corrected_x, atol=1e-3)}")

    print(f"Expected Y-axis: {expected_rotation[1, :]}")
    print(f"Our Y-axis: {y_axis}")
    print(f"Match: {np.allclose(expected_rotation[1, :], y_axis, atol=1e-3)}")

    print(f"Expected Z-axis: {expected_rotation[2, :]}")
    print(f"Our corrected Z-axis: {corrected_z}")
    print(f"Match: {np.allclose(expected_rotation[2, :], corrected_z, atol=1e-3)}")

    # Check if the expected translation matches our center
    print(f"\nTranslation matching:")
    print(f"Expected translation: {expected_translation}")
    print(f"Our center: {center}")
    print(f"Match: {np.allclose(expected_translation, center, atol=1e-3)}")


if __name__ == "__main__":
    analyze_transformation_calculation()
