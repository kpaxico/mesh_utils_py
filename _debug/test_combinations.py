"""
Test different axis combinations to find the correct transformation.
"""

import numpy as np
import trimesh
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mesh_utils import MeshUtils
from occlusal_detection import OcclusalDetection


def test_axis_combinations():
    """Test different combinations of axes to find the correct transformation."""
    print("=== Testing Axis Combinations ===")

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

    # Expected C++ result
    expected = np.array([
        [0.995247, 0.0188934, -0.0955327, -0.640613],
        [-0.077424, -0.441509, -0.89391, 8.68557],
        [-0.0590676, 0.897058, -0.437947, -24.9106],
        [0, 0, 0, 1]
    ])

    print(f"\nExpected C++ result:")
    print(expected)

    # Test different combinations
    combinations = [
        ("Original", x_axis, y_axis, z_axis),
        ("X reversed", -x_axis, y_axis, z_axis),
        ("Y reversed", x_axis, -y_axis, z_axis),
        ("Z reversed", x_axis, y_axis, -z_axis),
        ("X and Y reversed", -x_axis, -y_axis, z_axis),
        ("X and Z reversed", -x_axis, y_axis, -z_axis),
        ("Y and Z reversed", x_axis, -y_axis, -z_axis),
        ("All reversed", -x_axis, -y_axis, -z_axis),
    ]

    best_match = None
    best_score = float('inf')

    for name, test_x, test_y, test_z in combinations:
        try:
            transform = OcclusalDetection.calculate_transformation(center, test_x, test_z)

            # Calculate difference
            diff = np.abs(transform - expected)
            max_diff = np.max(diff)

            print(f"\n{name}:")
            print(f"  Max difference: {max_diff:.6f}")
            if max_diff < 0.1:  # Close match
                print(f"  *** CLOSE MATCH ***")
                print(f"  Transformation:")
                for i in range(4):
                    for j in range(4):
                        print(f"{transform[i, j]:.6f}", end="")
                        if j < 3:
                            print(" ", end="")
                    print()

            if max_diff < best_score:
                best_score = max_diff
                best_match = (name, test_x, test_y, test_z, transform)

        except Exception as e:
            print(f"{name}: Error - {e}")

    print(f"\nBest match: {best_match[0]} with max difference {best_score:.6f}")

    if best_score < 0.1:
        print("Found a close match! This is likely the correct combination.")
    else:
        print("No close match found. The transformation might be more complex.")


if __name__ == "__main__":
    test_axis_combinations()
