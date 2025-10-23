"""
Debug script to understand why orientation corrections aren't being applied.
"""

import numpy as np
import trimesh
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mesh_utils import MeshUtils
from occlusal_detection import OcclusalDetection


def debug_orientation_checks():
    """Debug the orientation check functions."""
    print("=== Debugging Orientation Checks ===")

    # Load the sample mesh
    sample_stl = "../test_samples/gjp.stl"
    mesh = trimesh.load(sample_stl)

    print(f"Mesh loaded: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    # Get SVD directions
    x_axis, y_axis, z_axis = MeshUtils.svd_v_matrix_directions(mesh)
    center = MeshUtils.calculate_center_of_mass(mesh)

    print(f"Initial axes:")
    print(f"  X-axis: {x_axis}")
    print(f"  Y-axis: {y_axis}")
    print(f"  Z-axis: {z_axis}")
    print(f"  Center: {center}")

    # Reverse X-axis initially (as done in C++)
    x_axis = -x_axis
    print(f"After X reversal: {x_axis}")

    # Create initial transformation
    transform = OcclusalDetection.calculate_transformation(center, x_axis, z_axis)

    # Apply transformation to mesh
    transformed_vertices = (transform[:3, :3] @ mesh.vertices.T + transform[:3, 3:4]).T
    transformed_mesh = trimesh.Trimesh(vertices=transformed_vertices, faces=mesh.faces)

    print(f"\nTransformed mesh bounds:")
    print(f"  X: [{np.min(transformed_mesh.vertices[:, 0]):.3f}, {np.max(transformed_mesh.vertices[:, 0]):.3f}]")
    print(f"  Y: [{np.min(transformed_mesh.vertices[:, 1]):.3f}, {np.max(transformed_mesh.vertices[:, 1]):.3f}]")
    print(f"  Z: [{np.min(transformed_mesh.vertices[:, 2]):.3f}, {np.max(transformed_mesh.vertices[:, 2]):.3f}]")

    # Check Y-axis orientation
    print(f"\nChecking Y-axis orientation...")
    is_y_rev = OcclusalDetection.is_y_reversed(transformed_mesh)
    print(f"Y-axis reversed: {is_y_rev}")

    if is_y_rev:
        x_axis = -x_axis
        print(f"After Y correction: {x_axis}")
        transform = OcclusalDetection.calculate_transformation(center, x_axis, z_axis)
        transformed_vertices = (transform[:3, :3] @ mesh.vertices.T + transform[:3, 3:4]).T
        transformed_mesh = trimesh.Trimesh(vertices=transformed_vertices, faces=mesh.faces)

    # Check Z-axis orientation
    print(f"\nChecking Z-axis orientation...")
    is_z_rev = OcclusalDetection.is_z_reversed(transformed_mesh)
    print(f"Z-axis reversed: {is_z_rev}")

    if is_z_rev:
        z_axis = -z_axis
        x_axis = -x_axis
        print(f"After Z correction - X: {x_axis}, Z: {z_axis}")

    # Final transformation
    final_transform = OcclusalDetection.calculate_transformation(center, x_axis, z_axis)

    print(f"\nFinal transformation matrix:")
    for i in range(4):
        for j in range(4):
            print(f"{final_transform[i, j]:.6f}", end="")
            if j < 3:
                print(" ", end="")
        print()

    # Compare with expected
    expected = np.array([
        [0.995247, 0.0188934, -0.0955327, -0.640613],
        [-0.077424, -0.441509, -0.89391, 8.68557],
        [-0.0590676, 0.897058, -0.437947, -24.9106],
        [0, 0, 0, 1]
    ])

    print(f"\nExpected C++ result:")
    for i in range(4):
        for j in range(4):
            print(f"{expected[i, j]:.6f}", end="")
            if j < 3:
                print(" ", end="")
        print()


if __name__ == "__main__":
    debug_orientation_checks()
