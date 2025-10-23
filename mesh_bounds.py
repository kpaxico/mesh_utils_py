"""
Mesh bounds utilities for geometric calculations.
Based on the C++ implementation in mesh_utils_cpp.
"""

import numpy as np
import trimesh
from typing import Tuple


class MeshBounds:
    """Class for handling mesh bounding box operations and geometric calculations."""

    def __init__(self, x_min: float = 0, x_max: float = 0, y_min: float = 0, y_max: float = 0,
                 z_min: float = 0, z_max: float = 0):
        """
        Initialize mesh bounds.

        Args:
            x_min, x_max: X-axis bounds
            y_min, y_max: Y-axis bounds
            z_min, z_max: Z-axis bounds
        """
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max

    @staticmethod
    def bounds(mesh: trimesh.Trimesh) -> 'MeshBounds':
        """
        Calculates the bounds of a given mesh.
        Equivalent to MeshBounds::bounds in C++.

        Args:
            mesh: Trimesh object

        Returns:
            MeshBounds object with calculated bounds
        """
        if mesh is None or len(mesh.vertices) == 0:
            return MeshBounds()

        vertices = mesh.vertices
        x_min, x_max = np.min(vertices[:, 0]), np.max(vertices[:, 0])
        y_min, y_max = np.min(vertices[:, 1]), np.max(vertices[:, 1])
        z_min, z_max = np.min(vertices[:, 2]), np.max(vertices[:, 2])

        return MeshBounds(x_min, x_max, y_min, y_max, z_min, z_max)

    def min_point(self) -> np.ndarray:
        """Returns the minimum point of the bounding box."""
        return np.array([self.x_min, self.y_min, self.z_min])

    def max_point(self) -> np.ndarray:
        """Returns the maximum point of the bounding box."""
        return np.array([self.x_max, self.y_max, self.z_max])

    def center(self) -> np.ndarray:
        """Returns the center point of the bounding box."""
        return (self.min_point() + self.max_point()) / 2

    def x_domain(self, x_norm: float) -> float:
        """Returns the x domain value scaled by the normalization factor."""
        return (self.x_max - self.x_min) * x_norm

    def y_domain(self, y_norm: float) -> float:
        """Returns the y domain value scaled by the normalization factor."""
        return (self.y_max - self.y_min) * y_norm

    def z_domain(self, z_norm: float) -> float:
        """Returns the z domain value scaled by the normalization factor."""
        return (self.z_max - self.z_min) * z_norm

    def domain(self, x_norm: float, y_norm: float, z_norm: float) -> np.ndarray:
        """Returns a point in the domain defined by the normalization factors for x, y, z."""
        return self.min_point() + np.array([self.x_domain(x_norm), self.y_domain(y_norm), self.z_domain(z_norm)])

    def occlusal_anterior_inter(self, factor: float = 0.5) -> np.ndarray:
        """Returns a point interpolated along the occlusal anterior edge."""
        return self.domain(factor, 0, 0)

    def occlusal_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the occlusal direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Occlusal direction is typically along Z-axis (upward)
        occlusal_dir = np.array([0, 0, 1])
        plane_point = self.domain(abs(occlusal_dir[0]) * norm, abs(occlusal_dir[1]) * norm, abs(occlusal_dir[2]) * norm)
        return plane_point, occlusal_dir

    def apical_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the apical direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Apical direction is typically opposite to Z-axis (downward)
        apical_dir = np.array([0, 0, -1])
        plane_point = self.domain(abs(apical_dir[0]) * (1 - norm), abs(apical_dir[1]) * (1 - norm), abs(apical_dir[2]) * (1 - norm))
        return plane_point, apical_dir

    def left_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the left direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Left direction is typically along negative Y-axis
        left_dir = np.array([0, -1, 0])
        plane_point = self.domain(abs(left_dir[0]) * norm, abs(left_dir[1]) * norm, abs(left_dir[2]) * norm)
        return plane_point, left_dir

    def right_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the right direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Right direction is typically along positive Y-axis
        right_dir = np.array([0, 1, 0])
        plane_point = self.domain(abs(right_dir[0]) * (1 - norm), abs(right_dir[1]) * (1 - norm), abs(right_dir[2]) * (1 - norm))
        return plane_point, right_dir

    def anterior_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the anterior direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Anterior direction is typically along positive X-axis
        anterior_dir = np.array([1, 0, 0])
        plane_point = self.domain(abs(anterior_dir[0]) * norm, abs(anterior_dir[1]) * norm, abs(anterior_dir[2]) * norm)
        return plane_point, anterior_dir

    def posterior_cutter(self, norm: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the posterior direction at the specified normalization factor.
        Returns (plane_point, plane_normal).
        """
        # Posterior direction is typically along negative X-axis
        posterior_dir = np.array([-1, 0, 0])
        plane_point = self.domain(abs(posterior_dir[0]) * (1 - norm), abs(posterior_dir[1]) * (1 - norm), abs(posterior_dir[2]) * (1 - norm))
        return plane_point, posterior_dir

    def medial_cutter(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a cutting plane in the medial (left) direction at the midpoint.
        Returns (plane_point, plane_normal).
        """
        # Medial direction is typically along negative Y-axis
        medial_dir = np.array([0, -1, 0])
        plane_point = self.domain(0.5, 0, 0.5)
        return plane_point, medial_dir
