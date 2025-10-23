"""
Curve and slicer utilities for geometric operations.
Based on the C++ implementation in mesh_utils_cpp.
"""

import numpy as np
import trimesh
from typing import List, Optional, Tuple
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d


class CurveUtils:
    """Utility class for curve operations."""

    @staticmethod
    def longest_curve(curves: List[np.ndarray]) -> Optional[np.ndarray]:
        """
        Finds the longest curve from a list of curves.
        Equivalent to CurveUtils::longest in C++.

        Args:
            curves: List of curve point arrays

        Returns:
            Longest curve as numpy array, or None if empty
        """
        if not curves:
            return None

        longest_curve = None
        max_length = 0

        for curve in curves:
            if len(curve) < 2:
                continue

            # Calculate curve length
            curve_length = 0
            for i in range(len(curve) - 1):
                curve_length += np.linalg.norm(curve[i + 1] - curve[i])

            if curve_length > max_length:
                max_length = curve_length
                longest_curve = curve

        return longest_curve

    @staticmethod
    def points_on_curve(curve: np.ndarray, num_points: int) -> np.ndarray:
        """
        Generates points along a curve.
        Equivalent to CurveUtils::pointsOnCurve in C++.

        Args:
            curve: Curve points as numpy array
            num_points: Number of points to generate

        Returns:
            Array of points along the curve
        """
        if curve is None or len(curve) < 2:
            return np.array([])

        if len(curve) == 2:
            # Simple linear interpolation for two points
            t = np.linspace(0, 1, num_points)
            return np.array([curve[0] + t[i] * (curve[1] - curve[0]) for i in range(num_points)])

        # Calculate cumulative distances along the curve
        distances = [0]
        for i in range(1, len(curve)):
            distances.append(distances[-1] + np.linalg.norm(curve[i] - curve[i-1]))

        distances = np.array(distances)
        total_length = distances[-1]

        if total_length == 0:
            return np.array([curve[0]] * num_points)

        # Normalize distances
        distances = distances / total_length

        # Generate parameter values
        t_values = np.linspace(0, 1, num_points)

        # Interpolate points
        interpolated_points = []
        for t in t_values:
            # Find the segment containing this parameter
            idx = np.searchsorted(distances, t)
            if idx == 0:
                interpolated_points.append(curve[0])
            elif idx >= len(curve):
                interpolated_points.append(curve[-1])
            else:
                # Linear interpolation between two points
                t_segment = (t - distances[idx-1]) / (distances[idx] - distances[idx-1])
                point = curve[idx-1] + t_segment * (curve[idx] - curve[idx-1])
                interpolated_points.append(point)

        return np.array(interpolated_points)


class SlicerUtils:
    """Utility class for mesh slicing operations."""

    @staticmethod
    def slice_mesh(mesh: trimesh.Trimesh, slice_point: np.ndarray, slice_normal: np.ndarray) -> List[np.ndarray]:
        """
        Slices a mesh with a plane and returns the intersection curves.
        Equivalent to SlicerUtils::slice in C++.

        Args:
            mesh: Trimesh object
            slice_point: Point on the slicing plane
            slice_normal: Normal vector of the slicing plane

        Returns:
            List of intersection curves
        """
        if mesh is None or len(mesh.vertices) == 0:
            return []

        try:
            # For a simple implementation, we'll find edges that intersect the plane
            # This is a simplified version - a full implementation would use proper mesh-plane intersection

            curves = []

            # Get mesh edges
            edges = mesh.edges_unique

            intersection_points = []
            for edge in edges:
                v1, v2 = mesh.vertices[edge[0]], mesh.vertices[edge[1]]

                # Check if edge intersects the plane
                d1 = np.dot(v1 - slice_point, slice_normal)
                d2 = np.dot(v2 - slice_point, slice_normal)

                # If signs are different, edge intersects the plane
                if d1 * d2 < 0:
                    # Calculate intersection point
                    t = -d1 / (d2 - d1)
                    intersection_point = v1 + t * (v2 - v1)
                    intersection_points.append(intersection_point)

            # Group intersection points into curves
            if len(intersection_points) >= 2:
                # Simple approach: connect points based on proximity
                points = np.array(intersection_points)

                # Find connected components using proximity
                if len(points) > 0:
                    # For simplicity, create a single curve with all points
                    # In a full implementation, you'd need to properly connect the points
                    curves.append(points)

            return curves

        except Exception as e:
            print(f"Error slicing mesh: {e}")
            return []


class CloudUtils:
    """Utility class for point cloud operations."""

    @staticmethod
    def sort_points(points: np.ndarray, reference_plane_point: np.ndarray,
                   reference_plane_normal: np.ndarray) -> np.ndarray:
        """
        Sorts points based on their projection onto a reference plane.
        Equivalent to CloudUtils::sortPoints in C++.

        Args:
            points: Array of points to sort
            reference_plane_point: Point on the reference plane
            reference_plane_normal: Normal vector of the reference plane

        Returns:
            Sorted array of points
        """
        if points is None or len(points) == 0:
            return np.array([])

        # Project points onto the reference plane and calculate distances
        distances = np.dot(points - reference_plane_point, reference_plane_normal)

        # Sort by distance
        sorted_indices = np.argsort(distances)

        return points[sorted_indices]
