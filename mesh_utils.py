"""
Mesh utilities for geometric operations and analysis.
Based on the C++ implementation in mesh_utils_cpp.
"""

import numpy as np
import trimesh
from typing import Tuple, List, Optional
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk


class MeshUtils:
    """Utility class for mesh operations and geometric calculations."""

    @staticmethod
    def svd_v_matrix_directions(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes SVD V-Matrix directions of a mesh.
        Equivalent to MeshUtils::svdVMatrixDirections in C++.

        Args:
            mesh: Trimesh object

        Returns:
            Tuple of three direction vectors (x_axis, y_axis, z_axis)
        """
        if mesh is None or len(mesh.vertices) == 0:
            return np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])

        # Get vertex coordinates
        points = mesh.vertices

        # Calculate the mean of each column/axis
        mean_of_data = np.mean(points, axis=0)

        # Subtract the mean from each vertex to center the data
        centered_data = points - mean_of_data

        # Find the direction of most variance using SVD
        U, S, Vt = np.linalg.svd(centered_data, full_matrices=False)
        V = Vt.T  # Transpose to get V matrix

        # Return the three principal directions
        x_axis = V[:, 0]
        y_axis = V[:, 1]
        z_axis = V[:, 2]

        return x_axis, y_axis, z_axis

    @staticmethod
    def calculate_center_of_mass(mesh: trimesh.Trimesh) -> np.ndarray:
        """
        Calculates the center of mass of a mesh.
        Equivalent to MeshUtils::calculateCenterOfMass in C++.

        Args:
            mesh: Trimesh object

        Returns:
            Center of mass as numpy array
        """
        if mesh is None or len(mesh.vertices) == 0:
            return np.array([0, 0, 0])

        return np.mean(mesh.vertices, axis=0)

    @staticmethod
    def cut_mesh(mesh: trimesh.Trimesh, plane_point: np.ndarray, plane_normal: np.ndarray,
                 above_plane: bool = True) -> Optional[trimesh.Trimesh]:
        """
        Cuts a mesh with a plane, optionally retaining the part above the plane.
        Equivalent to MeshUtils::cut in C++.

        Args:
            mesh: Trimesh object
            plane_point: Point on the plane
            plane_normal: Normal vector of the plane
            above_plane: If True, keep part above plane; if False, keep part below

        Returns:
            Cut mesh or None if operation fails
        """
        if mesh is None or len(mesh.vertices) == 0:
            return None

        try:
            # Create a plane using trimesh
            # For trimesh, we need to define the plane differently
            # We'll use the plane normal and a point on the plane

            # Calculate signed distances from vertices to plane
            distances = np.dot(mesh.vertices - plane_point, plane_normal)

            if above_plane:
                # Keep vertices above the plane (positive distances)
                mask = distances >= 0
            else:
                # Keep vertices below the plane (negative distances)
                mask = distances <= 0

            if not np.any(mask):
                return None

            # Extract the relevant faces
            face_mask = np.all(mask[mesh.faces], axis=1)
            if not np.any(face_mask):
                return None

            # Create new mesh with filtered faces
            filtered_faces = mesh.faces[face_mask]

            # Get unique vertices used by the filtered faces
            unique_vertices = np.unique(filtered_faces.flatten())
            vertex_map = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_vertices)}

            # Remap face indices
            new_faces = np.array([[vertex_map[face[0]], vertex_map[face[1]], vertex_map[face[2]]]
                                 for face in filtered_faces])

            # Get the corresponding vertices
            new_vertices = mesh.vertices[unique_vertices]

            # Create new mesh
            cut_mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces)

            return cut_mesh

        except Exception as e:
            print(f"Error cutting mesh: {e}")
            return None

    @staticmethod
    def closest_vertex(mesh: trimesh.Trimesh, plane_point: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
        """
        Finds the closest vertex in a mesh from a specified plane.
        Equivalent to MeshUtils::closestVertex in C++.

        Args:
            mesh: Trimesh object
            plane_point: Point on the plane
            plane_normal: Normal vector of the plane

        Returns:
            Closest vertex as numpy array
        """
        if mesh is None or len(mesh.vertices) == 0:
            return np.array([0, 0, 0])

        # Calculate distances from all vertices to the plane
        distances = np.abs(np.dot(mesh.vertices - plane_point, plane_normal))

        # Find the vertex with minimum distance
        closest_idx = np.argmin(distances)

        return mesh.vertices[closest_idx]
