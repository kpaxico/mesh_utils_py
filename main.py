"""
Main application for mesh utilities.
Command-line tool for calculating occlusal view transformation matrices.
Based on the C++ implementation in mesh_utils_cpp.
"""

import argparse
import sys
import os
import numpy as np
import trimesh
from occlusal_detection import OcclusalDetection


def print_usage(program_name: str):
    """Print usage information."""
    print(f"Usage: {program_name} <command> [options]")
    print("\nCommands:")
    print("  calcJawOcclusalViewTrsfMtx <input_mesh> [output_matrix]")
    print("    Calculate occlusal view transformation matrix for a jaw mesh")
    print("    - input_mesh: Path to STL mesh file")
    print("    - output_matrix: Optional path to save transformation matrix (default: stdout)")
    print("\nExamples:")
    print(f"  {program_name} calcJawOcclusalViewTrsfMtx jaw.stl")
    print(f"  {program_name} calcJawOcclusalViewTrsfMtx jaw.stl matrix.txt")


def print_matrix(matrix: np.ndarray):
    """Print transformation matrix in the same format as C++ version."""
    print("Transformation Matrix:")
    for i in range(4):
        for j in range(4):
            print(matrix[i, j], end="")
            if j < 3:
                print(" ", end="")
        print()


def load_stl_mesh(file_path: str) -> trimesh.Trimesh:
    """
    Load STL mesh file.

    Args:
        file_path: Path to STL file

    Returns:
        Trimesh object

    Raises:
        FileNotFoundError: If file doesn't exist
        Exception: If file cannot be loaded
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file '{file_path}' does not exist")

    try:
        mesh = trimesh.load(file_path)

        # Ensure it's a Trimesh object
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Loaded file is not a valid mesh")

        if len(mesh.vertices) == 0:
            raise ValueError("Mesh is empty")

        return mesh

    except Exception as e:
        raise Exception(f"Failed to load mesh: {e}")


def calc_jaw_occlusal_view_trsf_mtx(args) -> int:
    """
    Calculate occlusal view transformation matrix.

    Args:
        args: Parsed command line arguments

    Returns:
        Exit code (0 for success, 1 for error)
    """
    try:
        # Load STL file
        mesh = load_stl_mesh(args.input_mesh)

        print(f"Loaded mesh with {len(mesh.vertices)} points and {len(mesh.faces)} faces")

        # Calculate occlusal transformation matrix
        trsf_mtx = OcclusalDetection.get_auto_occlusal_view_trsf_mtx(mesh)

        if trsf_mtx is None:
            print("Error: Failed to calculate occlusal transformation matrix", file=sys.stderr)
            return 1

        if args.output_matrix:
            # Save to file
            try:
                with open(args.output_matrix, 'w') as f:
                    for i in range(4):
                        for j in range(4):
                            f.write(str(trsf_mtx[i, j]))
                            if j < 3:
                                f.write(" ")
                        f.write("\n")
                print(f"Transformation matrix saved to '{args.output_matrix}'")
            except Exception as e:
                print(f"Error: Cannot write to output file '{args.output_matrix}': {e}", file=sys.stderr)
                return 1
        else:
            # Print to stdout
            print_matrix(trsf_mtx)

        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Mesh Utilities Command Line Tool")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Add calcJawOcclusalViewTrsfMtx command
    calc_parser = subparsers.add_parser('calcJawOcclusalViewTrsfMtx',
                                       help='Calculate occlusal view transformation matrix')
    calc_parser.add_argument('input_mesh', help='Path to input STL mesh file')
    calc_parser.add_argument('output_matrix', nargs='?', help='Path to output matrix file (optional)')

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        print_usage(sys.argv[0])
        return 1

    if args.command == 'calcJawOcclusalViewTrsfMtx':
        return calc_jaw_occlusal_view_trsf_mtx(args)
    else:
        print(f"Error: Unknown command '{args.command}'", file=sys.stderr)
        print_usage(sys.argv[0])
        return 1


if __name__ == "__main__":
    sys.exit(main())
