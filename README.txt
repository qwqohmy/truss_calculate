3D Truss Solver (Python)

Files:
- caluclate_truss.py: CLI tool to analyze 3D trusses
- example_truss.json: Sample input

Input JSON schema:
{
  "nodes": [ {"id": int, "x": float, "y": float, "z": float}, ... ],
  "members": [ {"id": int, "n1": int, "n2": int, "A": float, "E": float}, ... ],
  // Backward compatibility: you may use "elements" instead of "members", and "area" instead of "A"
  "loads": [ {"node": int, "fx": float, "fy": float, "fz": float}, ... ],
  "supports": [ {"node": int, "ux": bool, "uy": bool, "uz": bool}, ... ]
}

Member self-weight or attached load (optional):
- You can add a total load vector to a member via `w`:
  { "id": 10, "n1": 2, "n2": 3, "A": 1e-4, "E": 2e11, "w": { "fy": -200.0 } }
- The solver splits `w` equally to both end nodes (1/2 each). Provide any combination of `fx`, `fy`, and `fz`.
- For distributed weight along a member, sum it to a total and place into `w`.

Usage (PowerShell):

python .\caluclate_truss.py .\example_truss.json

Optional: save results as JSON

python .\caluclate_truss.py .\example_truss.json --save .\results.json

Notes:
- Units must be consistent (e.g., meters, Newtons, Pascals).
- Ensure supports remove rigid body motions; otherwise the matrix may be singular.
- Axial force sign: + tension, - compression.
- For small models (a few hundred DOF) pure Python is fine. For larger models install optional packages:
    pip install numpy scipy
  The solver will automatically switch to sparse (scipy.sparse) if available for efficiency.
