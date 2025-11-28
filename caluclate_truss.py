import json
import math
import sys
import os
from dataclasses import dataclass
from typing import List, Dict, Tuple, Sequence, Optional

# Optional numeric libraries (used if available for speed on larger models)
try:  # noqa: SIM105
	import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
	_np = None
try:  # noqa: SIM105
	import scipy.sparse as _sp  # type: ignore
	import scipy.sparse.linalg as _splinalg  # type: ignore
except Exception:  # pragma: no cover
	_sp = None
	_splinalg = None


# 3D Truss Analysis (linear elastic, small displacement)


@dataclass
class Node:
	id: int
	x: float
	y: float
	z: float


@dataclass
class Element:
	id: int
	n1: int
	n2: int
	A: float  # cross-sectional area (m^2)
	E: float  # Young's modulus (Pa)
	# Optional total member weight/load vector (N); will be split to end nodes (1/2 each)
	# Provide as dict with keys fx, fy, fz. Example: {"fy": -100.0}
	w: Optional[Dict[str, float]] = None


@dataclass
class Load:
	node: int
	fx: float = 0.0
	fy: float = 0.0
	fz: float = 0.0


@dataclass
class Support:
	node: int
	ux: bool = False
	uy: bool = False
	uz: bool = False


class Truss3D:
	def __init__(self, nodes: List[Node], members: List[Element], loads: List[Load], supports: List[Support]):
		self.nodes = {n.id: n for n in nodes}
		self.members = members
		self.loads = loads
		self.supports = supports

		self.ndof = 3 * len(self.nodes)
		self.node_index = {nid: i for i, nid in enumerate(sorted(self.nodes.keys()))}

		# Validate elements reference existing, distinct nodes
		for e in self.members:
			if e.n1 not in self.nodes or e.n2 not in self.nodes:
				raise ValueError(f"Element {e.id} references missing node (n1={e.n1}, n2={e.n2})")
			if e.n1 == e.n2:
				raise ValueError(f"Element {e.id} has identical end nodes {e.n1}")

	def _element_length_and_direction(self, e: Element) -> Tuple[float, Tuple[float, float, float]]:
		n1 = self.nodes[e.n1]
		n2 = self.nodes[e.n2]
		dx = n2.x - n1.x
		dy = n2.y - n1.y
		dz = n2.z - n1.z
		L = math.sqrt(dx * dx + dy * dy + dz * dz)
		if L == 0:
			raise ValueError(f"Element {e.id} has zero length")
		cx, cy, cz = dx / L, dy / L, dz / L
		return L, (cx, cy, cz)

	def assemble_global_stiffness(self):  # returns dense list or sparse matrix
		# If SciPy available, build COO lists first for sparse assembly
		if _sp is not None:
			rows: List[int] = []
			cols: List[int] = []
			data: List[float] = []
			for e in self.members:
				L, (cx, cy, cz) = self._element_length_and_direction(e)
				AE_L = e.A * e.E / L
				cdir = (cx, cy, cz)
				k3 = [[cdir[i] * cdir[j] * AE_L for j in range(3)] for i in range(3)]
				k6 = [[0.0] * 6 for _ in range(6)]
				for i in range(3):
					for j in range(3):
						val = k3[i][j]
						k6[i][j] = val
						k6[i][j + 3] = -val
						k6[i + 3][j] = -val
						k6[i + 3][j + 3] = val
				i1 = self.node_index[e.n1]
				i2 = self.node_index[e.n2]
				dof_map = [3 * i1, 3 * i1 + 1, 3 * i1 + 2, 3 * i2, 3 * i2 + 1, 3 * i2 + 2]
				for r in range(6):
					for cidx in range(6):
						val = k6[r][cidx]
						if val != 0.0:
							rows.append(dof_map[r])
							cols.append(dof_map[cidx])
							data.append(val)
			return _sp.coo_matrix((data, (rows, cols)), shape=(self.ndof, self.ndof)).tocsr()
		# Fallback dense
		K = [[0.0 for _ in range(self.ndof)] for _ in range(self.ndof)]
		for e in self.members:
			L, (cx, cy, cz) = self._element_length_and_direction(e)
			AE_L = e.A * e.E / L
			cdir = (cx, cy, cz)
			k3 = [[cdir[i] * cdir[j] * AE_L for j in range(3)] for i in range(3)]
			k6 = [[0.0] * 6 for _ in range(6)]
			for i in range(3):
				for j in range(3):
					val = k3[i][j]
					k6[i][j] = val
					k6[i][j + 3] = -val
					k6[i + 3][j] = -val
					k6[i + 3][j + 3] = val
			i1 = self.node_index[e.n1]
			i2 = self.node_index[e.n2]
			dof_map = [3 * i1, 3 * i1 + 1, 3 * i1 + 2, 3 * i2, 3 * i2 + 1, 3 * i2 + 2]
			for r in range(6):
				for cidx in range(6):
					K[dof_map[r]][dof_map[cidx]] += k6[r][cidx]
		return K

	def assemble_force_vector(self) -> List[float]:
		F = [0.0 for _ in range(self.ndof)]
		for load in self.loads:
			idx = self.node_index.get(load.node)
			if idx is None:
				raise ValueError(f"Load references unknown node {load.node}")
			F[3 * idx] += load.fx
			F[3 * idx + 1] += load.fy
			F[3 * idx + 2] += load.fz
		# Add optional member self-weight by splitting half to each end node
		for e in getattr(self, 'members', []):
			if e.w:
				fx = float(e.w.get('fx', 0.0))
				fy = float(e.w.get('fy', 0.0))
				fz = float(e.w.get('fz', 0.0))
				i1 = self.node_index[e.n1]
				i2 = self.node_index[e.n2]
				F[3 * i1] += 0.5 * fx
				F[3 * i1 + 1] += 0.5 * fy
				F[3 * i1 + 2] += 0.5 * fz
				F[3 * i2] += 0.5 * fx
				F[3 * i2 + 1] += 0.5 * fy
				F[3 * i2 + 2] += 0.5 * fz
		return F

	def apply_supports(self, K, F: List[float]):  # K can be dense list or sparse matrix
		constrained_dofs: List[int] = []
		for s in self.supports:
			idx = self.node_index.get(s.node)
			if idx is None:
				raise ValueError(f"Support references unknown node {s.node}")
			if s.ux:
				constrained_dofs.append(3 * idx)
			if s.uy:
				constrained_dofs.append(3 * idx + 1)
			if s.uz:
				constrained_dofs.append(3 * idx + 2)
		if _sp is not None and hasattr(K, 'tocsc'):
			K = K.tolil()
			for dof in constrained_dofs:
				# Zero row
				K.rows[dof] = [dof]
				K.data[dof] = [1.0]
				# Zero column: iterate all rows containing column dof
				for r in range(self.ndof):
					if r == dof:
						continue
					row = K.rows[r]
					if dof in row:
						idx_in_row = row.index(dof)
						K.data[r][idx_in_row] = 0.0
				F[dof] = 0.0
			K = K.tocsr()
			return K, F, constrained_dofs
		# Dense fallback
		for dof in constrained_dofs:
			for j in range(self.ndof):
				K[dof][j] = 0.0
				K[j][dof] = 0.0
			K[dof][dof] = 1.0
			F[dof] = 0.0
		return K, F, constrained_dofs

	def solve(self) -> Dict[str, object]:
		# 1) Assemble original K and F
		K = self.assemble_global_stiffness()
		F = self.assemble_force_vector()
		# 2) Apply supports to get solvable system
		Kc, Fc, _ = self.apply_supports(K, F)
		# 3) Solve for displacements
		U = solve_linear_system(Kc, Fc)

		# 4) Member axial forces and stresses
		member_results = []
		for e in self.members:
			L, (cx, cy, cz) = self._element_length_and_direction(e)
			i1 = self.node_index[e.n1]
			i2 = self.node_index[e.n2]
			u1 = (U[3 * i1], U[3 * i1 + 1], U[3 * i1 + 2])
			u2 = (U[3 * i2], U[3 * i2 + 1], U[3 * i2 + 2])
			du = (u2[0] - u1[0], u2[1] - u1[1], u2[2] - u1[2])
			axial_strain = (du[0] * cx + du[1] * cy + du[2] * cz) / L
			axial_stress = e.E * axial_strain
			axial_force = axial_stress * e.A
			member_results.append({
				"element": e.id,
				"length": L,
				"strain": axial_strain,
				"stress": axial_stress,
				"axial_force": axial_force,
			})

		# 5) Reassemble original K and F for reactions (avoid constrained K)
		K_original = self.assemble_global_stiffness()
		F_original = self.assemble_force_vector()
		KU = mat_vec_mul(K_original, U)
		Rvec = [KU[i] - F_original[i] for i in range(self.ndof)]
		reactions: Dict[int, Tuple[float, float, float]] = {}
		for s in self.supports:
			idx = self.node_index[s.node]
			rx = Rvec[3 * idx] if s.ux else 0.0
			ry = Rvec[3 * idx + 1] if s.uy else 0.0
			rz = Rvec[3 * idx + 2] if s.uz else 0.0
			reactions[s.node] = (rx, ry, rz)

		# Displacements by node
		displacements: Dict[int, Tuple[float, float, float]] = {}
		for nid, i in self.node_index.items():
			displacements[nid] = (U[3 * i], U[3 * i + 1], U[3 * i + 2])

		return {
			"displacements": displacements,
			"members": member_results,
			"reactions": reactions,
		}


def mat_vec_mul(A, x: Sequence[float]) -> List[float]:
	if _sp is not None and hasattr(A, 'dot'):
		res = A.dot(_np.array(x) if _np is not None else x)
		return list(_np.asarray(res)) if _np is not None else list(res)
	return [sum(Ai[j] * x[j] for j in range(len(x))) for Ai in A]


def solve_linear_system(A, b: List[float]) -> List[float]:
	# Sparse/Numpy path if available
	if _sp is not None and hasattr(A, 'tocsc') and _splinalg is not None:
		try:
			sol = _splinalg.spsolve(A.tocsc(), _np.array(b) if _np is not None else b)
			return list(_np.asarray(sol)) if _np is not None else list(sol)
		except Exception as exc:  # fallback
			print(f"[warn] Sparse solve failed ({exc}); using dense fallback", file=sys.stderr)
	if _np is not None and not isinstance(A, list):
		# If A is sparse but SciPy solve failed; convert to dense
		A_dense = A.toarray()
		try:
			sol = _np.linalg.solve(A_dense, _np.array(b))
			return list(_np.asarray(sol))
		except Exception:
			pass
	if _np is not None and isinstance(A, list):
		try:
			Ad = _np.array(A, dtype=float)
			bd = _np.array(b, dtype=float)
			sol = _np.linalg.solve(Ad, bd)
			return list(_np.asarray(sol))
		except Exception:
			pass
	# Pure Python Gaussian elimination (small systems)
	n = len(A)
	M = [A[i][:] + [b[i]] for i in range(n)]
	for col in range(n):
		pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
		if abs(M[pivot][col]) < 1e-16:
			raise ValueError("Singular matrix: check supports/boundaries")
		if pivot != col:
			M[col], M[pivot] = M[pivot], M[col]
		pivval = M[col][col]
		for j in range(col, n + 1):
			M[col][j] /= pivval
		for r in range(col + 1, n):
			factor = M[r][col]
			if factor == 0.0:
				continue
			for j in range(col, n + 1):
				M[r][j] -= factor * M[col][j]
	x = [0.0] * n
	for i in reversed(range(n)):
		x[i] = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
	return x


def load_input(path: str) -> Tuple[List[Node], List[Element], List[Load], List[Support]]:
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)
	nodes = [Node(**nd) for nd in data.get("nodes", [])]
	# Accept both 'members' (preferred) and 'elements' (legacy)
	raw = data.get("members")
	if raw is None:
		raw = data.get("elements", [])
	elements: List[Element] = []
	for el in raw:
		if 'A' in el and 'area' in el:
			raise ValueError("Element cannot specify both 'A' and 'area'")
		A = el.get('A', el.get('area'))
		if A is None:
			raise ValueError("Element missing 'A' (or 'area')")
		w = el.get('w')
		elements.append(Element(id=el['id'], n1=el['n1'], n2=el['n2'], A=A, E=el['E'], w=w))
	loads = [Load(**ld) for ld in data.get("loads", [])]
	supports = [Support(**sp) for sp in data.get("supports", [])]

	if not nodes:
		raise ValueError("Input must include nodes")
	if not elements:
		raise ValueError("Input must include members (or elements)")
	return nodes, elements, loads, supports


# ---------------- Midpoint split utility -----------------
def split_member_in_lists(nodes: List[Node], members: List[Element], loads: List[Load],
						  member_id: int, new_node_id: int, ratio: float = 0.5,
						  fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> None:
	"""Split a member at a given ratio (0..1) creating a new node and two members.
	Adds a node load at the inserted node if any component of (fx, fy, fz) is non-zero.
	- member_id: existing member to split
	- new_node_id: id for inserted node (must be unique)
	- ratio: position from n1 toward n2 (0.5 = midpoint)
	"""
	if any(n.id == new_node_id for n in nodes):
		raise ValueError(f"New node id {new_node_id} already exists")
	# Find member
	target = None
	for m in members:
		if m.id == member_id:
			target = m
			break
	if target is None:
		raise ValueError(f"Member id {member_id} not found")
	if not (0.0 < ratio < 1.0):
		raise ValueError("ratio must be between 0 and 1")
	# Get end nodes
	n1 = next(n for n in nodes if n.id == target.n1)
	n2 = next(n for n in nodes if n.id == target.n2)
	x = n1.x + (n2.x - n1.x) * ratio
	y = n1.y + (n2.y - n1.y) * ratio
	z = n1.z + (n2.z - n1.z) * ratio
	# Add new node
	nodes.append(Node(id=new_node_id, x=x, y=y, z=z))
	# Remove original member
	members.remove(target)
	# Generate new member ids (keep original id for first segment, allocate new id for second)
	new_id2 = max((m.id for m in members), default=member_id) + 1
	members.append(Element(id=member_id, n1=target.n1, n2=new_node_id, A=target.A, E=target.E, w=None))
	members.append(Element(id=new_id2, n1=new_node_id, n2=target.n2, A=target.A, E=target.E, w=None))
	# Add midpoint load if provided
	if fx or fy or fz:
		loads.append(Load(node=new_node_id, fx=fx, fy=fy, fz=fz))



def run(path: str, save: Optional[str] = None):
	nodes, elements, loads, supports = load_input(path)
	# Check environment variables for optional split instructions (simple mechanism)
	# Format: TRUSS_SPLIT=member_id:new_node_id:ratio:fx:fy:fz;...  (ratio optional default 0.5, loads optional)
	spec = os.environ.get("TRUSS_SPLIT")
	if spec:
		for part in spec.split(';'):
			if not part.strip():
				continue
			pieces = part.split(':')
			if len(pieces) < 2:
				raise ValueError("Split spec needs at least member_id:new_node_id")
			member_id = int(pieces[0])
			new_node_id = int(pieces[1])
			ratio = float(pieces[2]) if len(pieces) >= 3 and pieces[2] else 0.5
			fx = float(pieces[3]) if len(pieces) >= 4 and pieces[3] else 0.0
			fy = float(pieces[4]) if len(pieces) >= 5 and pieces[4] else 0.0
			fz = float(pieces[5]) if len(pieces) >= 6 and pieces[5] else 0.0
			split_member_in_lists(nodes, elements, loads, member_id, new_node_id, ratio, fx, fy, fz)

	truss = Truss3D(nodes, elements, loads, supports)
	results = truss.solve()
	# Print concise summary
	print("Displacements (m):")
	for nid in sorted(results["displacements"].keys()):
		ux, uy, uz = results["displacements"][nid]
		print(f"  Node {nid}: ux={ux:.6e}, uy={uy:.6e}, uz={uz:.6e}")
	print("\nMember axial force (N) [sign: + tension, - compression]:")
	for m in results["members"]:
		print(f"  Elem {m['element']}: F={m['axial_force']:.6e}, L={m['length']:.6e}")
	print("\nReactions (N):")
	for nid in sorted(results["reactions"].keys()):
		rx, ry, rz = results["reactions"][nid]
		print(f"  Node {nid}: Rx={rx:.6e}, Ry={ry:.6e}, Rz={rz:.6e}")

	# Ranking output (Top lists)
	members = results["members"]
	tension = [m for m in members if m['axial_force'] > 0]
	compression = [m for m in members if m['axial_force'] < 0]
	tension.sort(key=lambda m: m['axial_force'], reverse=True)
	compression.sort(key=lambda m: m['axial_force'])  # most negative first
	stress_rank = sorted(members, key=lambda m: abs(m['stress']), reverse=True)
	def fmt(m):
		return f"Elem {m['element']} F={m['axial_force']:.3e} σ={m['stress']:.3e}"
	print("\nTop Tension (by force):")
	for m in tension[:5]:
		print("  " + fmt(m))
	print("\nTop Compression (by force magnitude):")
	for m in compression[:5]:
		print("  " + fmt(m))
	print("\nTop Stress (|σ|):")
	for m in stress_rank[:5]:
		print("  " + fmt(m))
	print("\n[Note] 0.150 kg mass ⇒ 0.150 * 9.81 ≈ 1.47 N (gravity conversion acknowledged)")

	if save:
		with open(save, "w", encoding="utf-8") as f:
			json.dump(results, f, indent=2)
		print(f"\nSaved results to {save}")


def main(argv: List[str]):
	import argparse
	p = argparse.ArgumentParser(description="3D truss solver")
	p.add_argument("input", help="Path to JSON input file")
	p.add_argument("--save", help="Optional path to save JSON results")
	p.add_argument("--split", action="append", metavar="SPEC",
	              help="Split member spec: member_id:new_node_id[:ratio[:fx[:fy[:fz]]]]; can repeat. Applied before solve.")
	args = p.parse_args(argv)
	if args.split:
		# Build environment variable spec for reuse of existing logic
		os.environ["TRUSS_SPLIT"] = ';'.join(args.split)
	run(args.input, args.save)


if __name__ == "__main__":
	main(sys.argv[1:])

