import sys, ctypes; sys.path.insert(0,'.')
import sympy as sp, numpy as np
from src.compiler.native_package import pieces_from_equations
from src.common.tensors.symbolic_linalg import linear_solve
n=int(sys.argv[1]); B=1
A=sp.Matrix(n,n,lambda i,j: sp.Symbol(f'a{i}{j}',real=True)); b=sp.Matrix(n,1,lambda i,j: sp.Symbol(f'b{i}',real=True))
x=linear_solve(A,b)
eqs=[sp.Eq(sp.Symbol(f'x{i}',real=True), x[i] + (A[0,0] if i==n-1 else 0)) for i in range(n)]
name=f"linear_solve_native_{n}"
piece=pieces_from_equations({name:tuple(eqs)}, B, directory=f"C:/Users/alber/AppData/Local/Temp/claude/s/738921672674/scratchpad/rows/{name}")[name]
art=piece.artifact
print("args",piece.argument_names,"outs",piece.output_names,"order",art.buffer_order,"lib",art.library_path)
lib=ctypes.CDLL(str(art.library_path)); f=getattr(lib,f'{name}__{name}'); f.restype=None
ids=list(piece.argument_ids)+[piece.output_ids[o] for o in piece.output_names]
rng=np.random.default_rng(3); worst=0
for trial in range(200):
    vals={k:rng.normal() for k in piece.argument_names}
    bufs=[np.array([vals[k]]) for k in piece.argument_names]+[np.full(1,-12345.0) for _ in piece.output_names]
    f((ctypes.c_void_p*len(bufs))(*[q.ctypes.data for q in bufs]), None)
    M=np.array([[vals[f'a{i}{j}'] for j in range(n)] for i in range(n)]); r=np.array([vals[f'b{i}'] for i in range(n)])
    ref=np.linalg.solve(M,r); ref[n-1]+=vals['a00']
    got=np.array([bufs[len(piece.argument_names)+k][0] for k in range(n)])
    worst=max(worst,np.abs(got-ref).max()/np.abs(ref).max())
print(f"native {n}x{n} vs numpy oracle, 200 systems: worst relative {worst:.2e}")
