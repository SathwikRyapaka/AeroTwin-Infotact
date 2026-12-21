import numpy as np
import gmsh
from skfem import MeshTet
import blade_physics as bp

def build_mesh(hmax):
    up, lo = bp.airfoil_outline(120)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("blade")
    occ = gmsh.model.occ
    le = occ.addPoint(up[0, 0], up[0, 1], 0)
    pu = [le] + [occ.addPoint(x, y, 0) for x, y in up[1:]]
    pl = [le] + [occ.addPoint(x, y, 0) for x, y in lo[1:]]
    cu, cl = occ.addSpline(pu), occ.addSpline(pl)
    te = occ.addLine(pu[-1], pl[-1])
    loop = occ.addCurveLoop([cl, -te, -cu])
    surf = occ.addPlaneSurface([loop])
    occ.extrude([(2, surf)], 0, 0, bp.SPAN)
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
    gmsh.option.setNumber("Mesh.MeshSizeMin", hmax / 3)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
    gmsh.model.mesh.generate(3)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    order = np.argsort(tags)
    tags, coords = tags[order], coords[order]
    idx = {int(t): i for i, t in enumerate(tags)}
    etypes, etags, enodes = gmsh.model.mesh.getElements(3)
    tets = enodes[list(etypes).index(4)].reshape(-1, 4)
    tets = np.vectorize(idx.get)(tets)
    gmsh.finalize()
    # keep only nodes that belong to tets, re-index
    used = np.unique(tets)
    remap = -np.ones(len(coords), int)
    remap[used] = np.arange(len(used))
    return MeshTet(coords[used].T.copy(), remap[tets].T.copy())


def facet_groups(mesh):
    bf = mesh.boundary_facets()
    c = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)       # facet centroids
    zc = c[2]
    tol = 1e-9
    root = bf[zc < tol]
    tip = bf[zc > bp.SPAN - tol]
    lat = bf[(zc >= tol) & (zc <= bp.SPAN - tol)]
    return {0: lat, 1: root, 2: tip}


def outward_normals(mesh, facet_ids):
    """Triangle vertex coords, outward unit normals and areas for the given boundary facets."""
    tri = mesh.facets[:, facet_ids]                       # (3, nf) node ids
    P = mesh.p[:, tri]                                    # (3, 3, nf)
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    nrm = np.cross(e1.T, e2.T)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    tet = mesh.f2t[0, facet_ids]
    cen_tet = mesh.p[:, mesh.t[:, tet]].mean(axis=1).T
    cen_f = P.mean(axis=1).T
    flip = np.einsum("ij,ij->i", nrm, cen_f - cen_tet) < 0
    nrm[flip] *= -1
    return P, nrm, area


