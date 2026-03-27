import pyvista as pv

def load_mesh(path: str) -> pv.PolyData:
    mesh = pv.read(path)
    try:
        mesh = mesh.compute_normals(
            cell_normals=False,
            point_normals=True,
            auto_orient_normals=True,
            splitting=False
        )
    except Exception:
        pass
    return mesh
