import argparse
import os
from pathlib import Path
import openmc
import openmc.mgxs as mgxs

GROUPES_ENERGIE = {
    1: [0.0, 20.0e6],
    2: [0.0, 0.625, 20.0e6],
}


def calcul_mgxs(nb_groupes=2, force=False):
    if nb_groupes not in GROUPES_ENERGIE:
        raise ValueError("nb_groupes doit valoir 1 ou 2.")

    l_e_grp = GROUPES_ENERGIE[nb_groupes]
    fichier_sortie = f"omc_mgxs_mat_{nb_groupes}grp.txt"
    name_statepoint = f"statepoint_mat_{nb_groupes}grp.150.h5"

    #################################################### Materiaux
    mat_crayon = openmc.Material(
        name="crayon",
        temperature=300,
        density=10.0,
        density_units="g/cm3",
        components={"U235": 1, "U238": 19},
        percent_type="ao",
    )

    mat_melange = openmc.Material(
        name="melange",
        temperature=300,
        density=10.0,
        density_units="g/cm3",
        components={"U235": 1, "U238": 19, "H1": 1000},
        percent_type="ao",
    )

    l_mat = [mat_crayon, mat_melange]
    materials = openmc.Materials(l_mat)
    materials.cross_sections = str(Path.home() / "projet/xsdata/omc/jeff33_all/_cross_sections.xml")
    materials.export_to_xml()

    #################################################### Geometrie
    pitch, hauteur = 1.26, 3.0
    r_crayon = 0.39

    box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type="reflective")
    surf_crayon = openmc.ZCylinder(r=r_crayon)
    z_bas = openmc.ZPlane(-hauteur / 2, boundary_type="reflective")
    z_haut = openmc.ZPlane(+hauteur / 2, boundary_type="reflective")

    reg_crayon = -surf_crayon & +z_bas & -z_haut
    reg_melange = +surf_crayon & -box & +z_bas & -z_haut

    cell_crayon = openmc.Cell(name="crayon", fill=mat_crayon, region=reg_crayon)
    cell_melange = openmc.Cell(name="melange", fill=mat_melange, region=reg_melange)

    geometry = openmc.Geometry([cell_crayon, cell_melange])
    geometry.export_to_xml()

    #################################################### Parametres
    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left, entropy_mesh.upper_right = geometry.bounding_box
    entropy_mesh.dimension = (8, 8, 8)

    settings = openmc.Settings(
        batches=150,
        inactive=50,
        particles=1000,
        seed=42,
        run_mode="eigenvalue",
        entropy_mesh=entropy_mesh,
        source=openmc.IndependentSource(space=openmc.stats.Point(xyz=(0.0, 0.0, 0.0))),
    )
    settings.export_to_xml()

    #################################################### XS moyennees par materiau
    mgxs_lib = mgxs.Library(geometry)
    mgxs_lib.energy_groups = mgxs.EnergyGroups(l_e_grp)
    mgxs_lib.mgxs_types = [
        "total",
        "absorption",
        "fission",
        "nu-fission",
        "scatter matrix",
        "chi",
        "inverse-velocity",
        "diffusion-coefficient",
    ]
    mgxs_lib.domain_type = "material"
    mgxs_lib.domains = l_mat
    mgxs_lib.build_library()

    tallies = openmc.Tallies()
    mgxs_lib.add_to_tallies(tallies)
    tallies.export_to_xml()

    #################################################### Execution et extraction
    if force or not os.path.exists(name_statepoint):
        openmc.run()
        os.replace(f"statepoint.{settings.batches}.h5", name_statepoint)

    sp = openmc.StatePoint(name_statepoint)
    mgxs_lib.load_from_statepoint(sp)

    n = len(l_e_grp) - 1
    cles = "gpr emin emax total fission abs nu-fission chi 1/v D".split() + [f"scat_{j}" for j in range(n)]
    entete = " " + " ".join(f"{v:12}" for v in cles) + "\n"

    out = ""
    for mat in l_mat:
        out += f"==================== MATERIAU : {mat.name.upper()} ====================\n"
        for label, col in [("# MOYENNES", "mean"), ("# ECARTS-TYPES", "std. dev.")]:
            out += f"{label}\n" + entete
            for i in range(n):
                l_val = [
                    float(i),
                    l_e_grp[i],
                    l_e_grp[i + 1],
                    mgxs_lib.get_mgxs(mat, "total").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "fission").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "absorption").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "nu-fission").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "chi").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "inverse-velocity").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                    mgxs_lib.get_mgxs(mat, "diffusion-coefficient").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                ]
                for j in range(n):
                    l_val.append(
                        mgxs_lib.get_mgxs(mat, "scatter matrix").get_pandas_dataframe(xs_type="macro")[col].iloc[i * n + j]
                    )
                out += " ".join(f"{v:12.5e}" for v in l_val) + "\n"
            out += "\n"

    print(out)
    with open(fichier_sortie, "w") as f:
        f.write(out)
    print(f"Fichier écrit : {fichier_sortie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extraction de sections efficaces multigroupes par matériau avec OpenMC.")
    parser.add_argument(
        "-g", "--groupes",
        type=int,
        choices=[1, 2],
        default=2,
        help="Nombre de groupes d'énergie : 1 ou 2 (défaut : 2).",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Force la réexécution d'OpenMC même si le statepoint existe déjà.",
    )
    args = parser.parse_args()
    calcul_mgxs(nb_groupes=args.groupes, force=args.force)