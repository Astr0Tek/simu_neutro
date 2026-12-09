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
    fichier_sortie = f"omc_mgxs_{nb_groupes}grp.txt"
    name_statepoint = f"statepoint_{nb_groupes}grp.150.h5"

    #################################################### Materiaux
    mat_fuel = openmc.Material(
        name="fuel",
        temperature=300,
        density=10,
        density_units="g/cm3",
        components={"U235": 1, "U238": 19, "H1": 1000},
        percent_type="ao",
    )

    materials = openmc.Materials([mat_fuel])
    materials.cross_sections = str(Path.home() / "projet/xsdata/omc/jeff33_all/_cross_sections.xml")
    materials.export_to_xml()

    #################################################### Geometrie
    pitch, hauteur = 1.26, 3.0
    box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type="reflective")
    z_bas = openmc.ZPlane(-hauteur / 2, boundary_type="reflective")
    z_haut = openmc.ZPlane(+hauteur / 2, boundary_type="reflective")

    reg_fuel = -box & +z_bas & -z_haut
    cell_fuel = openmc.Cell(name="fuel", fill=mat_fuel, region=reg_fuel)

    geometry = openmc.Geometry([cell_fuel])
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

    #################################################### XS moyennees
    mgxs_lib = mgxs.Library(geometry)
    mgxs_lib.energy_groups = mgxs.EnergyGroups(l_e_grp)
    mgxs_lib.mgxs_types = ["total", "absorption", "fission", "nu-fission", "scatter matrix", "chi"]
    mgxs_lib.domain_type = "universe"
    mgxs_lib.domains = [geometry.root_universe]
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
    cles = "emin emax total fission abs nu-fission chi".split() + [f"scat_{j}" for j in range(n)]
    entete = " " + " ".join(f"{v:12}" for v in cles) + "\n"

    out = f"# MOYENNES ({nb_groupes} groupe{'s' if nb_groupes > 1 else ''})\n" + entete
    for i in range(n):
        l_val = [l_e_grp[i], l_e_grp[i + 1]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "total").get_pandas_dataframe(xs_type="macro")["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "fission").get_pandas_dataframe(xs_type="macro")["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "absorption").get_pandas_dataframe(xs_type="macro")["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "nu-fission").get_pandas_dataframe(xs_type="macro")["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "chi").get_pandas_dataframe(xs_type="macro")["mean"][i]]
        for j in range(n):
            l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "scatter matrix").get_pandas_dataframe(xs_type="macro")["mean"][i * n + j]]
        out += " ".join(f"{v:12.5e}" for v in l_val) + "\n"

    out += f"\n# ECARTS-TYPES ({nb_groupes} groupe{'s' if nb_groupes > 1 else ''})\n" + entete
    for i in range(n):
        l_val = [l_e_grp[i], l_e_grp[i + 1]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "total").get_pandas_dataframe(xs_type="macro")["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "fission").get_pandas_dataframe(xs_type="macro")["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "absorption").get_pandas_dataframe(xs_type="macro")["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "nu-fission").get_pandas_dataframe(xs_type="macro")["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "chi").get_pandas_dataframe(xs_type="macro")["std. dev."][i]]
        for j in range(n):
            l_val += [mgxs_lib.get_mgxs(geometry.root_universe, "scatter matrix").get_pandas_dataframe(xs_type="macro")["std. dev."][i * n + j]]
        out += " ".join(f"{v:12.5e}" for v in l_val) + "\n"

    print(out)
    with open(fichier_sortie, "w") as f:
        f.write(out)
    print(f"Fichier écrit : {fichier_sortie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extraction de sections efficaces multigroupes avec OpenMC.")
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