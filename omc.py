import argparse
import os
from pathlib import Path
import openmc
import openmc.mgxs as mgxs

GROUPES_ENERGIE = {
    1: [0.0, 20.0e6],
    2: [0.0, 0.625, 20.0e6],
}

MGXS_TYPES = [
    "total",
    "absorption",
    "fission",
    "nu-fission",
    "scatter matrix",
    "chi",
    "inverse-velocity",
    "diffusion-coefficient",
]

CHEMINS_XS = [
    "/home/lchaz/projet/xsdata/omc/jeff33_all/_cross_sections.xml",
    "/media/xsdata/omc/jeff33_all/_cross_sections.xml",
]
XS_PATH = next((c for c in CHEMINS_XS if os.path.exists(c)), CHEMINS_XS[0])

def creer_materiaux():
    """Définit les matériaux d'une cellule REP standard à 300 K
    en utilisant uniquement les nucléides présents dans _cross_sections.xml.
    """
    # Combustible UO2 enrichi à ~3.2 % at. en U235 (U235, U238, O16 disponibles)
    mat_fuel = openmc.Material(
        name="fuel",
        temperature=300,
        density=10.2,
        density_units="g/cm3",
        components={"U235": 3.2, "U238": 96.8, "O16": 200.0},
        percent_type="ao",
    )

    # Gaine en Zirconium naturel (Zr90, Zr91, Zr92, Zr94, Zr96 tous présents)
    mat_clad = openmc.Material(
        name="clad",
        temperature=300,
        density=6.5,
        density_units="g/cm3",
    )
    mat_clad.add_element("Zr", 1.0)

    # Eau légère pure H2O (modèle gaz libre à 300 K)
    mat_eau = openmc.Material(
        name="eau",
        temperature=300,
        density=1.0,
        density_units="g/cm3",
        components={"H1": 2, "O16": 1},
        percent_type="ao",
    )

    return mat_fuel, mat_clad, mat_eau


def formater_bloc_mgxs(nom_materiau, mgxs_lib, domaine, l_e_grp):
    """Formate les moyennes et écarts-types d'un domaine au format attendu par diffusion_2d_omc.py.

    OpenMC classe toujours les groupes par énergie décroissante (i=0 : rapide, i=1 : thermique).
    """
    n = len(l_e_grp) - 1
    l_e_desc = sorted(l_e_grp, reverse=True)
    cles = "gpr emin emax total fission abs nu-fission chi 1/v D".split() + [f"scat_{j}" for j in range(n)]
    entete = " " + " ".join(f"{v:12}" for v in cles) + "\n"

    out = f"==================== MATERIAU : {nom_materiau.upper()} ====================\n"
    for label, col in [("# MOYENNES", "mean"), ("# ECARTS-TYPES", "std. dev.")]:
        out += f"{label}\n" + entete
        for i in range(n):
            l_val = [
                float(i),
                l_e_desc[i + 1],
                l_e_desc[i],
                mgxs_lib.get_mgxs(domaine, "total").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "fission").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "absorption").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "nu-fission").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "chi").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "inverse-velocity").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
                mgxs_lib.get_mgxs(domaine, "diffusion-coefficient").get_pandas_dataframe(xs_type="macro")[col].iloc[i],
            ]
            for j in range(n):
                l_val.append(
                    mgxs_lib.get_mgxs(domaine, "scatter matrix").get_pandas_dataframe(xs_type="macro")[col].iloc[i * n + j]
                )
            out += " ".join(f"{v:12.5e}" for v in l_val) + "\n"
        out += "\n"
    return out


def calcul_coeur(l_e_grp, nb_groupes, force=False):
    """Calcule les sections efficaces homogénéisées de la cellule crayon REP complète (COEUR)."""
    name_statepoint = f"statepoint_coeur_{nb_groupes}grp.150.h5"

    mat_fuel, mat_clad, mat_eau = creer_materiaux()
    materials = openmc.Materials([mat_fuel, mat_clad, mat_eau])
    materials.cross_sections = XS_PATH
    materials.export_to_xml()

    # Géométrie de la cellule crayon REP
    pitch, hauteur = 1.26, 3.0
    r0, r1, r2 = 0.39, 0.40, 0.46

    box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type="reflective")
    surf_fuel = openmc.ZCylinder(r=r0)
    surf_zirc_int = openmc.ZCylinder(r=r1)
    surf_zirc_ext = openmc.ZCylinder(r=r2)
    z_bas = openmc.ZPlane(-hauteur / 2, boundary_type="reflective")
    z_haut = openmc.ZPlane(+hauteur / 2, boundary_type="reflective")

    reg_z = +z_bas & -z_haut
    cell_fuel = openmc.Cell(name="fuel", fill=mat_fuel, region=-surf_fuel & reg_z)
    cell_gap = openmc.Cell(name="gap", fill=None, region=+surf_fuel & -surf_zirc_int & reg_z)
    cell_clad = openmc.Cell(name="clad", fill=mat_clad, region=+surf_zirc_int & -surf_zirc_ext & reg_z)
    cell_mod = openmc.Cell(name="moderateur", fill=mat_eau, region=+surf_zirc_ext & -box & reg_z)

    geometry = openmc.Geometry([cell_fuel, cell_gap, cell_clad, cell_mod])
    geometry.export_to_xml()

    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left, entropy_mesh.upper_right = geometry.bounding_box
    entropy_mesh.dimension = (8, 8, 8)

    settings = openmc.Settings(
        batches=150,
        inactive=50,
        particles=2000,
        seed=42,
        run_mode="eigenvalue",
        entropy_mesh=entropy_mesh,
        source=openmc.IndependentSource(space=openmc.stats.Point(xyz=(0.0, 0.0, 0.0))),
    )
    settings.export_to_xml()

    # Homogénéisation spatiale sur tout l'univers de la cellule crayon
    mgxs_lib = mgxs.Library(geometry)
    mgxs_lib.energy_groups = mgxs.EnergyGroups(l_e_grp)
    mgxs_lib.mgxs_types = MGXS_TYPES
    mgxs_lib.domain_type = "universe"
    mgxs_lib.domains = [geometry.root_universe]
    mgxs_lib.build_library()

    tallies = openmc.Tallies()
    mgxs_lib.add_to_tallies(tallies)
    tallies.export_to_xml()

    if force or not os.path.exists(name_statepoint):
        print(f"=== [OpenMC] Calcul COEUR ({nb_groupes} groupe{'s' if nb_groupes > 1 else ''}) ===")
        openmc.run()
        os.replace(f"statepoint.{settings.batches}.h5", name_statepoint)

    sp = openmc.StatePoint(name_statepoint)
    mgxs_lib.load_from_statepoint(sp)
    return formater_bloc_mgxs("COEUR", mgxs_lib, geometry.root_universe, l_e_grp)


def calcul_eau(l_e_grp, nb_groupes, force=False):
    """Calcule les sections efficaces de l'eau pure du réflecteur (EAU) sous spectre de fission."""
    name_statepoint = f"statepoint_eau_{nb_groupes}grp.100.h5"

    _, _, mat_eau = creer_materiaux()
    materials = openmc.Materials([mat_eau])
    materials.cross_sections = XS_PATH
    materials.export_to_xml()

    pitch, hauteur = 1.26, 3.0
    box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type="reflective")
    z_bas = openmc.ZPlane(-hauteur / 2, boundary_type="reflective")
    z_haut = openmc.ZPlane(+hauteur / 2, boundary_type="reflective")

    cell_eau = openmc.Cell(name="eau_reflecteur", fill=mat_eau, region=-box & +z_bas & -z_haut)
    geometry = openmc.Geometry([cell_eau])
    geometry.export_to_xml()

    # Mode source fixe (spectre de Watt) car l'eau pure ne contient pas de matière fissile
    settings = openmc.Settings(
        batches=100,
        inactive=0,
        particles=5000,
        seed=42,
        run_mode="fixed source",
        source=openmc.IndependentSource(
            space=openmc.stats.Point(xyz=(0.0, 0.0, 0.0)),
            energy=openmc.stats.Watt(),
        ),
    )
    settings.export_to_xml()

    mgxs_lib = mgxs.Library(geometry)
    mgxs_lib.energy_groups = mgxs.EnergyGroups(l_e_grp)
    mgxs_lib.mgxs_types = MGXS_TYPES
    mgxs_lib.domain_type = "material"
    mgxs_lib.domains = [mat_eau]
    mgxs_lib.build_library()

    tallies = openmc.Tallies()
    mgxs_lib.add_to_tallies(tallies)
    tallies.export_to_xml()

    if force or not os.path.exists(name_statepoint):
        print(f"=== [OpenMC] Calcul EAU ({nb_groupes} groupe{'s' if nb_groupes > 1 else ''}) ===")
        openmc.run()
        os.replace(f"statepoint.{settings.batches}.h5", name_statepoint)

    sp = openmc.StatePoint(name_statepoint)
    mgxs_lib.load_from_statepoint(sp)
    return formater_bloc_mgxs("EAU", mgxs_lib, mat_eau, l_e_grp)


def calcul_mgxs(nb_groupes=2, force=False):
    if nb_groupes not in GROUPES_ENERGIE:
        raise ValueError("nb_groupes doit valoir 1 ou 2.")

    l_e_grp = GROUPES_ENERGIE[nb_groupes]
    fichier_sortie = f"omc_mgxs_mat_{nb_groupes}grp.txt"

    bloc_coeur = calcul_coeur(l_e_grp, nb_groupes, force=force)
    bloc_eau = calcul_eau(l_e_grp, nb_groupes, force=force)

    out = bloc_coeur + bloc_eau
    print(out)
    with open(fichier_sortie, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"Fichier écrit : {fichier_sortie}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calcul des sections efficaces homogénéisées COEUR (cellule REP) et EAU (réflecteur)."
    )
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
        help="Force la réexécution d'OpenMC même si les statepoints existent déjà.",
    )
    args = parser.parse_args()
    calcul_mgxs(nb_groupes=args.groupes, force=args.force)
