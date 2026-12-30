from omc import creer_materiaux, XS_PATH, GROUPES_ENERGIE
import numpy as np
import openmc
import matplotlib.pyplot as plt



#créer les différents matériaux
mat_fuel, mat_gaine, mat_eau= creer_materiaux()
materials = openmc.Materials([mat_fuel, mat_gaine, mat_eau])
materials.cross_sections = XS_PATH
materials.export_to_xml()


# Géométrie de la cellule crayon REP
pitch, hauteur = 1.26, 3.0
r0, r1, r2 = 0.39, 0.40, 0.46

surf_fuel      = openmc.ZCylinder(r=r0)
surf_zirc_int  = openmc.ZCylinder(r=r1)
surf_zirc_ext  = openmc.ZCylinder(r=r2)
z_bas  = openmc.ZPlane(-hauteur/2, boundary_type='reflective')
z_haut = openmc.ZPlane(+hauteur/2, boundary_type='reflective') 

cell_c_fuel  = openmc.Cell( name='fuel',  fill=mat_fuel,  region=-surf_fuel                          & +z_bas & -z_haut)
cell_c_gap   = openmc.Cell( name='gap',                   region=+surf_fuel & -surf_zirc_int         & +z_bas & -z_haut)
cell_c_gaine = openmc.Cell( name='gaine', fill=mat_gaine, region=+surf_zirc_int & -surf_zirc_ext     & +z_bas & -z_haut)
cell_c_eau   = openmc.Cell( name='eau',   fill=mat_eau,   region=+surf_zirc_ext                      & +z_bas & -z_haut)

uc = openmc.Universe(cells=[cell_c_fuel, cell_c_gap, cell_c_gaine, cell_c_eau])



#géométrie du coeur complet
nlat = 39
lattice = openmc.RectLattice(name='Lattice_toto')
lattice.lower_left = (0.0,0.0)
lattice.pitch = (pitch, pitch)
lattice.universes = [[uc] * nlat for _ in range(nlat)]

L_coeur = nlat * pitch     
L_tot = 2 * L_coeur         

x0 = openmc.XPlane(0.0, boundary_type="reflective")
y0 = openmc.YPlane(0.0, boundary_type="reflective")
xc = openmc.XPlane(L_coeur)
yc = openmc.YPlane(L_coeur)
x1 = openmc.XPlane(L_tot, boundary_type="vacuum")
y1 = openmc.YPlane(L_tot, boundary_type="vacuum")

zone_coeur = +x0 & -xc & +y0 & -yc 
zone_totale = +x0 & -x1 & +y0 & -y1 
cell_coeur = openmc.Cell(name='coeur', fill=lattice, region=zone_coeur & +z_bas & -z_haut)
cell_reflecteur = openmc.Cell(name='reflecteur', fill=mat_eau, region=zone_totale & ~zone_coeur & +z_bas & -z_haut)

geometry = openmc.Geometry([cell_coeur, cell_reflecteur])
geometry.export_to_xml()


# Parametres des simulations statistiques des neutrons
entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left  = (0.0, 0.0, -hauteur/2)
entropy_mesh.upper_right = (L_coeur, L_coeur, hauteur/2)
entropy_mesh.dimension   = (8, 8, 1)

settings = openmc.Settings(
                    batches = 150, #nombre de fois qu'on stimulent 8000 neutrons 
                    inactive = 50,  #le nombre de batchs qu'on considère pas dans le résultats 
                    particles = 8000,  #nombre de neutrons stimulés à chaque batchs
                    seed = 42,
                    run_mode = 'eigenvalue',
                    entropy_mesh = entropy_mesh,
                    source = openmc.IndependentSource(space=openmc.stats.Box(    (0.0, 0.0, -hauteur/2), (L_coeur, L_coeur, hauteur/2))),
                    ) #on a mis que la source est définie telle que les neutrons naissent à des endroits au hasard du coeur afin de limiter le nombre de batch inactive

settings.export_to_xml()

# Grille pour mesurer le flux : 1 maille = 1 crayon (1.26 cm)
# 39 mailles dans le coeur + 39 dans l'eau
n = 2*nlat
mesh = openmc.RegularMesh()
mesh.lower_left  = (0.0, 0.0, -hauteur/2)       
mesh.upper_right = (L_tot, L_tot, hauteur/2)    
mesh.dimension   = (n, n, 1) # 1 seule maille en z car coeur infini en hauteur                   


# flux, par case et par groupe
tally = openmc.Tally(name="flux")
tally.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter(GROUPES_ENERGIE[2])]
tally.scores = ["flux"]

# neutrons produits par fission, par case
tally_fis = openmc.Tally(name="fission")
tally_fis.filters = [openmc.MeshFilter(mesh)]
tally_fis.scores = ["nu-fission"]

#flux total
tallies = openmc.Tallies([tally, tally_fis])
tallies.export_to_xml()


if __name__ == "__main__":

    name_statepoint = f'statepoint.{settings.batches}.h5'
    #if not os.path.exists(name_statepoint):
    openmc.run()
    
    sp = openmc.StatePoint(name_statepoint)

    resultat = sp.get_tally(name="flux")

    flux = resultat.mean.reshape(n, n, 2)    # [y, x, groupe]    

    phi_th  = flux[:, :, 0]    # thermique : 0 à 0,625 eV
    phi_rap = flux[:, :, 1]    # rapide : au-dessus
    
    facteur = flux.size / flux.sum()
    phi_th  = phi_th * facteur
    phi_rap = phi_rap * facteur    
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, phi, titre in [(axes[0], phi_rap, "Flux rapide"),
                           (axes[1], phi_th, "Flux thermique")]:
        im = ax.imshow(phi, origin="lower", extent=[0, L_tot, 0, L_tot], cmap="inferno")
        ax.plot([0, L_coeur, L_coeur], [L_coeur, L_coeur, 0], "w--")
        ax.set_title(titre)
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        fig.colorbar(im, ax=ax)
    fig.savefig("flux_omc_2grp.png")
    
    np.savez("flux_omc_2grp.npz", phi_rapide=phi_rap.T, phi_thermique=phi_th.T,
             keff=sp.keff.n, keff_std=sp.keff.s)      
    
    
    
    
    fis = sp.get_tally(name="fission").mean.reshape(n, n) * facteur
    pos = (np.arange(n) + 0.5) * L_tot / n      # centre de chaque case

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
    for carte, nom, c in [(phi_rap, "Rapide", "green"),
                          (phi_th, "Thermique", "blue"),
                          (fis, "Fission", "red")]:
        ax1.plot(pos, carte[:3, :].mean(axis=0), color=c, label=nom)
        ax2.plot(pos, carte[:, :3].mean(axis=1), color=c, label=nom)

    for ax, axe in [(ax1, "x"), (ax2, "y")]:
        ax.axvline(L_coeur, color="gray", linestyle="--", label="Interface")
        ax.set_xlabel(f"{axe} (cm)")
        ax.set_ylabel("Flux")
        ax.legend()
    d = np.load("flux_diff_2grp.npz")
    print("keff diffusion =", d["keff"])
    

    phi_d = d["phi"]                                # [groupe, x, y]
    fis_d = (phi_d * d["nuSigmaf"]).sum(axis=0)     # fission des 2 groupes

    for carte, nom, c in [(phi_d[0], "Rapide", "green"),
                          (phi_d[1], "Thermique", "blue"),
                          (fis_d, "Fission", "red")]:
        ax1.plot(d["x"] - 0.5, carte[:, 0], color=c, linestyle="--", label=f"{nom} (diffusion)")
        ax2.plot(d["y"] - 0.5, carte[0, :], color=c, linestyle="--", label=f"{nom} (diffusion)")
        
    ax1.legend(fontsize="small")
    ax2.legend(fontsize="small")
    fig.savefig("profils_omc_2grp.png")