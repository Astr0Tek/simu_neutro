import os
import numpy as np
import openmc
import openmc.mgxs as mgxs
import matplotlib as mpl
import matplotlib.pyplot as plt
from calc_fct_utiles import dup, dupx
from pathlib import Path

#################################################### Materiaux
mat_fuel = openmc.Material( name          = 'fuel', 
                            temperature   = 300,
                            density       = 10,
                            density_units = "g/cm3",
                            components    = {"U235": 1,
                                             "U238": 19,
                                             "H1" : 1000},
                            percent_type  = "ao")


materials = openmc.Materials([mat_fuel])
materials.cross_sections = str(Path.home() / "projet/xsdata/omc/jeff33_all/_cross_sections.xml")
materials.export_to_xml()

#################################################### Surfaces
pitch, hauteur = 1.26, 3
box = openmc.model.RectangularPrism(width=pitch, height=pitch, boundary_type='reflective')
r0,r1,r2 = 0.39, 0.40, 0.46
surf_fuel      = openmc.ZCylinder(r=r0)
surf_zirc_int  = openmc.ZCylinder(r=r1)
surf_zirc_ext  = openmc.ZCylinder(r=r2)
z_bas  = openmc.ZPlane(-hauteur/2, boundary_type='reflective')
z_haut = openmc.ZPlane(+hauteur/2, boundary_type='reflective') # 'transmission', 'reflective', 'white', 'vacuum', 'periodic'

#################################################### Regions
reg_fuel  = -box                          & +z_bas & -z_haut


#################################################### Cellules
cell_fuel  = openmc.Cell( name='fuel', 
                          fill=mat_fuel, 
                          region=reg_fuel)


l_cell = [cell_fuel]
l_vol  = np.array([pitch**2]) * hauteur
geometry = openmc.Geometry(l_cell)
geometry.export_to_xml()

#################################################### Parametres

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left, entropy_mesh.upper_right = geometry.bounding_box
entropy_mesh.dimension=(8,8,8)

settings = openmc.Settings(
                    batches = 150,       
                    inactive = 50,
                    particles = 1000,
                    seed = 42,
                    run_mode = 'eigenvalue',
                    entropy_mesh = entropy_mesh,
                    source = openmc.IndependentSource(space=openmc.stats.Point(xyz=(0.0, 0.0, 0.0))),
                    )

settings.volume_calculations = [openmc.VolumeCalculation(l_cell, 1000000) ]
settings.export_to_xml()

#################################################### Plot

d_mat_2_color = { mat_fuel :[255,0, 0  ], }
l_plot = []
for axis, (L,H) in [["xy", (pitch, pitch)],
                    ["xz", (pitch, hauteur)],]:
    plot = openmc.SlicePlot()
    plot.basis = axis
    plot.origin = (0, 0, 0)
    plot.width = (L, H)
    n_pixel, r = 1000, L/H
    plot.pixels = (int(n_pixel*r), n_pixel) if r<1 else  (n_pixel, int(n_pixel/r))
    plot.color_by = 'material'
    plot.colors = d_mat_2_color
    l_plot += [plot]

plots = openmc.Plots(l_plot)
plots.export_to_xml()

#openmc.plot_geometry() 




#################################################### Tallys
l_nrj = np.geomspace(1e-5, 20e6, 1001)
filter_energy = openmc.EnergyFilter(l_nrj)
filter_cell = openmc.CellFilter(l_cell)

tally_spectre = openmc.Tally(name='det_spectre')
tally_spectre.filters = [filter_energy, filter_cell]
tally_spectre.scores = ['flux', "fission"]

tallies = openmc.Tallies( [tally_spectre] )




#################################################### XS moyennees
l_e_grp = [0.0, 0.15, 0.625, 1.15, 4.0, 6.4, 7, 9.1188e3, 0.8208e6, 2.2313e6, 20.0e6]
l_e_grp = [0.0, 0.625, 20.0e6]
mgxs_lib = mgxs.Library(geometry)
mgxs_lib.energy_groups = mgxs.EnergyGroups(l_e_grp)
mgxs_lib.mgxs_types = ['total', 'absorption', 'fission', 'nu-fission', 'scatter matrix', 'chi']
mgxs_lib.domain_type = 'universe'
mgxs_lib.domains = [geometry.root_universe]
mgxs_lib.build_library()
mgxs_lib.add_to_tallies(tallies)
tallies.export_to_xml()




if __name__ == "__main__":

    #openmc.calculate_volumes()
    #print("vs calcul direct :", l_vol)

    name_statepoint = f'statepoint.{settings.batches}.h5'
    if not os.path.exists(name_statepoint):
        openmc.run()

    sp = openmc.StatePoint(name_statepoint)
    fig, ax1 = plt.subplots(1, 1, figsize=(12, 10), sharex=True, layout="constrained")
    tally = sp.get_tally(name="det_spectre")                                        # chargement tally 
    print("tally.mean.shape", tally.mean.shape)                                     # filtes, iso, scores
    id_score = 0
    l_v = tally.mean[:,0,id_score]                                                  # valeurs moyennes
    l_s = tally.std_dev[:,0,id_score]                                               # std                       
    l_c = tally.find_filter(openmc.CellFilter).bins                                # recup possible de binning en cell  
    l_e = tally.find_filter(openmc.EnergyFilter).bins                              # recup possible de binning en energie  
    ll_v = l_v.reshape((len(l_nrj)-1, len(l_cell)))
    ll_s = l_s.reshape((len(l_nrj)-1, len(l_cell)))
    l_dleth = np.log(l_nrj[1:])-np.log(l_nrj[:-1])                                  # normalisation par lethargie
    print(ll_v.shape)
    for ic, cell in enumerate(l_cell):
        l_v, l_s = ll_v[:, ic]/l_dleth, ll_s[:, ic]/l_dleth
        l_v, l_s = l_v/l_vol[ic], l_s/l_vol[ic]
        c = [(1,0,0), (0,0.6,1), (0,0,1), (0.6,0,0.6)][ic]
        ax1.plot(dupx(l_nrj),dup(l_v),  c=c, linewidth="2", label=cell.name)         # plot
        ax1.fill_between(dupx(l_nrj), dup(l_v+l_s), dup(l_v-l_s), facecolor=c, alpha=0.2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.tick_params(axis='both', which='both')
    ax1.legend(loc='best', ncol=2)
    ax1.set_ylim([l_v.max()/1000,l_v.max()*2])
    ax1.set_xlabel(r"Energy [eV]")
    ax1.set_ylabel(r"Flux [cm/leth/src]")
    ax1.set_ylabel(r"Flux [/cm$^2$/leth/src]")
    #plt.show()


    mgxs_lib.load_from_statepoint(sp)
    n = len(l_e_grp)-1
    out = " "+" ".join(map(lambda v:f"{v:12}", "emin emax total fission abs nu-fission chi".split()+[f"scat_{i}" for i in range(n)])) + "\n"
    for i in range(n):
        l_val = [l_e_grp[i], l_e_grp[i+1]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'total'     ).get_pandas_dataframe(xs_type='macro')["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'fission'   ).get_pandas_dataframe(xs_type='macro')["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'absorption').get_pandas_dataframe(xs_type='macro')["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'nu-fission').get_pandas_dataframe(xs_type='macro')["mean"][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'chi'       ).get_pandas_dataframe(xs_type='macro')["mean"][i]]
         
        for j in range(n):
            l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'scatter matrix').get_pandas_dataframe(xs_type='macro')["mean"][i*n + j]]
        out += " ".join(map(lambda v:f"{v:12.5e}", l_val)) + "\n"
    print(out)

    out = " "+" ".join(map(lambda v:f"{v:12}", "emin emax total fission abs nu-fission chi".split()+[f"scat_{i}" for i in range(n)])) + "\n"
    for i in range(n):
        l_val = [l_e_grp[i], l_e_grp[i+1]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'total'     ).get_pandas_dataframe(xs_type='macro')["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'fission'   ).get_pandas_dataframe(xs_type='macro')["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'absorption').get_pandas_dataframe(xs_type='macro')["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'nu-fission').get_pandas_dataframe(xs_type='macro')["std. dev."][i]]
        l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'chi'       ).get_pandas_dataframe(xs_type='macro')["std. dev."][i]]
         
        for j in range(n):
            l_val += [mgxs_lib.get_mgxs(geometry.root_universe, 'scatter matrix').get_pandas_dataframe(xs_type='macro')["std. dev."][i*n + j]]
        out += " ".join(map(lambda v:f"{v:12.5e}", l_val)) + "\n"
    print(out)

    open("omc_mgxs.txt", "w").write(out)
