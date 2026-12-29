import os
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt


def charger_mgxs_openmc(
    fichier_mgxs,
    mat_zone1="COEUR",
    mat_zone2="EAU",
    nb_groupes=None,
    script_omc="omc.py",
):
    """Lit un fichier de sections efficaces généré par OpenMC (1 ou 2 groupes).

    Si `fichier_mgxs` n'existe pas encore, lance automatiquement `script_omc`
    avec l'option `-g <nb_groupes>` pour le générer.
    """
    if not os.path.exists(fichier_mgxs):
        chemin_script = script_omc
        if chemin_script and not os.path.exists(chemin_script):
            candidat = os.path.join(os.path.dirname(os.path.abspath(__file__)), chemin_script)
            if os.path.exists(candidat):
                chemin_script = candidat

        if not chemin_script or not os.path.exists(chemin_script):
            raise FileNotFoundError(
                f"Le fichier '{fichier_mgxs}' n'existe pas et le script OpenMC '{script_omc}' est introuvable."
            )
        cmd = [sys.executable, chemin_script]
        if nb_groupes is not None:
            cmd += ["-g", str(nb_groupes)]
        print(f"[OpenMC] '{fichier_mgxs}' absent -> exécution de : {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        if not os.path.exists(fichier_mgxs):
            raise FileNotFoundError(
                f"Le script '{chemin_script}' s'est terminé sans créer '{fichier_mgxs}'."
            )

    donnees = {}
    mat_courant = None
    lecture_moyennes = False
    entetes = None

    with open(fichier_mgxs, "r", encoding="utf-8") as f:
        for ligne in f:
            s = ligne.strip()
            if not s:
                continue

            if s.startswith("====") and "MATERIAU" in s:
                nom = s.split(":", 1)[1].replace("=", "").strip().upper()
                mat_courant = nom
                donnees[mat_courant] = []
                lecture_moyennes = False
                entetes = None
            elif s.startswith("# MOYENNES"):
                lecture_moyennes = True
                entetes = None
            elif s.startswith("# ECARTS-TYPES"):
                lecture_moyennes = False
            elif lecture_moyennes and mat_courant is not None:
                morceaux = s.split()
                if entetes is None:
                    entetes = morceaux
                else:
                    valeurs = {}
                    for cle, val_str in zip(entetes, morceaux):
                        val = float(val_str)
                        valeurs[cle] = 0.0 if np.isnan(val) else val
                    donnees[mat_courant].append(valeurs)

    z1_key = mat_zone1.upper()
    z2_key = mat_zone2.upper()
    if z1_key not in donnees:
        raise KeyError(f"Matériau '{mat_zone1}' introuvable dans '{fichier_mgxs}'. Disponibles : {list(donnees.keys())}")
    if z2_key not in donnees:
        raise KeyError(f"Matériau '{mat_zone2}' introuvable dans '{fichier_mgxs}'. Disponibles : {list(donnees.keys())}")

    # Réordonne par vitesse décroissante (1/v croissant) : 0 = rapide, 1 = thermique
    for cle in (z1_key, z2_key):
        donnees[cle].sort(key=lambda d: d["1/v"])

    return donnees[z1_key], donnees[z2_key]


class Diffusion2DBase:
    """Classe de base pour la résolution 2D aux différences finies de la diffusion neutronique."""

    def __init__(
        self,
        xmin=0.0,
        xmid=50.0,
        xmax=100.0,
        ymin=0.0,
        ymid=50.0,
        ymax=100.0,
        dx=1.0,
        dy=1.0,
        reflecteur=True,
        cl_ext="zero",
    ):
        self.xmin, self.xmid, self.xmax, self.dx = xmin, xmid, xmax, dx
        self.ymin, self.ymid, self.ymax, self.dy = ymin, ymid, ymax, dy
        self.reflecteur = reflecteur
        self.cl_ext = cl_ext

        self.l_x = np.arange(xmin, xmax, dx)
        self.l_y = np.arange(ymin, ymax, dy)

        l_zone1x = np.array([(1.0 if x < xmid else 0.0) for x in self.l_x])
        l_zone1y = np.array([(1.0 if y < ymid else 0.0) for y in self.l_y])

        self.zone1 = np.outer(l_zone1x, l_zone1y)
        self.zone2 = 1.0 - self.zone1

        self.phi = None
        self.D = None
        self.keff = 1.0

    def _init_D_interfaces(self):
        """Calcule les moyennes harmoniques de D aux interfaces des mailles intérieures."""
        D_centre = self.D[..., 1:-1, 1:-1]

        D_droite = self.D[..., 2:, 1:-1]
        D_gauche = self.D[..., :-2, 1:-1]
        self.D_inter_droite = 1.0 / ((1.0 / D_centre + 1.0 / D_droite) / 2.0)
        self.D_inter_gauche = 1.0 / ((1.0 / D_centre + 1.0 / D_gauche) / 2.0)

        D_haut = self.D[..., 1:-1, 2:]
        D_bas = self.D[..., 1:-1, :-2]
        self.D_inter_haut = 1.0 / ((1.0 / D_centre + 1.0 / D_haut) / 2.0)
        self.D_inter_bas = 1.0 / ((1.0 / D_centre + 1.0 / D_bas) / 2.0)

    def norm(self):
        """Normalise le flux pour maintenir une moyenne globale égale à 1."""
        self.phi *= self.phi.size / self.phi.sum()

    def applique_cond_limite(self):
        """Applique la symétrie en x=0, y=0 et la condition extérieure (flux nul ou réflexion)."""
        self.phi[..., 0, :] = self.phi[..., 1, :]
        self.phi[..., :, 0] = self.phi[..., :, 1]
        if self.cl_ext == "reflexion":
            self.phi[..., -1, :] = self.phi[..., -2, :]
            self.phi[..., :, -1] = self.phi[..., :, -2]
        else:
            self.phi[..., -1, :] = 0.0
            self.phi[..., :, -1] = 0.0

    def _calcul_diffusion(self):
        """Calcule l'opérateur conservatif div(D grad(phi)) sur les mailles intérieures."""
        flux_d = self.D_inter_droite * (self.phi[..., 2:, 1:-1] - self.phi[..., 1:-1, 1:-1])
        flux_g = self.D_inter_gauche * (self.phi[..., 1:-1, 1:-1] - self.phi[..., :-2, 1:-1])
        flux_h = self.D_inter_haut * (self.phi[..., 1:-1, 2:] - self.phi[..., 1:-1, 1:-1])
        flux_b = self.D_inter_bas * (self.phi[..., 1:-1, 1:-1] - self.phi[..., 1:-1, :-2])
        return (flux_d - flux_g) / (self.dx**2) + (flux_h - flux_b) / (self.dy**2)


class Diffusion1Grp(Diffusion2DBase):
    """Solveur de diffusion neutronique 2D instationnaire à 1 groupe d'énergie."""

    def __init__(
        self,
        xmin=0.0,
        xmid=50.0,
        xmax=100.0,
        ymin=0.0,
        ymid=50.0,
        ymax=100.0,
        dx=1.0,
        dy=1.0,
        t_max=1e-2,
        nb_plot=20,
        reflecteur=True,
        cl_ext="zero",
        fichier_mgxs=None,
        script_omc="omc.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_diff_1grp.npz",
        fichier_png="flux_2D_1grp.png",
    ):
        super().__init__(xmin, xmid, xmax, ymin, ymid, ymax, dx, dy, reflecteur, cl_ext)
        self.t_max = t_max
        self.nb_plot = nb_plot
        self.fichier_npz = fichier_npz
        self.fichier_png = fichier_png

        if fichier_mgxs is not None:
            grp_z1, grp_z2 = charger_mgxs_openmc(
                fichier_mgxs,
                mat_zone1=mat_zone1,
                mat_zone2=mat_zone2,
                nb_groupes=1,
                script_omc=script_omc,
            )
            if len(grp_z1) != 1:
                raise ValueError(f"'{fichier_mgxs}' contient {len(grp_z1)} groupes (1 attendu pour Diffusion1Grp).")
            c0, e0 = grp_z1[0], grp_z2[0]
            z1 = self.zone1 if self.reflecteur else np.ones_like(self.zone1)
            z2 = self.zone2 if self.reflecteur else np.zeros_like(self.zone1)

            self.D = c0["D"] * z1 + e0["D"] * z2
            self.nuSigmaf = c0["nu-fission"] * z1 + e0["nu-fission"] * z2
            self.Sigmaa = c0["abs"] * z1 + e0["abs"] * z2
            self.inv_v = c0["1/v"] * z1 + e0["1/v"] * z2
        elif self.reflecteur:
            self.D = 5.61921e-01 * self.zone1 + 4.39014e-01 * self.zone2
            self.nuSigmaf = 3.83904e-02 * self.zone1 + 0.00000e+00 * self.zone2
            self.Sigmaa = 2.75549e-02 * self.zone1 + 3.58243e-03 * self.zone2
            self.inv_v = 6.74981e-07 * self.zone1 + 7.17293e-07 * self.zone2
        else:
            shape = (len(self.l_x), len(self.l_y))
            self.D = 5.61921e-01 * np.ones(shape)
            self.nuSigmaf = 3.83904e-02 * np.ones(shape)
            self.Sigmaa = 2.75549e-02 * np.ones(shape)
            self.inv_v = 6.74981e-07 * np.ones(shape)

        self.phi = np.ones((len(self.l_x), len(self.l_y)))
        self.dt = 0.9 / (2 * (self.D / self.inv_v).max() * (1 / dx**2 + 1 / dy**2))
        self._init_D_interfaces()

    def sauvegarder(self, fichier_npz=None):
        """Sauvegarde les résultats 1 groupe dans un fichier .npz."""
        cible = fichier_npz or self.fichier_npz
        if cible:
            np.savez(
                cible,
                x=self.l_x,
                y=self.l_y,
                phi=self.phi,
                nuSigmaf=self.nuSigmaf,
                keff=self.keff,
                xmid=self.xmid,
                ymid=self.ymid,
            )
            print(f"[1 grp] Résultats sauvegardés dans '{cible}'")

    def _init_fig(self):
        fig, axes = plt.subplot_mosaic(
            [["x", "map"],
             ["y", "map"]],
            figsize=(13, 6),
            layout="constrained",
            width_ratios=[1.1, 1],
        )
        fig.canvas.manager.set_window_title("Diffusion 2D - 1 Groupe")
        return fig, axes["x"], axes["y"], axes["map"]

    def _finalise_fig(self, fig, ax1, ax2, ax_map):
        ax1.axvline(self.xmid, color="gray", linestyle="--", label="Interface")
        ax1.set_xlabel(r"$x$ (cm)")
        ax1.set_ylabel(r"Flux $\phi(x, 0)$")
        ax1.legend(loc="best", ncol=3, fontsize="small")

        ax2.axvline(self.ymid, color="gray", linestyle="--", label="Interface")
        ax2.set_xlabel(r"$y$ (cm)")
        ax2.set_ylabel(r"Flux $\phi(0, y)$")
        ax2.legend(loc="best", ncol=3, fontsize="small")

        im = ax_map.imshow(
            self.phi.T,
            origin="lower",
            extent=[self.xmin, self.xmax, self.ymin, self.ymax],
            cmap="inferno",
            aspect="equal",
        )
        ax_map.plot(
            [self.xmin, self.xmid, self.xmid],
            [self.ymid, self.ymid, self.ymin],
            color="white",
            linestyle="--",
            linewidth=1.2,
            label="Interface",
        )
        ax_map.set_xlabel(r"$x$ (cm)")
        ax_map.set_ylabel(r"$y$ (cm)")
        ax_map.set_title(rf"Flux final 1 groupe ($k_{{\mathrm{{eff}}}} = {self.keff:.4f}$)")
        ax_map.legend(loc="upper right")
        fig.colorbar(im, ax=ax_map, label=r"Flux $\phi(x, y)$")

        if self.fichier_png:
            fig.savefig(self.fichier_png)

    def run(self, show=True):
        """Lance l'intégration temporelle, sauvegarde les résultats et génère la figure."""
        print(f"=== Simulation 1 groupe (dt = {self.dt:.3e} s) ===")
        fig, ax1, ax2, ax_map = self._init_fig()

        self.applique_cond_limite()
        t = 0.0
        last_t_plot = 0.0
        self.keff = 1.0
        i = 0

        while t < self.t_max:
            diffusion = self._calcul_diffusion()
            absorption = self.phi[1:-1, 1:-1] * self.Sigmaa[1:-1, 1:-1]
            production = self.phi[1:-1, 1:-1] * self.nuSigmaf[1:-1, 1:-1] / self.keff

            old_tot = self.phi.sum()
            self.phi[1:-1, 1:-1] += (diffusion - absorption + production) * self.dt / self.inv_v[1:-1, 1:-1]
            self.applique_cond_limite()

            var = self.phi.sum() - old_tot
            self.keff += 0.0001 if var > 0 else -0.0001

            t += self.dt
            i += 1
            self.norm()

            if t >= last_t_plot + self.t_max / (self.nb_plot + 1e-3):
                r = min(1.0, t / self.t_max)
                print(f"[1 grp] i={i} t={t:.3e} r={r:.2f} keff={self.keff:.5f} var={var:.3e}")
                c = (r, 0, 1 - r)
                ax1.plot(self.l_x, self.phi[:, 0], label=f"t={t:.1e}", c=c)
                ax2.plot(self.l_y, self.phi[0, :], label=f"t={t:.1e}", c=c)
                last_t_plot = t

        self.sauvegarder()
        self._finalise_fig(fig, ax1, ax2, ax_map)
        if show:
            plt.show()
        return self


class Diffusion2Grp(Diffusion2DBase):
    """Solveur de diffusion neutronique 2D instationnaire à 2 groupes d'énergie (rapide & thermique)."""

    def __init__(
        self,
        xmin=0.0,
        xmid=50.0,
        xmax=100.0,
        ymin=0.0,
        ymid=50.0,
        ymax=100.0,
        dx=1.0,
        dy=1.0,
        t_max=1e-3,
        nb_plot=6,
        reflecteur=True,
        cl_ext="zero",
        fichier_mgxs=None,
        script_omc="omc.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_diff_2grp.npz",
        fichier_png="flux_2D_2grp.png",
    ):
        super().__init__(xmin, xmid, xmax, ymin, ymid, ymax, dx, dy, reflecteur, cl_ext)
        self.t_max = t_max
        self.nb_plot = nb_plot
        self.fichier_npz = fichier_npz
        self.fichier_png = fichier_png

        z1 = self.zone1 if self.reflecteur else np.ones_like(self.zone1)
        z2 = self.zone2 if self.reflecteur else np.zeros_like(self.zone1)

        if fichier_mgxs is not None:
            grp_z1, grp_z2 = charger_mgxs_openmc(
                fichier_mgxs,
                mat_zone1=mat_zone1,
                mat_zone2=mat_zone2,
                nb_groupes=2,
                script_omc=script_omc,
            )
            if len(grp_z1) != 2:
                raise ValueError(f"'{fichier_mgxs}' contient {len(grp_z1)} groupes (2 attendus pour Diffusion2Grp).")

            # Après tri par 1/v croissant : index 0 = rapide, index 1 = thermique
            c0, c1 = grp_z1[0], grp_z1[1]
            e0, e1 = grp_z2[0], grp_z2[1]

            self.D = np.array([
                c0["D"] * z1 + e0["D"] * z2,
                c1["D"] * z1 + e1["D"] * z2,
            ])
            self.nuSigmaf = np.array([
                c0["nu-fission"] * z1 + e0["nu-fission"] * z2,
                c1["nu-fission"] * z1 + e1["nu-fission"] * z2,
            ])
            self.Sigmaa = np.array([
                c0["abs"] * z1 + e0["abs"] * z2,
                c1["abs"] * z1 + e1["abs"] * z2,
            ])
            self.chi = np.array([
                c0["chi"] * z1 + e0["chi"] * z2,
                c1["chi"] * z1 + e1["chi"] * z2,
            ])
            self.inv_v = np.array([
                c0["1/v"] * z1 + e0["1/v"] * z2,
                c1["1/v"] * z1 + e1["1/v"] * z2,
            ])

            # Ralentissement rapide -> thermique (colonne correspondant à l'indice OpenMC du groupe thermique)
            idx_th_omc = int(round(c1["gpr"]))
            idx_rap_omc = int(round(c0["gpr"]))
            self.sigma_1to2 = c0[f"scat_{idx_th_omc}"] * z1 + e0[f"scat_{idx_th_omc}"] * z2
            self.sigma_2to1 = c1[f"scat_{idx_rap_omc}"] * z1 + e1[f"scat_{idx_rap_omc}"] * z2
        else:
            # Constantes par défaut (0: rapide, 1: thermique)
            l_e0 = list(map(float, "0.00000e+00  6.25000e-01  2.00000e+07  9.09666e-01  0.00000e+00  4.05551e-04  0.00000e+00  0.00000e+00  6.29867e-08  8.51667e-01  3.47425e-01  5.50132e-04".split()))
            l_e1 = list(map(float, "1.00000e+00  0.00000e+00  6.25000e-01  2.86150e+00  0.00000e+00  1.54689e-02  0.00000e+00  0.00000e+00  3.16542e-06  1.56103e-01  4.36045e-02  2.11874e+00".split()))
            l_c0 = list(map(float, "0.00000e+00  6.25000e-01  2.00000e+07  6.80206e-01  2.60827e-03  9.27672e-03  6.64232e-03  1.00000e+00  6.14754e-08  9.26157e-01  3.35947e-01  4.81136e-04".split()))
            l_c1 = list(map(float, "1.00000e+00  0.00000e+00  6.25000e-01  1.97249e+00  6.78461e-02  1.00190e-01  1.64553e-01  0.00000e+00  3.11297e-06  2.19267e-01  2.57600e-02  1.44631e+00".split()))

            cles = "gpr emin emax total fission abs nu-fission chi 1/v D scat_j<1 scat_j<2".split()
            d_id = {key: i for i, key in enumerate(cles)}

            self.D = np.array([
                l_c0[d_id["D"]] * z1 + l_e0[d_id["D"]] * z2,
                l_c1[d_id["D"]] * z1 + l_e1[d_id["D"]] * z2,
            ])
            self.nuSigmaf = np.array([
                l_c0[d_id["nu-fission"]] * z1 + l_e0[d_id["nu-fission"]] * z2,
                l_c1[d_id["nu-fission"]] * z1 + l_e1[d_id["nu-fission"]] * z2,
            ])
            self.Sigmaa = np.array([
                l_c0[d_id["abs"]] * z1 + l_e0[d_id["abs"]] * z2,
                l_c1[d_id["abs"]] * z1 + l_e1[d_id["abs"]] * z2,
            ])
            self.chi = np.array([
                l_c0[d_id["chi"]] * z1 + l_e0[d_id["chi"]] * z2,
                l_c1[d_id["chi"]] * z1 + l_e1[d_id["chi"]] * z2,
            ])
            self.inv_v = np.array([
                l_c0[d_id["1/v"]] * z1 + l_e0[d_id["1/v"]] * z2,
                l_c1[d_id["1/v"]] * z1 + l_e1[d_id["1/v"]] * z2,
            ])
            self.sigma_1to2 = l_c1[d_id["scat_j<1"]] * z1 + l_e1[d_id["scat_j<1"]] * z2
            self.sigma_2to1 = np.zeros_like(self.sigma_1to2)

        self.phi = np.ones((2, len(self.l_x), len(self.l_y)))
        self.dt = 0.5 / (2 * (self.D / self.inv_v).max() * (1 / dx**2 + 1 / dy**2))
        self._init_D_interfaces()

    def sauvegarder(self, fichier_npz=None):
        """Sauvegarde les résultats 2 groupes (rapide, thermique et total) dans un fichier .npz."""
        cible = fichier_npz or self.fichier_npz
        if cible:
            np.savez(
                cible,
                x=self.l_x,
                y=self.l_y,
                phi=self.phi,
                phi_rapide=self.phi[0],
                phi_thermique=self.phi[1],
                nuSigmaf=self.nuSigmaf,
                keff=self.keff,
                xmid=self.xmid,
                ymid=self.ymid,
            )
            print(f"[2 grp] Résultats sauvegardés dans '{cible}'")

    def _init_fig(self):
        fig, axes = plt.subplot_mosaic(
            [["x", "map0", "map1"],
             ["y", "map0", "map1"]],
            figsize=(16, 5.5),
            layout="constrained",
            width_ratios=[1.3, 1, 1],
        )
        fig.canvas.manager.set_window_title("Diffusion 2D - 2 Groupes")
        return fig, axes["x"], axes["y"], axes["map0"], axes["map1"]

    def _finalise_fig(self, fig, ax1, ax2, ax_map0, ax_map1):
        for ax, pos_inter, label_axe, label_flux in [
            (ax1, self.xmid, r"$x$ (cm)", r"Flux $\phi(x, 0)$"),
            (ax2, self.ymid, r"$y$ (cm)", r"Flux $\phi(0, y)$"),
        ]:
            ax.axvline(pos_inter, color="gray", linestyle="--", label="Interface")
            ax.plot([], [], label="Rapide", c=[0, 0.75, 0])
            ax.plot([], [], label="Thermique", c=[0, 0, 1])
            ax.plot([], [], label="Fission", c=[1, 0, 0])
            ax.set_xlabel(label_axe)
            ax.set_ylabel(label_flux)
            ax.legend(loc="best", ncol=3, fontsize="x-small")

        im0 = ax_map0.imshow(
            self.phi[0].T,
            origin="lower",
            extent=[self.xmin, self.xmax, self.ymin, self.ymax],
            cmap="inferno",
            aspect="equal",
        )
        ax_map0.plot(
            [self.xmin, self.xmid, self.xmid],
            [self.ymid, self.ymid, self.ymin],
            "w--",
            lw=1.2,
            label="Interface",
        )
        ax_map0.set_xlabel(r"$x$ (cm)")
        ax_map0.set_ylabel(r"$y$ (cm)")
        ax_map0.set_title(r"Flux rapide $\phi_0(x, y)$")
        ax_map0.legend(loc="upper right", fontsize="small")
        fig.colorbar(im0, ax=ax_map0, shrink=0.8)

        im1 = ax_map1.imshow(
            self.phi[1].T,
            origin="lower",
            extent=[self.xmin, self.xmax, self.ymin, self.ymax],
            cmap="inferno",
            aspect="equal",
        )
        ax_map1.plot(
            [self.xmin, self.xmid, self.xmid],
            [self.ymid, self.ymid, self.ymin],
            "w--",
            lw=1.2,
            label="Interface",
        )
        ax_map1.set_xlabel(r"$x$ (cm)")
        ax_map1.set_ylabel(r"$y$ (cm)")
        ax_map1.set_title(rf"Flux thermique $\phi_1(x, y)$ ($k_{{\mathrm{{eff}}}} = {self.keff:.4f}$)")
        ax_map1.legend(loc="upper right", fontsize="small")
        fig.colorbar(im1, ax=ax_map1, shrink=0.8)

        if self.fichier_png:
            fig.savefig(self.fichier_png)

    def run(self, show=True):
        """Lance l'intégration temporelle à 2 groupes, sauvegarde les résultats et génère la figure."""
        print(f"=== Simulation 2 groupes (dt = {self.dt:.3e} s) ===")
        fig, ax1, ax2, ax_map0, ax_map1 = self._init_fig()

        self.applique_cond_limite()
        t = 0.0
        last_t_plot = 0.0
        self.keff = 1.0
        i = 0
        scatering = np.zeros_like(self.D[:, 1:-1, 1:-1])

        while t < self.t_max:
            diffusion = self._calcul_diffusion()
            absorption = self.phi[:, 1:-1, 1:-1] * self.Sigmaa[:, 1:-1, 1:-1]
            production = (
                (self.phi[:, 1:-1, 1:-1] * self.nuSigmaf[:, 1:-1, 1:-1]).sum(axis=0)
                * self.chi[:, 1:-1, 1:-1]
                / self.keff
            )

            ralent_1to2 = self.sigma_1to2[1:-1, 1:-1] * self.phi[0, 1:-1, 1:-1]
            ralent_2to1 = self.sigma_2to1[1:-1, 1:-1] * self.phi[1, 1:-1, 1:-1]
            scatering[0] = -ralent_1to2 + ralent_2to1
            scatering[1] = +ralent_1to2 - ralent_2to1

            old_tot = self.phi.sum()
            self.phi[:, 1:-1, 1:-1] += (
                (diffusion - absorption + production + scatering) * self.dt / self.inv_v[:, 1:-1, 1:-1]
            )
            self.applique_cond_limite()

            var = self.phi.sum() - old_tot
            self.keff += 0.0001 if var > 0 else -0.0001

            t += self.dt
            i += 1
            self.norm()

            if t >= last_t_plot + self.t_max / (self.nb_plot + 1e-3):
                r = min(1.0, t / self.t_max)
                print(f"[2 grp] i={i} t={t:.3e} r={r:.2f} keff={self.keff:.5f} var={var:.3e}")
                a = 0.3 + 0.7 * r**2

                # Profils selon x (en y = 0)
                ax1.plot(self.l_x, self.phi[0, :, 0], alpha=a, c=[0, 0.8, 0])
                ax1.plot(self.l_x, self.phi[1, :, 0], alpha=a, c=[0, 0, 1])
                ax1.plot(self.l_x, (self.phi[:, :, 0] * self.nuSigmaf[:, :, 0]).sum(axis=0), alpha=a, c=[1, 0, 0])
                ax1.plot([], [], label=f"t={t:.1e}", alpha=a, c=[0, 0, 0])

                # Profils selon y (en x = 0)
                ax2.plot(self.l_y, self.phi[0, 0, :], alpha=a, c=[0, 0.8, 0])
                ax2.plot(self.l_y, self.phi[1, 0, :], alpha=a, c=[0, 0, 1])
                ax2.plot(self.l_y, (self.phi[:, 0, :] * self.nuSigmaf[:, 0, :]).sum(axis=0), alpha=a, c=[1, 0, 0])
                ax2.plot([], [], label=f"t={t:.1e}", alpha=a, c=[0, 0, 0])

                last_t_plot = t

        self.sauvegarder()
        self._finalise_fig(fig, ax1, ax2, ax_map0, ax_map1)
        if show:
            plt.show()
        return self


if __name__ == "__main__":
    # =========================================================================
    # 1. Échelle cœur : quart de REP 900 (aire équivalente + 30 cm d'eau)
    # =========================================================================
    sim1_rep = Diffusion1Grp(
        xmin=0.0,
        xmid=134.0,
        xmax=164.0,
        ymin=0.0,
        ymid=134.0,
        ymax=164.0,
        dx=2.0,
        dy=2.0,
        t_max=1e-2,
        reflecteur=True,
        cl_ext="zero",
        fichier_mgxs="omc_mgxs_mat_1grp.txt",
        script_omc="omc_5.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_rep900_1grp.npz",
        fichier_png="flux_rep900_1grp.png",
    )
    sim1_rep.run(show=False)

    sim2_rep = Diffusion2Grp(
        xmin=0.0,
        xmid=134.0,
        xmax=164.0,
        ymin=0.0,
        ymid=134.0,
        ymax=164.0,
        dx=2.0,
        dy=2.0,
        t_max=4e-3,
        reflecteur=True,
        cl_ext="zero",
        fichier_mgxs="omc_mgxs_mat_2grp.txt",
        script_omc="omc_5.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_rep900_2grp.npz",
        fichier_png="flux_rep900_2grp.png",
    )
    sim2_rep.run(show=False)

    # =========================================================================
    # 2. Échelle cellule : quart de cellule crayon REP (pitch / 2 = 0.63 cm)
    #    COEUR seul (déjà homogénéisé par omc_5.py) + réflexion -> mesure k_inf
    # =========================================================================
    sim1_cell = Diffusion1Grp(
        xmin=0.0,
        xmid=0.63,
        xmax=0.63,
        ymin=0.0,
        ymid=0.63,
        ymax=0.63,
        dx=0.21,
        dy=0.21,
        t_max=1e-4,
        reflecteur=False,
        cl_ext="reflexion",
        fichier_mgxs="omc_mgxs_mat_1grp.txt",
        script_omc="omc_5.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_cellule_1grp.npz",
        fichier_png="flux_cellule_1grp.png",
    )
    sim1_cell.run(show=False)

    sim2_cell = Diffusion2Grp(
        xmin=0.0,
        xmid=0.63,
        xmax=0.63,
        ymin=0.0,
        ymid=0.63,
        ymax=0.63,
        dx=0.21,
        dy=0.21,
        t_max=1.5e-4,
        reflecteur=False,
        cl_ext="reflexion",
        fichier_mgxs="omc_mgxs_mat_2grp.txt",
        script_omc="omc_5.py",
        mat_zone1="COEUR",
        mat_zone2="EAU",
        fichier_npz="flux_cellule_2grp.npz",
        fichier_png="flux_cellule_2grp.png",
    )
    sim2_cell.run(show=False)

    # Comparaison des deux échelles (fuites globales du REP 900 vs réseau infini)
    print("\n=== Comparaison des échelles ===")
    print(f"1 grp : k_inf (cellule) = {sim1_cell.keff:.5f} | k_eff (REP 900) = {sim1_rep.keff:.5f} | Δk = {sim1_cell.keff - sim1_rep.keff:.5f}")
    print(f"2 grp : k_inf (cellule) = {sim2_cell.keff:.5f} | k_eff (REP 900) = {sim2_rep.keff:.5f} | Δk = {sim2_cell.keff - sim2_rep.keff:.5f}")

    # Ouvre simultanément les quatre fenêtres Matplotlib
    plt.show()
