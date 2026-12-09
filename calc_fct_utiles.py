
import os, sys
import numpy as np



##################################################################### fonctions utiles utilisees dans plusieurs scripts

def tex(s):                                                         # conversion str pour format latex
        s = s.replace(" ","~")
        return r"$\rm{"+s+r"}$"

def dup(l):                                                         # duplique les elements d'une liste pour affichage en escalier
    r = []
    for v in l:
        r += [v,v]
    return np.array(r)

def dupx(l):                                                        # idem pour l'axe de x
    return dup(l)[1:-1]

def projette_continue2continue(l_xs_e, l_xs_v, l_xs_out):          # fonction projetant la valeur une courbe continue sur une autre continue
    l_xs_e = np.asarray(l_xs_e, dtype=float)
    l_xs_v = np.asarray(l_xs_v, dtype=float)
    l_xs_out = np.asarray(l_xs_out, dtype=float)
    l_v_out = np.interp(l_xs_out, l_xs_e, l_xs_v, left=l_xs_v[0], right=l_xs_v[-1])    
    return l_v_out

def projette_continue2binee(l_xs_e, l_xs_v, l_e_piquet):            # fonction projetant la valeur une courbe continue dans des bins
    l_xs_e = np.asarray(l_xs_e, dtype=float)
    l_xs_v = np.asarray(l_xs_v, dtype=float)
    l_e_piquet = np.asarray(l_e_piquet, dtype=float)
    mask = (l_xs_e >= l_e_piquet[0]) & (l_xs_e <= l_e_piquet[-1])
    xs_inner = l_xs_e[mask]    
    combined_x = np.unique(np.concatenate([xs_inner, l_e_piquet]))
    combined_v = np.interp(combined_x, l_xs_e, l_xs_v)
    dx = np.diff(combined_x)
    areas = dx * (combined_v[:-1] + combined_v[1:]) / 2.0
    segs = dx
    cum_areas = np.concatenate([[0.0], np.cumsum(areas)])
    cum_segs = np.concatenate([[0.0], np.cumsum(segs)])
    indices = np.searchsorted(combined_x, l_e_piquet, side='left')
    tot_areas = cum_areas[indices[1:]] - cum_areas[indices[:-1]]
    tot_segs = cum_segs[indices[1:]] - cum_segs[indices[:-1]]
    valid = tot_segs > 0
    l_v = np.zeros_like(tot_areas)
    l_v[valid] = tot_areas[valid] / tot_segs[valid]    
    return l_v

def projette_binee2binee(l_xs_e, l_xs_v, l_e_piquet, intensif=True):# fonction projetant une courbe binee dans des bins
    l_xs_e = np.asarray(l_xs_e, dtype=float)
    l_xs_v = np.asarray(l_xs_v, dtype=float)
    l_e_piquet = np.asarray(l_e_piquet, dtype=float)    
    v_base = l_xs_v / np.diff(l_xs_e) if not intensif else l_xs_v
    combined_x = np.unique(np.concatenate([l_xs_e, l_e_piquet]))
    mid_x = (combined_x[:-1] + combined_x[1:]) / 2.0    
    bin_indices = np.clip(np.searchsorted(l_xs_e, mid_x, side='right') - 1, 0, len(v_base) - 1)
    dx = np.diff(combined_x)
    cum_areas = np.concatenate([[0.0], np.cumsum(dx * v_base[bin_indices])])
    indices = np.searchsorted(combined_x, l_e_piquet, side='left')
    tot_areas = cum_areas[indices[1:]] - cum_areas[indices[:-1]]
    if intensif:
        cum_segs = np.concatenate([[0.0], np.cumsum(dx)])
        tot_segs = cum_segs[indices[1:]] - cum_segs[indices[:-1]]
        l_v = np.zeros_like(tot_areas)
        valid = tot_segs > 0
        l_v[valid] = tot_areas[valid] / tot_segs[valid]
        return l_v
    return tot_areas

