"""Matplotlib visualisation of a single Wick diagram (see ``dgrm.bulavision``)."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch


def diagramplot(diagram):
    all_propagators = diagram.gpropagators()
    seen = set()
    lst_ts = set()
    lst_hdrns = []
    for propagator in all_propagators:
        if (
            propagator.ghdrn1().gnmbr(),
            propagator.ghdrn1().ghdrn_t(),
            propagator.ghdrn1().gtm(),
        ) not in seen:
            lst_hdrns.append(propagator.ghdrn1())
            seen.add(
                (
                    propagator.ghdrn1().gnmbr(),
                    propagator.ghdrn1().ghdrn_t(),
                    propagator.ghdrn1().gtm(),
                )
            )
            lst_ts.add(propagator.ghdrn1().gtm())
        if (
            propagator.ghdrn2().gnmbr(),
            propagator.ghdrn2().ghdrn_t(),
            propagator.ghdrn2().gtm(),
        ) not in seen:
            lst_hdrns.append(propagator.ghdrn2())
            seen.add(
                (
                    propagator.ghdrn2().gnmbr(),
                    propagator.ghdrn2().ghdrn_t(),
                    propagator.ghdrn2().gtm(),
                )
            )
            lst_ts.add(propagator.ghdrn2().gtm())
    # maximal number of hadrons on a time slice
    mnhts = {}
    hdrns_t = {}
    for hadron in lst_hdrns:
        mnhts[hadron.gtm()] = [0]
        hdrns_t[hadron.gtm()] = []
    for hadron in lst_hdrns:
        mnhts[hadron.gtm()][0] += 1
    hadron_ts = 0
    for timslice in mnhts:
        if mnhts[timslice][0] > hadron_ts:
            hadron_ts = mnhts[timslice][0]
    for hadron in lst_hdrns:
        hdrns_t[hadron.gtm()].append(hadron)
    # Build now the coordinate system with the Hadrons and quarks inside of them
    fig, ax = plt.subplots()
    time_slices = len(lst_ts)
    sky_blue = (135 / 255, 206 / 255, 235 / 255)
    T = {}
    ####
    if len(hdrns_t) == 1:
        # Determine which timeslice we have
        timeslice_key = list(hdrns_t.keys())[0]
        y_ver = {timeslice_key: 1}
        if timeslice_key == 0:
            ax.text(
                1,
                3 * hadron_ts + 4.5,
                "src",
                fontsize=15,
                ha="center",
                va="center",
                color="gray",
                weight="bold",
            )
        elif timeslice_key == 1:
            ax.text(
                1,
                3 * hadron_ts + 4.5,
                "snk",
                fontsize=15,
                ha="center",
                va="center",
                color="gray",
                weight="bold",
            )
        else:
            raise TypeError("Single time slice must be either source (0) or sink (1)")
        for timslice in hdrns_t:
            for hadron in hdrns_t[timslice]:
                yco = 3 * hadron_ts + 2 * y_ver[hadron.gtm()]
                xco = 1
                hadronP = patches.Ellipse(
                    (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                )
                ax.text(
                    xco + 1,
                    yco + 1,
                    hadron.ghdrn_t(),
                    fontsize=10,
                    ha="center",
                    va="center",
                    color="black",
                )
                ax.text(
                    xco + 1,
                    yco + 0.5,
                    f"({hadron.gnmbr()})",
                    fontsize=10,
                    ha="center",
                    va="center",
                    color="black",
                )
                for i, quark in enumerate(hadron.ghdrn().O()):
                    ax.text(
                        xco,
                        yco + 1 - i,
                        quark.gqrk_hdrn_p(),
                        fontsize=14,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                        xco,
                        yco + 1 - i,
                    )
                y_ver[hadron.gtm()] -= 2
                ax.add_patch(hadronP)
    ####
    if len(hdrns_t) == 2:
        y_ver = {0: 1, 1: 1, 2: 1}
        time_slice_keys = list(hdrns_t.keys())
        snk_exist = True if 1 in time_slice_keys else False
        src_exist = True if 0 in time_slice_keys else False
        snk_label = "snk" if snk_exist else "J"
        src_label = "src" if src_exist else "J"
        ax.text(
            1,
            3 * hadron_ts + 4.5,
            snk_label,
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            3 * time_slices,
            3 * hadron_ts + 4.5,
            src_label,
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        current_exist = True if 2 in time_slice_keys else False
        for timslice in hdrns_t:
            for hadron in hdrns_t[timslice]:
                yco = 3 * hadron_ts + 2 * y_ver[hadron.gtm()]
                if timslice == 1:
                    hadronP = patches.Ellipse(
                        (1, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        0,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        0,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            1,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            1,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 0:
                    xco = 3 * time_slices
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco + 1,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco + 1,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 2 and (not snk_exist):
                    hadronP = patches.Ellipse(
                        (1, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        0,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        0,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            1,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            1,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 2 and (not src_exist):
                    xco = 3 * time_slices
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco + 1,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco + 1,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                else:
                    raise TypeError(
                        "Two time slices are given, but they do not correspond (1,0), (1,2) or (0,2)"
                    )
    elif len(hdrns_t) == 3:
        y_ver = {0: 1, 1: 1, 2: 1}
        ax.text(
            1,
            3 * hadron_ts + 4.5,
            "snk",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            3 * time_slices,
            3 * hadron_ts + 4.5,
            "src",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            (3 * time_slices - 1) / 2 + 1,
            3 * hadron_ts + 4.5,
            "J (2)",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        for timslice in hdrns_t:
            for hadron in hdrns_t[timslice]:
                yco = 3 * hadron_ts + 2 * y_ver[hadron.gtm()]
                if timslice == 1:
                    hadronP = patches.Ellipse(
                        (1, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        0,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        0,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            1,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            1,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 2:
                    xco = (3 * time_slices - 1) / 2 + 1
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco - 1,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco - 1,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 0:
                    xco = 3 * time_slices
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco + 1.2,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco + 1,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                else:
                    raise TypeError(
                        "There must be at least one time slice for  sink (1), one source (0) and a current (2)"
                    )
    elif len(hdrns_t) == 4:
        y_ver = {0: 1, 1: 1, 2: 1, 3: 1}
        ax.text(
            1,
            3 * hadron_ts + 4.5,
            "snk",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            3 * time_slices,
            3 * hadron_ts + 4.5,
            "src",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            (3 * time_slices - 1) / 2 - 1,
            3 * hadron_ts + 4.5,
            "J (2)",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        ax.text(
            (3 * time_slices - 1) / 2 + 3,
            3 * hadron_ts + 4.5,
            "J (3)",
            fontsize=15,
            ha="center",
            va="center",
            color="gray",
            weight="bold",
        )
        for timslice in hdrns_t:
            for hadron in hdrns_t[timslice]:
                yco = 3 * hadron_ts + 2 * y_ver[hadron.gtm()]
                if timslice == 1:
                    hadronP = patches.Ellipse(
                        (1, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        -0.4,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        -0.4,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            1,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            1,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 2:
                    xco = (3 * time_slices - 1) / 2 - 1
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco - 1.2,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco - 1.2,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 3:
                    xco = (3 * time_slices - 1) / 2 + 3
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco - 1.2,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco - 1.2,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                elif timslice == 0:
                    xco = 3 * time_slices
                    hadronP = patches.Ellipse(
                        (xco, yco), width=1, height=3, edgecolor="black", facecolor=sky_blue, lw=2
                    )
                    ax.text(
                        xco + 1.5,
                        yco + 1,
                        hadron.ghdrn_t(),
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    ax.text(
                        xco + 1.5,
                        yco + 0.5,
                        f"({hadron.gnmbr()})",
                        fontsize=10,
                        ha="center",
                        va="center",
                        color="black",
                    )
                    for i, quark in enumerate(hadron.ghdrn().O()):
                        ax.text(
                            xco,
                            yco + 1 - i,
                            quark.gqrk_hdrn_p(),
                            fontsize=14,
                            ha="center",
                            va="center",
                            color="black",
                        )
                        T[(hadron.gtm(), quark.ghdrn_t(), hadron.gnmbr(), quark.gqrk_hdrn_p())] = (
                            xco,
                            yco + 1 - i,
                        )
                    y_ver[hadron.gtm()] -= 2
                    ax.add_patch(hadronP)
                else:
                    raise TypeError(
                        "There must be at least one time slice for  sink (1), one source (0) and current2 (2 and 3) "
                    )
    for propagator in all_propagators:
        coordinate_quarkBar = T[
            (
                propagator.gHbar().gtm(),
                propagator.gbar().ghdrn_t(),
                propagator.gHbar().gnmbr(),
                propagator.gbar().gqrk_hdrn_p(),
            )
        ]
        coordinate_quarknBar = T[
            (
                propagator.gHnbar().gtm(),
                propagator.gnbar().ghdrn_t(),
                propagator.gHnbar().gnmbr(),
                propagator.gnbar().gqrk_hdrn_p(),
            )
        ]
        x1 = coordinate_quarkBar[0]
        y1 = coordinate_quarkBar[1]
        x2 = coordinate_quarknBar[0]
        y2 = coordinate_quarknBar[1]
        if propagator.gbar().gflvr() in ["u", "uB", "d", "dB"]:
            clr = "black"
        elif propagator.gbar().gflvr() in ["s", "sB"]:
            clr = "red"
        elif propagator.gbar().gflvr() in ["c", "cB"]:
            clr = "green"
        elif propagator.gbar().gflvr() in ["b", "bB"]:
            clr = "orange"
        else:
            raise TypeError("Quatk flavor mus be in [u, d, s, c, uB, dB, sB, cB]")
        if propagator.gHbar().gtm() != propagator.gHnbar().gtm():
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="->", color=clr, lw=1.5, mutation_scale=15
            )
            ax.add_patch(arrow)
        else:
            arrow = FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                connectionstyle="arc3,rad=0.5",
                arrowstyle="->",
                color=clr,
                lw=1.5,
                mutation_scale=15,
            )
            ax.add_patch(arrow)
    ax.set_xlim(0, 3 * time_slices + 1)
    ax.set_ylim(0, 3 * hadron_ts + 4)
    ax.axis("off")
    plt.show()
