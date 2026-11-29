"""Small bookkeeping helpers of the contraction engine."""


def hdrn_type(x):
    if x == "meson_operators":
        return "M"
    elif x == "baryon_operators":
        return "B"


def co_to_Hadorn_co(list_of_Hadrons, Full_Map_Of_Hadrons):
    # list_of_hadrons is of the form ((1,0), ...)
    all_hadrons = []
    for one_hadron in list_of_Hadrons:
        all_hadrons.append(Full_Map_Of_Hadrons[one_hadron])
    return all_hadrons


def pick_combis(hadron_cluster, all_combinations_map):
    # hadron_clzster is of the form ((1,0),...)
    # all_combinations_map is a map of the form: {((1,0), ..): [combi_i], ..}
    found = 0
    for one_cluster in all_combinations_map:
        if set(hadron_cluster) == set(one_cluster):
            found += 1
            one_cluster_combi = all_combinations_map[one_cluster]
    if found == 1:
        return one_cluster_combi
    else:
        raise ValueError("Failed to extract the cluster")


def combine_all(all_info):
    topologies = all_info[0]
    numerical_factor = all_info[1]
    final_result = {}
    for topology in topologies:
        for dgrm_nmbr in topology[0][1]:
            if dgrm_nmbr not in final_result:
                final_result[dgrm_nmbr] = []
            final_result[dgrm_nmbr].append(topology[1])
    res = 0
    for dgrm_nmbr in final_result:
        product = 1
        for prdkt in final_result[dgrm_nmbr]:
            product *= prdkt.item()
        res += (numerical_factor[dgrm_nmbr].item()) * product
    return res
