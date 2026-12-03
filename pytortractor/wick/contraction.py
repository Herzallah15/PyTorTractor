"""Wick contraction of hadron operators living on time slices.

Typical use::

    sink = OpTimeSlice(1, Pion(1))
    source = OpTimeSlice(0, bar(Pion(1)))
    diagrams = (sink * source).Laudtracto()

Time-slice labels: ``0`` = source, ``1`` = sink, ``2``/``3`` = current insertions.
"""

from itertools import combinations, permutations

from ..logs import get_logger
from .diagrams import dgrm, dgrm_container, einzigartige_prpgtrs, prpgtr, sgn_dgrm, tl_ff_prp
from .hadrons import h2, h3, h4, hdrn, mh2, mh3, mh4, mhdrn

log = get_logger(__name__)


# creatogram         takes           quark     line   of      the     form
# {flvr1:[qrks...], flvr2:[qrks...], ....} and creates out   of  it    all
# possible diagrams and gives them at the end in form of a  dgrm_container
# object. it proceeds                      as                      follows
# it uses contractor to 1. generate a list of all possible propagators for
# each                                                              flavor
# one list of list1, list2 contains some specific quark type and the other
# list contains the the same quark type but in bar, both  lists  have  the
# same                                                              length
# now in contracted_list we have all possible   propagators, this now must
# be filtered to propagators that appear in the same term and those  which
# do not    appear     in         the          same        term     (line)
# by that we mean: if we have (q1 * q2_B) * (q3 * q4_B), then so far   the
# output of contractor would be [P12, P14, P32], however in the    diagram
# we construct later, P12 and  P14 cannot appear in the    same   diagram!
# so to construct diagrams out of contracted_list, we see how many  quarks
# we have, then the the diagram has the length of the quarks/2, so we take
# all combinations of propagators, for which non of the propagators    are
# equal                  to                  each                   others
# the output of contractor is now a list, whose elements are superpositons
# a map containing all sets of propagators according  to    the     flavor
# at the end sets_of_flvr[flavor] contains a map of propagators multiplied
# each line in this map contains set of propagators in superpositions,i.e.
# the final result of the diagram is obtained by multiplying all     lines
# of   different      flavors           with           each         others
# here we have only one flavor, i.e. the final result is obtained       by
# summing the diagrams in the list   contractor     to     each     others
# diagram is a dgrm_container-typed oject, i.e. it represents the  sum  of
# all diagrams and hence the final result before doing  the simplification
def creatograms(quarkline):
    def contractor(list1, list2):
        if len(list1) != len(list2):
            raise ErrorType("unequal number of q and qbar")
        # A valid set of propagators contracts every quark of list1 with a different
        # antiquark of list2, so it is an ordered choice of len(list1) antiquarks.  These are
        # generated in the order in which itertools.combinations returned the valid sets
        # before (row by row, lexicographic in the antiquark index), so that the diagrams,
        # their propagators and everything downstream keep the same order.  The uniqueness
        # check is kept, so the result is the same as before in every case.
        number_of_prp = len(list1)
        contracted = [
            [prpgtr(quark1.gff() * quark2.gff(), quark1, quark2) for quark2 in list2]
            for quark1 in list1
        ]
        diagrams = []
        for permutation in permutations(range(len(list2)), number_of_prp):
            komb = tuple(contracted[row][column] for row, column in enumerate(permutation))
            if einzigartige_prpgtrs(*komb):
                diagrams.append(dgrm(tl_ff_prp(*komb), *komb))
        return diagrams

    sets_of_flvr = {}
    flavorlist = []
    for flavor in quarkline:
        if flavor[-1] != "B":
            flavorlist.append(flavor)
    log.info(f"We have following flavors {flavorlist}")
    for flavor in flavorlist:
        flavorB = flavor + "B"
        log.info(f"Obtain propagators for the {flavor} quarks...")
        sets_of_flvr[flavor] = contractor(quarkline[flavor], quarkline[flavorB])
        if len(sets_of_flvr[flavor]) == 0:
            raise TypeError("Failed to remove redundant correlators")
    final_diagram_list = []
    log.info("Multiply now the propagators with each others (redundant ones are not considered) and "
             "assign with each diagram the correct sign due to Grassmann-Algebra")
    if len(flavorlist) == 1:
        flvr1 = flavorlist[0]
        for diagram in sets_of_flvr[flvr1]:
            final_diagram_list.append(diagram)
        for i in range(len(final_diagram_list)):
            dgrmsing = sgn_dgrm(*final_diagram_list[i].gpropagators())
            nff = dgrmsing * final_diagram_list[i].gff()
            final_diagram_list[i] = dgrm(nff, *final_diagram_list[i].gpropagators())
        log.info("Done.")
    elif len(flavorlist) == 2:
        flvr1 = flavorlist[0]
        flvr2 = flavorlist[1]
        for diagram1 in sets_of_flvr[flvr1]:
            for diagram2 in sets_of_flvr[flvr2]:
                final_diagram_list.append(diagram1 * diagram2)
        for i in range(len(final_diagram_list)):
            dgrmsing = sgn_dgrm(*final_diagram_list[i].gpropagators())
            nff = dgrmsing * final_diagram_list[i].gff()
            final_diagram_list[i] = dgrm(nff, *final_diagram_list[i].gpropagators())
        log.info("Done.")
    elif len(flavorlist) == 3:
        flvr1 = flavorlist[0]
        flvr2 = flavorlist[1]
        flvr3 = flavorlist[2]
        final_diagram_list = []
        for diagram1 in sets_of_flvr[flvr1]:
            for diagram2 in sets_of_flvr[flvr2]:
                for diagram3 in sets_of_flvr[flvr3]:
                    final_diagram_list.append(diagram1 * diagram2 * diagram3)
        for i in range(len(final_diagram_list)):
            dgrmsing = sgn_dgrm(*final_diagram_list[i].gpropagators())
            nff = dgrmsing * final_diagram_list[i].gff()
            final_diagram_list[i] = dgrm(nff, *final_diagram_list[i].gpropagators())
        log.info("Done.")
    elif len(flavorlist) == 4:
        flvr1 = flavorlist[0]
        flvr2 = flavorlist[1]
        flvr3 = flavorlist[2]
        flvr4 = flavorlist[3]
        final_diagram_list = []
        for diagram1 in sets_of_flvr[flvr1]:
            for diagram2 in sets_of_flvr[flvr2]:
                for diagram3 in sets_of_flvr[flvr3]:
                    for diagram4 in sets_of_flvr[flvr4]:
                        final_diagram_list.append(diagram1 * diagram2 * diagram3 * diagram4)
        for i in range(len(final_diagram_list)):
            dgrmsing = sgn_dgrm(*final_diagram_list[i].gpropagators())
            nff = dgrmsing * final_diagram_list[i].gff()
            final_diagram_list[i] = dgrm(nff, *final_diagram_list[i].gpropagators())
        log.info("Done.")
    else:
        raise TypeError("Ask Herz to update the wicktract-code to involve more than 4 different "
                        "flavors at the same time!")
    log.info(f"In total, for this correlator there are {len(final_diagram_list)} diagrams")
    return dgrm_container(*final_diagram_list)


# a class which takes states of hadronsors and associate each hadron  with
# the corresponding number and time. In case the     hadrons    are     in
# superposition, it generates a list of each hadrons in each term  of  the
# superposition. This is important step before performing the contractions
# superposition, it generates a list of each hadrons in each term  of  the
# tm corresponds to the time, 0 for source, 1 for        sink and anything
# for                         the                                current/s
# hdrn_state  is   an  object  of  the  type hdrn/mhdrn/h2/mh2/h3  or  mh3
# stntme means a  hadronic  state on   a given   time, i.e.  state_on_time
# stntme will be of the form {0: [hdrn, hdrn,..], 1:[hdrn, hdrn, ..], ...}
# the numbers correspond to  the  numbering  in  the  superposition,  e.g.
# if we    have      n*pi   +  xi*pi,  stntme  = {0: [n, pi], 1: [xi, pi]}
# a list containing either one hadron, or two hadrons,  or  three  hadrons
# here      we      do      not      have     a   superposition of hadrons
# newhadrons=nwhdrns is a list of hadrons existing within time  and number
# counter is needed to   give    the     number     of     the     hadrons
# if the hadron is on source, i.e. tm = 0, then we numbering is   reversed
# A list containing all   hdrn/h2 or h3   objects   of the   superposition
# at the end, sprpstncntr denotes the numbe r of  superpositions  we  have
# st.gAhdrn() is a list containing either 1 hadron, 2 hadrons or 3 hadrons
# we take now each hadron of the type hdrn and make out  of  it  a  hadron
# that lives in  a   specific    time   slice,  i.e. an OpTimeSlice-object
# in this methods we rewrite the hadrons in  stntme  in  terms  of  quarks
# that lives in  a   specific    time   slice,  i.e. an OpTimeSlice-object
# in sp0 we have the map of      hadrons,       where       each       key
# corresponds            to    a  superposition, i.e. to a line of hadrons
# each term in line_of_hadrons corresponds to a hadron, i.e. a hdrn-object
# we take each hadron in the line, we start with 0, its quarks will     be
# numbered as q1, q2, q3-> 0 + 1, 0 +2, 0+3. For the next hadron we   need
# to know   how    many    quarks     we     already     have      behind!
# we increase fnl_qrk_nmbr by the number of the quarks   aleady    behind!
# make   a  list of the quarks and add it as a quark line to the final map
# quarks_on_time[vp0] corresponds to the hadrons   in   superposition-term
# of number "vp0"     written     in     terms     of     their     quarks
# at the end we obtain a map of a superposition of quarks, which  will  be
# later contracted with each others/other sets of hadrons on  time  slices
# the next step is   naturally  to organize the quarks in "quarks_on_time"
# according to their flavor and wheather they are in bar  or  not  in  bar
# this is taken care     of        in the        class        organizeq_qb
# at the end, the map spf contains all superpositions,  each superposition
# is splitted into a map corresponding  to  the  flavor  structure  of  it
# this loop is to extract the existing flavors in each line   of    quarks
# now we insert into each existing flavor all quarks corresponding  to  it
# now we give a list of containing the map spf and the  number  of  quarks
# nr_of_qrks is needed to give the correct ordering of quarks in the total
# operator, whose quarks are to be contracted     with     each     others
# define a product between operators living on time slices. This is needed
# since the operator which we want to contract is made  out  of  operators
# living on sink, source and/or in currents. That is we need a  symstamtic
# product rule between these operators on time. What is important here  is
# the ordering, the number grassmann must always be correctly obtained and
# forwarded. This        is         done          as              follows:
# self * other-> number of quarks from self must  be  forwarded  to  other
# qrks_on_time1 = [map of organized flavors, number of existing quarks nr]
# now       we          forward           nr              to         other
# In general, two hadron states living in time   will   always  produce  a
# wicktract-type object. In case we have three states multiplied, or  more
# O1 * O2 * O3 * O4 * ... = wicktract(O1, O2) * O3 * O4 = wicktract(O1,..)
# sp0 is the last set in wicktract containing the map and length of quarks
# qrks_on_time1       is       the    total   list  of  maps  and  lengths
# qrks_on_time2 is the list of map and length of the  self  but  with  the
# grassmann length nr    needed    to  give the quarks in correct ordering
# qrks_on_time  is    the    new    input    of    the    wicktract-object
class OpTimeSlice:
    def __init__(self, tm, hdrn_state):
        self.tm = tm
        self.hdrn_state = hdrn_state

    def organizeH(self):
        stntme = {}
        if isinstance(self.hdrn_state, (hdrn, h2, h3, h4)):
            statstic_hadrons0 = (self.hdrn_state).gAhdrn()
            nwhdrns = []
            counter = 0
            if self.tm == 0:
                statstic_hadrons = reversed(statstic_hadrons0)
            else:
                statstic_hadrons = statstic_hadrons0
            for hadron in statstic_hadrons:
                nwhdrns.append(hdrn_ontime(self.tm, counter, hadron))
                counter += 1
            stntme[0] = nwhdrns
        elif isinstance(self.hdrn_state, (mhdrn, mh2, mh3, mh4)):
            superposition = (self.hdrn_state).gAhdrn()
            sprpstncntr = 0
            for st in superposition:
                statstic_hadrons0 = st.gAhdrn()
                nwhdrns = []
                counter = 0
                if self.tm == 0:
                    statstic_hadrons = reversed(statstic_hadrons0)
                else:
                    statstic_hadrons = statstic_hadrons0
                for hadron in statstic_hadrons:
                    nwhdrns.append(hdrn_ontime(self.tm, counter, hadron))
                    counter += 1
                stntme[sprpstncntr] = nwhdrns
                sprpstncntr += 1
        else:
            raise TypeError(f"Undefined type of states")
        return stntme

    def organizeQ(self, grassmann):
        quarks_on_time = {}
        number_of_quarks = []
        sp0 = self.organizeH()
        for vp0 in sp0:
            line_of_hadrons = sp0[vp0]
            line_of_quarks = []
            for hadron in line_of_hadrons:
                quarks = hadron.gqrks(grassmann + len(line_of_quarks))
                line_of_quarks.extend(quarks)
            quarks_on_time[vp0] = line_of_quarks
            # This has been modified
            number_of_quarks.append(grassmann + len(line_of_quarks))
        for nr1 in number_of_quarks:
            for nr2 in number_of_quarks:
                if nr1 != nr2:
                    raise TypeError("You have a superposition of quarks with different number of quarks "
                                    "in each term")
        return [quarks_on_time, number_of_quarks[0]]

    def organizeq_qb(self, grassmann):
        sp1 = self.organizeQ(grassmann)[0]
        nr_of_qrks = self.organizeQ(grassmann)[1]
        spf = {}
        counter = 0
        for line_of_quarks in sp1:
            flavor = {}
            for quark in sp1[line_of_quarks]:
                flavor[quark.gflvr()] = []
            for quark in sp1[line_of_quarks]:
                flavor[quark.gflvr()].append(quark)
            spf[counter] = flavor
            counter += 1
        return [spf, nr_of_qrks]

    def Laudtracto(self):
        qrks_on_time1 = self.organizeq_qb(0)
        return wicktract(qrks_on_time1).Laudtracto()

    def __mul__(self, other):
        if isinstance(other, OpTimeSlice):
            qrks_on_time1 = self.organizeq_qb(0)
            nr = self.organizeq_qb(0)[1]
            qrks_on_time2 = other.organizeq_qb(nr)
            return wicktract(*(qrks_on_time1, qrks_on_time2))

    def __rmul__(self, other):
        if isinstance(other, wicktract):
            sp0 = other.gqrks_on_time()[-1]
            nr = sp0[1]
            # this has beedn modified
            qrks_on_time1 = other.gqrks_on_time()
            # .gqrks_on_time()->list(*qrks_on_time)
            qrks_on_time2 = self.organizeq_qb(nr)
            # .organizeq_qb(self, grassmann)->list(spf, nr_of_qrks)
            # but qrks_on_time1 is of the form list(list(spf, nr_of_qrks))
            qrks_on_time = qrks_on_time1 + [qrks_on_time2]
            return wicktract(*qrks_on_time)
        else:
            raise TypeError(f"Error: Undefined product with quarks living in time!")


# ********
# Hier you need to take into the account, that in case you exchange 2 pairs, then if these tow pairs are contracted with each others, then you do not have the options to do the exchangements in one single propagator!
# ********
def quark_exchanger(quark, ex_quark1, ex_quark2):
    factor = quark.gff()
    if quark == ex_quark1:
        return [True, ex_quark2]
    elif quark == ex_quark2:
        return [True, ex_quark1]
    else:
        return [False, quark]


def DiagramRewriter(diagram, prslst):
    alprp = diagram.gpropagators()
    nwprp = []
    for propagator in alprp:
        prpfactor = propagator.gff()
        quark1 = propagator.gqrk1()
        quark2 = propagator.gqrk2()
        # exchange first quark in the propagator
        for exchanging_pair in prslst:
            ex_q1 = exchanging_pair.sq1()
            ex_q2 = exchanging_pair.sq2()
            exchanged = quark_exchanger(quark1, ex_q1, ex_q2)
            quark1_exchanged = exchanged[1]
            if exchanged[0]:
                break
        # exchange second quark in the propagator
        for exchanging_pair in prslst:
            ex_q1 = exchanging_pair.sq1()
            ex_q2 = exchanging_pair.sq2()
            exchanged = quark_exchanger(quark2, ex_q1, ex_q2)
            quark2_exchanged = exchanged[1]  # hier bin ich
            if exchanged[0]:
                break
        nwprp.append(prpgtr(prpfactor, quark1_exchanged, quark2_exchanged))
    factor = diagram.gff()
    for exchange in prslst:
        factor *= exchange.gsign()
    return dgrm(factor, *nwprp)


def _exchange_map(exchanging_pair_list):
    """Quark key -> quark it is replaced with, as in ``DiagramRewriter`` (first pair wins)."""
    replacement = {}
    for pair in exchanging_pair_list:
        q1, q2 = pair.sq1(), pair.sq2()
        replacement.setdefault(q1.gqrktprp(), q2)
        replacement.setdefault(q2.gqrktprp(), q1)
    return replacement


def _rewritten_key(diagram, replacement):
    """``DiagramRewriter(diagram, pairs).gkey()`` without building the diagram, or ``None``
    if the rewritten diagram contains a quark twice (it cannot be equal to any diagram)."""
    properties = []
    used = set()
    for propagator in diagram.prpgtrs:
        quark1, quark2 = propagator.gqrk1(), propagator.gqrk2()
        quark1 = replacement.get(quark1.gqrktprp(), quark1)
        quark2 = replacement.get(quark2.gqrktprp(), quark2)
        if quark1.gflvr()[-1] == "B":
            bar, nbar = quark1, quark2
        else:
            bar, nbar = quark2, quark1
        k_nbar, k_bar = nbar.gqrktprp(), bar.gqrktprp()
        if k_nbar in used or k_bar in used:
            return None
        used.add(k_nbar)
        used.add(k_bar)
        properties.append(k_nbar + k_bar)
    return (len(properties), frozenset(properties))


def merge_exchanged_diagrams(diagrams, exchanging_pair_lists):
    """Add every diagram to the first earlier diagram it equals after one of the quark
    exchanges in ``exchanging_pair_lists`` (rewritten with ``DiagramRewriter``).

    Same result as comparing every later diagram with every earlier representative and
    trying the exchanges in their order: the representatives, the exchange that is used
    (the first one that matches) and the order of the additions are the same.  Instead of
    comparing pairs, the keys of all rewritten diagrams are looked up in a dictionary.
    """
    # An exchange that acts like an earlier one is never the first to match, and an
    # exchange that sends two quarks to the same quark never gives a diagram if every
    # diagram contains both quarks (then the rewritten diagram contains a quark twice).
    # Such exchanges are left out; the numbers of the others are kept.
    exchanged_quarks = {pair.sq1().gqrktprp() for pair_list in exchanging_pair_lists for pair in pair_list}
    exchanged_quarks |= {pair.sq2().gqrktprp() for pair_list in exchanging_pair_lists for pair in pair_list}
    in_every_diagram = all(
        exchanged_quarks <= {key for propagator in diagram.prpgtrs
                             for key in (propagator.gqrk1().gqrktprp(), propagator.gqrk2().gqrktprp())}
        for diagram in diagrams
    )
    replacements = []
    acting = set()
    for number, pair_list in enumerate(exchanging_pair_lists):
        replacement = _exchange_map(pair_list)
        targets = [quark.gqrktprp() for quark in replacement.values()]
        if in_every_diagram and len(set(targets)) < len(targets):
            continue
        action = frozenset((key, quark.gqrktprp()) for key, quark in replacement.items())
        if action in acting:
            continue
        acting.add(action)
        replacements.append((number, replacement))
    # rewritten key -> {diagram index: first exchange (index) that produces this key}
    index = {}
    for i2, diagram in enumerate(diagrams):
        for number, replacement in replacements:
            key = _rewritten_key(diagram, replacement)
            if key is not None:
                index.setdefault(key, {}).setdefault(i2, number)
    merged = []
    seen = set()
    counter = 0
    for i1, diagram in enumerate(diagrams):
        if i1 in seen:
            continue
        merged.append(diagram)
        candidates = index.get(diagram.gkey(), {})
        for i2 in sorted(i for i in candidates if i > i1 and i not in seen):
            rewritten_diagram = DiagramRewriter(diagrams[i2], exchanging_pair_lists[candidates[i2]])
            counter += 1
            merged[-1] = merged[-1] + rewritten_diagram
            seen.add(i2)
    return merged, counter


class pair_and_sign:
    def __init__(self, quark1, quark2):
        self.quark1 = quark1
        self.quark2 = quark2

    def sq1(self):
        return self.quark1

    def sq2(self):
        return self.quark2

    def gsign(self):
        if self.quark1.ghdrn_t() != self.quark2.ghdrn_t():
            raise TypeError("Failed to extract simplification pairs 2")
        else:
            if self.quark1.ghdrn_t() == "lambda" or self.quark1.ghdrn_t() == "lambdaB":
                return 1
            else:
                return -1


# ********
# as explained above, qrks_on_time = [flavor map, length    of the quarks]
# qrks_on_time  is    the    new    input    of    the    wicktract-object
# as explained above, a wicktract-object can appear only on  the left-hand
# side of a product, so we will not need  a      def __rmul__(self, other)
# sp0 is the last set in wicktract containing the map and length of quarks
# qrks_on_time1       is       the    total   list  of  maps  and  lengths
# qrks_on_time2 is the list of map and length of the  self  but  with  the
# grassmann length nr    needed    to  give the quarks in correct ordering
# qrks_on_time  is    the    new    input    of    the    wicktract-object
# extract_maps has the output:[  {0: {flvrs:[], ...}, 1: {flvrs:[], ...}},
#                      {0: {flvrs:[], ...}, 1: {flvrs:[], ...}}, ...     ]
# the maps in the output of extract_maps are multiplied with each   others
# in this method we perform the multiplication and create a  superposition
# of multiplied maps with each others. First we define the       following
# line1 and line2 are   quark   lines  (from above)  that  are  multiplied
# with                           each                               others
# i.e. line1 is of the form {'flavor_1':[quarks], 'flavor_2':[quarks],...}
# map1 and map2 are maps containing quark lines (from above) i.e. mapi is
# of the form {0: {'flavor_1':[quarks], 'flavor_2':[quarks],...}        ,
#             1: {'flavor_3':[quarks], 'flavor_4':[quarks],...}         ,
#                                                              .........}
# the final result of maps_lines_multiplier is a map, that contains a map
# coming from multiplying two maps with each others. The length of   this
# final map is equal to the product of the lengths of the two input  maps
# multiply              the           first            two           maps:
# multiply             the        first      two  maps with the last  one:
# multiply the first two and the last   two   maps   with   each   others:
class wicktract:
    def __init__(self, *qrks_on_time):
        self.qrks_on_time = qrks_on_time

    def gqrks_on_time(self):
        return list(self.qrks_on_time)

    def squark_pair(self):
        def generate_combinations(pairs):
            result = []
            N = len(pairs)
            for r in range(1, N + 1):
                result.extend(combinations(pairs, r))
            comList = [list(comb) for comb in result]
            log.info(
                f"{len(comList)} combinations have been generated to do simplifications due to Collin's coefficients"
            )
            log.info("Perform now the final simplification...")
            return comList

        p_sp0 = ["Sigma", "SigmaB", "xi", "xiB", "nucleon", "nucleonB", "lambda", "lambdaB"]
        seen = []
        f_sp0 = ["delta", "deltaB", "omega", "omegaB"]
        f_sp = {}
        p_sp = {}
        for operator in self.gqrks_on_time():
            for flavor in operator[0][0]:
                for quark in operator[0][0][flavor]:
                    if quark.ghdrn_t() in f_sp0 and quark not in seen:
                        seen.append(quark)
                        if quark.ghdrn_t() not in f_sp:
                            f_sp[quark.ghdrn_t()] = {}
                        if quark.ghdrn_n() not in f_sp[quark.ghdrn_t()]:
                            f_sp[quark.ghdrn_t()][quark.ghdrn_n()] = [quark]
                        else:
                            f_sp[quark.ghdrn_t()][quark.ghdrn_n()].append(quark)
        exchange_pairs = []
        if len(f_sp) != 0:
            for hadron_type in f_sp:
                for hadron_number in f_sp[hadron_type]:
                    if len(f_sp[hadron_type][hadron_number]) != 3:
                        raise TypeError(
                            f"Failed to extract simplification pairs for {hadron_type} number {hadron_number}"
                        )
                    else:
                        q0 = f_sp[hadron_type][hadron_number][0]
                        q1 = f_sp[hadron_type][hadron_number][1]
                        q2 = f_sp[hadron_type][hadron_number][2]
                        exchange_pairs.extend(
                            [pair_and_sign(q0, q1), pair_and_sign(q0, q2), pair_and_sign(q1, q2)]
                        )
        for operator in self.gqrks_on_time():
            for flavor in operator[0][0]:
                for quark in operator[0][0][flavor]:
                    if (
                        (quark.ghdrn_t() in p_sp0)
                        and (quark not in seen)
                        and (quark.gqrk_hdrn_p() != 2)
                    ):
                        seen.append(quark)
                        if quark.ghdrn_t() not in p_sp:
                            p_sp[quark.ghdrn_t()] = {}
                        if quark.ghdrn_n() not in p_sp[quark.ghdrn_t()]:
                            p_sp[quark.ghdrn_t()][quark.ghdrn_n()] = [quark]
                        else:
                            p_sp[quark.ghdrn_t()][quark.ghdrn_n()].append(quark)
        if len(p_sp) != 0:
            for hadron_type in p_sp:
                for hadron_number in p_sp[hadron_type]:
                    if len(p_sp[hadron_type][hadron_number]) != 2:
                        raise TypeError(
                            f"Failed to extract simplification pairs for {hadron_type} number {hadron_number}"
                        )
                    else:
                        q0 = p_sp[hadron_type][hadron_number][0]
                        q1 = p_sp[hadron_type][hadron_number][1]
                        exchange_pairs.append(pair_and_sign(q0, q1))
        # hier am 23.03 um 20:07 gestoppt
        return generate_combinations(exchange_pairs)

    def __mul__(self, other):
        if isinstance(other, OpTimeSlice):
            sp0 = self.gqrks_on_time()[-1]
            nr = sp0[1]
            # this has been modified
            qrks_on_time1 = self.gqrks_on_time()
            # .gqrks_on_time()->list(*qrks_on_time)
            qrks_on_time2 = other.organizeq_qb(nr)
            # .organizeq_qb(self, grassmann)->list(spf, nr_of_qrks)
            # but qrks_on_time1 is of the form list(list(spf, nr_of_qrks))
            qrks_on_time = qrks_on_time1 + [qrks_on_time2]
            return wicktract(*qrks_on_time)
        else:
            raise TypeError(f"Error: Undefined product with quarks living in time!")

    def extract_maps(self):
        list_of_maps = []
        for map_number in self.gqrks_on_time():
            list_of_maps.append(map_number[0])
        return list_of_maps

    def super_position_of_maps(self):
        def quark_lines_multiplier(line1, line2):
            multiplied_quark_line = {}
            for flavor1 in line1:
                if flavor1 in line2:
                    multiplied_quark_line[flavor1] = line1[flavor1] + line2[flavor1]
                else:
                    multiplied_quark_line[flavor1] = line1[flavor1]
            for flavor2 in line2:
                if flavor2 not in multiplied_quark_line:
                    multiplied_quark_line[flavor2] = line2[flavor2]
            return multiplied_quark_line

        def maps_lines_multiplier(map1, map2):
            fnl_mp = {}
            counter = 0
            for nmbr1 in map1:
                for nmbr2 in map2:
                    fnl_mp[counter] = quark_lines_multiplier(map1[nmbr1], map2[nmbr2])
                    counter += 1
            return fnl_mp

        sp0 = self.extract_maps()
        karl = len(sp0)
        if karl == 1:
            return sp0[0]
        elif karl == 2:
            return maps_lines_multiplier(sp0[0], sp0[1])
        elif karl == 3:
            frstwmps = maps_lines_multiplier(sp0[0], sp0[1])
            return maps_lines_multiplier(frstwmps, sp0[2])
        elif karl == 4:
            frstwmps = maps_lines_multiplier(sp0[0], sp0[1])
            lstwmps = maps_lines_multiplier(sp0[2], sp0[3])
            return maps_lines_multiplier(frstwmps, lstwmps)
        elif karl == 5:
            frstwmps = maps_lines_multiplier(sp0[0], sp0[1])
            nxtwmps = maps_lines_multiplier(sp0[2], sp0[3])
            flmap = maps_lines_multiplier(frstwmps, nxtwmps)
            return maps_lines_multiplier(flmap, sp0[4])
        else:
            raise TypeError(
                "Error: Current version handels only up to five operators living in different time slices"
            )

    def final_super_position_of_maps(self):
        # filter now the list, to see if the result might be zero or not, in case
        # not enough quarks   can     be      contracted   with    each    others
        sp0 = self.super_position_of_maps()
        delete_elementes = []
        nmbrfsprpstn = [nr for nr in sp0]
        for i in nmbrfsprpstn:
            to_break = False
            for flvr in sp0[i]:
                if to_break:
                    break
                if flvr[-1] == "B":
                    if flvr[0] not in sp0[i]:
                        delete_elementes.append(i)
                        to_break = True
                        continue
                    else:
                        if len(sp0[i][flvr[0]]) != len(sp0[i][flvr]):
                            delete_elementes.append(i)
                            to_break = True
                            continue
                else:
                    nflvr = flvr + "B"
                    if nflvr not in sp0[i]:
                        delete_elementes.append(i)
                        to_break = True
                        continue
                    else:
                        if len(sp0[i][flvr]) != len(sp0[i][nflvr]):
                            delete_elementes.append(i)
                            to_break = True
                            continue
        for i in list(set(delete_elementes)):
            del sp0[i]
        return sp0

    def Laudtracto(self):
        sp1 = self.final_super_position_of_maps()
        final_result = []
        log.info(f"In total there are {len(sp1)} Correlator/s")
        c_counter = 1
        for sr_position in sp1:
            log.info(f"****** Obtain Diagrams for Correlator {c_counter} ******")
            final_result.append(creatograms(sp1[sr_position]))
            c_counter += 1
        if len(sp1) > 1:
            log.info("Now add all diagrams of different correlators to each other")
            total_diagrams = []
            for dgr_container in final_result:
                total_diagrams.extend(dgr_container.gdiagrams())
            log.info(
                f"All diagrams are added into one correlator. There are {len(total_diagrams)} diagrams"
            )
            # sp1 = dgrm_container(*total_diagrams).gdgrms()
            sp1 = dgrm_container(*total_diagrams)
            do_extra_simplification = True
        elif len(sp1) == 1:
            total_diagrams = []
            for dgr_container in final_result:
                total_diagrams.extend(dgr_container.gdiagrams())
            # sp1 = dgrm_container(*total_diagrams).gdiagrams()
            sp1 = dgrm_container(*total_diagrams)
            do_extra_simplification = False
        else:
            raise TypeError("Failed to identity correlators")
        extract_colbaryons_pairs = self.squark_pair()
        if len(extract_colbaryons_pairs) != 0:
            sp1 = sp1.gdgrms() if do_extra_simplification else sp1.gdiagrams()
            simsp1, counter = merge_exchanged_diagrams(sp1, extract_colbaryons_pairs)
            log.info(f" {counter} diagrams have been reduced")
            sp1 = (
                dgrm_container(*simsp1).gdgrms()
                if do_extra_simplification
                else dgrm_container(*simsp1).gdiagrams()
            )
        else:
            sp1 = sp1.gdgrms() if do_extra_simplification else sp1.gdiagrams()
        log.info("To visualize the diagrams use the attribute bulavision()")
        return sp1


class qrk_ontime:
    # a class which takes quarks  and  associates  time  and  number  to  them
    # by time is meant  sink, source or current/s, while the number stands for
    # their position in the contraction  list,  this  position  is  needed  to
    # sepcify    the     sign      coming      from the      Grassmann-Algebra
    # hdrn_n stands for the number    of    the    hadron    they    come from
    def __init__(self, hdrn_ontime, nmbr, quark):
        self.hdrn_ontime = hdrn_ontime
        self.tm = self.hdrn_ontime.gtm()
        self.nmbr = nmbr
        self.hdrn_n = self.hdrn_ontime.gnmbr()
        self.quark = quark

    # tm represents the time, nmbr for the  position  in  the   final operator
    # hdrn_n represents the number of the hadron   in    the    final   result
    # quark is a qrk-typed object, from which many  properties  are  extracted
    def gtm(self):
        return self.tm

    def gnmbr(self):
        return self.nmbr

    def ghdrn_n(self):
        return self.hdrn_n

    def gquark(self):
        return self.quark

    def gff(self):
        return (self.gquark()).gff()

    def ghdrn_t(self):
        return (self.gquark()).ghdrn_t()

    def gmntm(self):
        return (self.gquark()).gmntm()

    def gflvr(self):
        return (self.gquark()).gflvr()

    def gqrk_hdrn_p(self):
        return (self.gquark()).gqrk_hdrn_p()

    def ghdrn_ontime(self):
        return self.hdrn_ontime

    def gqrktprp(self):
        try:
            return self._qrktprp
        except AttributeError:
            self._qrktprp = (self.tm, self.hdrn_n, self.nmbr) + self.quark.gqrkprp()
            return self._qrktprp

    def __eq__(self, other):
        return isinstance(other, qrk_ontime) and (self.gqrktprp() == other.gqrktprp())


class hdrn_ontime:
    # a class which takes hadrons and  associates  time  and  nmbr    to  them
    # the time stands for sink, source or current, while the nmbr   stands for
    # their position in the contraction  list,  this  position  is  needed  to
    # sepcify the sign of the diagram  due    to    the      Grassmann-Algebra
    def __init__(self, tm, nmbr, hadron):
        self.tm = tm
        self.nmbr = nmbr
        self.hadron = hadron

    def gtm(self):
        return self.tm

    def gnmbr(self):
        return self.nmbr

    def ghdrn(self):
        return self.hadron

    def ghdrn_t(self):
        return self.hadron.ghdrn_t()

    def gnqrks(self):
        # this is needed to determine the correct sign coming from the   grassmann
        return len((self.hadron).O())

    def gqrks(self, counter):
        # this generates the version    of     the     quarks    within the hadron
        # that        exists           on          the          time     slice  tm
        qrk_list = []
        for i, quark in enumerate((self.hadron).O()):
            qrk_list.append(qrk_ontime(self, counter + i, quark))
        return qrk_list

    def __eq__(self, other):
        return (
            isinstance(other, hdrn_ontime)
            and self.gtm() == other.gtm()
            and self.ghdrn() == other.ghdrn()
        )
