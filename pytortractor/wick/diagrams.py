"""Propagators and Wick diagrams.

``prpgtr``
    a contracted quark pair,
``dgrm``
    one Wick diagram: a product of propagators and a numerical factor,
``dgrm_container``
    a sum of diagrams.
"""

from ..logs import get_logger

log = get_logger(__name__)


class dgrm_container:
    def __init__(self, *dgrms):
        self.dgrms = dgrms

    def gdiagrams(self):
        return [
            diagram
            for diagram in list(self.dgrms)
            if isinstance(diagram, dgrm) and diagram.gff() != 0
        ]

    def gdgrms(self):
        sp1 = list(self.dgrms)
        simsp1 = []
        seen = set()
        counter = 0
        log.info(f"Start simplifying {len(sp1)} diagrams")
        for i1 in range(len(sp1)):
            if i1 in seen:
                continue
            else:
                simsp1.append(sp1[i1])
            for i2 in range(i1 + 1, len(sp1)):
                if i2 in seen:
                    continue
                if sp1[i1] == sp1[i2]:
                    counter += 1
                    simsp1[-1] = simsp1[-1] + sp1[i2]
                    seen.add(i2)
            if i1 % 100 == 0 and i1 != 0:
                log.info(f"*** Simplifying went through diagram {i1} ***")
        log.info(f" {counter} diagrams have been reduced")
        return [diagram for diagram in simsp1 if isinstance(diagram, dgrm) and diagram.gff() != 0]

    def __add__(self, other):
        if isinstance(other, int) and other == 0:
            return self
        elif isinstance(other, dgrm_container):
            ndgrms = self.gdiagrams() + other.gdiagrams()
            return dgrm_container(*ndgrms)
        elif isinstance(other, dgrm):
            ndgrms = self.gdiagrams() + [other]
            return dgrm_container(*ndgrms)

    def __radd__(self, other):
        if isinstance(other, int) and other == 0:
            return self + other
        elif isinstance(other, dgrm):
            return self + other
        else:
            raise TypeError("Undefined addition +operator")


class prpgtr:
    # a class to store the contracted quark    pair    into    a    propagator
    def __init__(self, factor, quark1, quark2):
        self.quark1 = quark1
        self.quark2 = quark2
        self.factor = factor

    def gqrk1(self):
        return self.quark1

    def gqrk2(self):
        return self.quark2

    def ghdrn1(self):
        return self.quark1.ghdrn_ontime()

    def ghdrn2(self):
        return self.quark2.ghdrn_ontime()

    def gbar(self):
        if (self.quark1).gflvr()[-1] == "B":
            return self.quark1
        else:
            return self.quark2

    def gnbar(self):
        if (self.quark1).gflvr()[-1] != "B":
            return self.quark1
        else:
            return self.quark2

    def gHbar(self):
        return self.gbar().ghdrn_ontime()

    def gHnbar(self):
        return self.gnbar().ghdrn_ontime()

    def gff(self):
        return self.factor

    def numbering(self):
        return [self.gnbar().gnmbr(), self.gbar().gnmbr()]

    def __mul__(self, other):
        if isinstance(other, prpgtr):
            nff = self.gff() * other.gff()
            return dgrm(nff, *(self, other))
        elif isinstance(other, dgrm):
            nwprpgtrs = other.gpropagators() + [self]
            nff = self.gff()
            for propagator in nwprpgtrs:
                nff *= propagator.gff()
            return dgrm(nff, *nwprpgtrs)

    def __rmul__(self, other):
        if isinstance(other, dgrm):
            return self * other
        else:
            raise TypeError(f"Error: Undefined multiplication with a propagator")

    def gproperties(self):
        return self.gnbar().gqrktprp() + self.gbar().gqrktprp()

    def __eq__(self, other):
        return isinstance(other, prpgtr) and self.gproperties() == other.gproperties()


def sgn_dgrm(*prpgtrs):
    permuted_elements = []
    for propagator in prpgtrs:
        if not isinstance(propagator, prpgtr):
            raise TypeError(
                "You are trying to calculate the grassmann sing for a non-propagator-typed object"
            )
        order = propagator.numbering()
        quark = order[0]
        quarkbar = order[1]
        permuted_elements.append(quark)
        permuted_elements.append(quarkbar)
    inversions = 0
    nF = len(permuted_elements)
    for i in range(nF):
        for j in range(i + 1, nF):
            if permuted_elements[i] > permuted_elements[j]:
                inversions += 1
    sign = (-1) ** inversions
    return sign


def tl_ff_prp(*prpgtrs):
    nff = 1
    for propagator in prpgtrs:
        nff *= propagator.gff()
    return nff


def einzigartige_prpgtrs(*prpgtrs):
    for propagator in prpgtrs:
        if not isinstance(propagator, prpgtr):
            raise TypeError("Problem with comparing propagators")
    gesehene_quarks = []

    for prp in prpgtrs:
        q1, q2 = prp.gqrk1(), prp.gqrk2()
        if q1 in gesehene_quarks or q2 in gesehene_quarks:
            return False
        gesehene_quarks.append(q1)
        gesehene_quarks.append(q2)
    return True


def deep_tuple(lst):
    return tuple(deep_tuple(item) if isinstance(item, list) else item for item in lst)


class dgrm:
    def __init__(self, factor, *prpgtrs):
        self.prpgtrs = prpgtrs
        self.factor = factor

    def gpropagators(self):
        return list(self.prpgtrs)

    def gff(self):
        return self.factor

    # mehr funktionen um Informationen rauszuholen
    def __mul__(self, other):
        if isinstance(other, dgrm):
            nwprpgtrs = self.gpropagators() + other.gpropagators()
            nff = 1
            for propagator in nwprpgtrs:
                nff *= propagator.gff()
            return dgrm(nff, *nwprpgtrs)
        elif isinstance(other, prpgtr):
            nwprpgtrs = self.gpropagators() + [other]
            nff = 1
            for propagator in nwprpgtrs:
                nff *= propagator.gff()
            return dgrm(nff, *nwprpgtrs)
        elif isinstance(other, int):
            nff = other * self.gff()
            return dgrm(nff, *self.gpropagators())

    def __rmul__(self, other):
        if isinstance(other, prpgtr):
            return self * other
        elif isinstance(other, int):
            return self * other
        else:
            raise TypeError(f"Error: Undefined multiplication with a diagram")

    def bulavision(self):
        list_of_propagators = []
        for propagator in self.gpropagators():
            q1 = propagator.gbar()
            q2 = propagator.gnbar()
            list_of_propagators.append(
                [
                    [q2.gtm(), q2.ghdrn_n(), q2.gqrk_hdrn_p()],
                    [q1.gtm(), q1.ghdrn_n(), q1.gqrk_hdrn_p()],
                ]
            )
        print("numerical factor = ", self.gff())
        print("Topology: ")
        print(list_of_propagators)
        # imported lazily so that matplotlib is only needed for plotting
        from .plotting import diagramplot

        diagramplot(self)
        return list_of_propagators
        print("************************************************")

    def getContraction(self):
        list_of_propagators = []
        for propagator in self.gpropagators():
            q1 = propagator.gbar()
            q2 = propagator.gnbar()
            list_of_propagators.append(
                [
                    [q2.gtm(), q2.ghdrn_n(), q2.gqrk_hdrn_p()],
                    [q1.gtm(), q1.ghdrn_n(), q1.gqrk_hdrn_p()],
                ]
            )
        return list_of_propagators

    def __add__(self, other):
        if isinstance(other, int) and other == 0:
            return self
        elif isinstance(other, dgrm):
            if self == other:
                nff = self.gff() + other.gff()
                if nff == 0:
                    return 0
                else:
                    return dgrm(nff, *self.gpropagators())
            else:
                return dgrm_container(self, other)
        elif isinstance(other, dgrm_container):
            ndgrms = other.gdiagrams() + [self]
            return dgrm_container(*ndgrms)
            # else:
            #    raise TypeError("Error: Failed to add a diagram to a set of diagrams")

    def __radd__(self, other):
        if isinstance(other, int) and other == 0:
            return self
        elif isinstance(other, dgrm):
            return self + other
        elif isinstance(other, dgrm_container):
            return self + other
        else:
            raise TypeError("Undefined addition +operator with diagrams")

    def __eq__(self, other):
        if isinstance(other, dgrm) and len(self.gpropagators()) == len(other.gpropagators()):
            prps_in_self = tuple(propagator.gproperties() for propagator in self.gpropagators())
            prps_in_other = tuple(propagator.gproperties() for propagator in other.gpropagators())
            # prps_in_self  = tuple(item[0] if isinstance(item, tuple) and len(item) == 1 else item for item in prps_in_self)
            # prps_in_other = tuple(item[0] if isinstance(item, tuple) and len(item) == 1 else item for item in prps_in_other)
            return set(prps_in_self) == set(prps_in_other)
        else:
            return False
