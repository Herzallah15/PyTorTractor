"""Symbolic hadron operators used to generate Wick contractions.

The classes in this module describe interpolating operators purely on the level of
their quark content:

``qrk``
    a quark that remembers the hadron it belongs to,
``hdrn``
    one single-hadron operator (the basic building block),
``mhdrn``
    a superposition of single-hadron operators,
``h2`` / ``h3`` / ``h4``
    products of two / three / four hadrons,
``mh2`` / ``mh3`` / ``mh4``
    superpositions of such products.

``bar`` returns the conjugated (creation) version of any of these objects.  The
arithmetic operators (``+``, ``-``, ``*``, ``/``) are overloaded so that operators can
be written down the way they appear on paper, e.g.
``(Kaon(1/2) * Pion(0) - 2**0.5 * Kaon(-1/2) * Pion(1)) / 3**0.5``.
"""

import warnings


# a class to generate quarks that remember from  which  hadron  they   are
# ff =           the numerical factor, with which the hadron is multiplied
# hdrn_t        =   the  hadron   type,   in   which   the   quark   lives
# mntm          =           the      momentum      of      the      hadron
# flvr          =           the        flavor        of     the      quark
# qrk_hdrn_p    =      the    quark    position    inside    the    hadron
class qrk:
    def __init__(self, hadron, ff, flvr, qrk_hdrn_p):
        self.hadron = hadron
        self.ff = ff
        self.hadron = hadron
        self.hdrn_t = self.hadron.ghdrn_t()
        self.mntm = self.hadron.gmntm()
        self.flvr = flvr
        self.qrk_hdrn_p = qrk_hdrn_p

    def ghadron():
        return self.hadron

    def gff(self):
        return self.ff

    def ghdrn_t(self):
        return self.hdrn_t

    def gmntm(self):
        return self.mntm

    def gflvr(self):
        return self.flvr

    def gqrk_hdrn_p(self):
        return self.qrk_hdrn_p

    def light_quarks_finder(self):
        if self.flvr == "u" or self.flvr == "d":
            return "Y"
        elif self.flvr == "uB" or self.flvr == "dB":
            return "YB"
        else:
            return self.flvr

    def gqrkprp(self):
        try:
            return self._qrkprp
        except AttributeError:
            self._qrkprp = (self.hdrn_t, self.mntm, self.light_quarks_finder(), self.qrk_hdrn_p)
            return self._qrkprp

    def __eq__(self, other):
        if isinstance(other, qrk):
            return self.gqrkprp() == other.gqrkprp()


# a class to generate one single-hadron state, that  has no  superposition
# this will be the most important calss, from which all other classes with
# multihadrons      and      superpositions      will     be     generated
# as shown below all properties of the hadron are inherited by the  quarks
# hdrn_t corresponds to the type of the hadron. It must end with B in case
# the     hadron     is         taken     to         be     in         bar
# ff corresponds to the numerical factor multiplied by the qurak structure
# mntm    is     the      momentum       carried       by    the    hadron
# qrks corresponds to the flavor structure of the  hadron,  they  must  be
# given  in   the   correct   order,   e.g.,    for   Nucleonp   we   have
# flavor structure is uud, and hence, qrks must be given as: 'u', 'u', 'd'
# barness   will     be     used   as  True in   the  bar  fuction,  which
# creates          the          corresponding    bar-version of the hadron
# O is a functiom to generate a list of all quarks (qrk-type) inside of it
# it     can    take     an argument "ffex" if we need the quark structure
# multiplied     by an  extra  factor, as required for multi-hadron states
# like h2 and h3s. When  the  hdrn-type     object     is    called    via
# bar,     the     block     under  "if barness"         is      evaluated
# otherwise, the block under "if not barness" will be executed accordingly
# the numerical factor of the hadron is forwarded to only one        quark
# all     other     quarks     obtain    a    numerical  factor    of    1
# we                     overload             operators                 to
# add 2 single hadrons to each  others    to    form    a    superposition
# add  one   single   hadron   to  a   superposition   of  single  hadrons
# multiply     a       single       hadron       with       a       number
# multiply two single hadrons with each others to build  a  rank-2  tensor
# multiply one single hadron with a superposition of     single    hadrons
# multiply one single hadron  with   rank-2  tensor  (i.e. a h2-object) to
# build  a     rank-3     tensor    i.e.,    a   three-hadron state object
# of          the         type              h3           ( three Hadrons )
# divide     a       single        hadron        with       a       number
class hdrn:
    def __init__(self, ff, hdrn_t, mntm, *qrks, barness=False):
        self.ff = ff
        self.hdrn_t = hdrn_t
        self.mntm = mntm
        if len(qrks) > 0 and isinstance(qrks[-1], bool):
            self.qrks = qrks[:-1]
            self.barness = qrks[-1]
        else:
            self.qrks = qrks
            self.barness = barness

    def gff(self):
        return self.ff

    def ghdrn_t(self):
        return self.hdrn_t

    def gmntm(self):
        return self.mntm

    def gqrks(self):
        return list(self.qrks)

    def gbarness(self):
        return self.barness

    def gallprp(self):
        return [self.hdrn_t, self.mntm, list(self.qrks), self.barness]

    def gAhdrn(self):
        return [self]

    def O(self, ffex=None):
        operator = []
        nmrclfctr = [1 for i in self.gqrks()]
        if ffex == None:
            nmrclfctr[0] = self.gff()
        else:
            nmrclfctr[0] = self.gff() * ffex
        if not self.barness:
            for i, qr in enumerate(self.qrks):
                operator.append(qrk(self, nmrclfctr[i], qr, i))
            return operator
        elif self.barness:
            karm = len(self.qrks) - 1
            for i, qr in enumerate(self.qrks):
                operator.append(qrk(self, nmrclfctr[i], qr, karm - i))
            return operator
        else:
            raise TypeError(
                f"Error in generating the list containing the flavor structure of the hadron"
            )

    def __eq__(self, other):
        return isinstance(other, hdrn) and self.gallprp() == other.gallprp()

    def __add__(self, other):
        if isinstance(other, hdrn):
            if self == other:
                nff = self.gff() + other.gff()
                return hdrn(nff, self.hdrn_t, self.mntm, *self.qrks, barness=self.barness)
            else:
                return mhdrn(2, self, other)
        elif isinstance(other, mhdrn):
            nwmhdrn = []
            appearence = 0
            for i, hadron in enumerate(other.gAhdrn()):
                if (hadron == self) and (appearence == 0):
                    nhdrn = hadron + self
                    nwmhdrn.append(nhdrn)
                    appearence += 1
                else:
                    nwmhdrn.append(hadron)
            if appearence == 0:
                nwlngt = other.glngt() + 1
                nwmhdrn.append(self)
                return mhdrn(nwlngt, *nwmhdrn)
            else:
                nwlngt = other.glngt()
                return mhdrn(nwlngt, *nwmhdrn)

    def __radd__(self, other):
        if isinstance(other, mhdrn):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, hdrn):
            return self + (-1 * other)
        elif isinstance(other, mhdrn):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, hdrn):
            return other + (-1 * self)
        elif isinstance(other, mhdrn):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):  # Include sp.Basic, sp.Number
            nff = other * (self.gff())
            return hdrn(nff, self.hdrn_t, self.mntm, *self.qrks, barness=self.barness)
        elif isinstance(other, hdrn):
            return h2(self, other)
        elif isinstance(other, mhdrn):
            nh2 = []
            for hadron in other.gAhdrn():
                nh2.append(self * hadron)
            return mh2(other.glngt(), *nh2)
        elif isinstance(other, h2):
            hdrnpair = h2(self, other.ghdrn1())
            return h3(hdrnpair, other.ghdrn2())
        elif isinstance(other, mh2):
            nh3 = []
            for two_hadrons in other.gAhdrn():
                nh3.append(self * two_hadrons)
            return mh3(other.glngt(), *nh3)
        elif isinstance(other, h3):
            return h4(self * other.ghdrn1() * other.ghdrn2(), other.ghdrn3())
        elif isinstance(other, mh3):
            nh4 = []
            for triplet_hadrons in other.gAhdrn():
                nh4.append(self * triplet_hadrons)
            return mh4(self.glngt(), *nh4)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, mhdrn):
            nh2 = []
            for hadron in other.gAhdrn():
                nh2.append(hadron * self)
            return mh2(other.glngt(), *nh2)
        elif isinstance(other, h2):
            return h3(other, self)
        elif isinstance(other, mh2):
            nh3 = []
            for two_hadrons in other.gAhdrn():
                nh3.append(two_hadrons * self)
            return mh3(other.glngt(), *nh3)
        elif isinstance(other, h3):
            return h4(other, self)
        elif isinstance(other, mh3):
            nh4 = []
            for triplet_hadrons in other.gAhdrn():
                nh4.append(triplet_hadrons * self)
            return mh4(self.glngt(), *nh4)
        raise TypeError(f"Unsupported operand type(s) for *")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nff = (self.gff()) / other
            return hdrn(nff, self.hdrn_t, self.mntm, *self.qrks, barness=self.barness)

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"Unsupported operand type(s) for /")


# function     to     generate    the   bar version of a one single-hadron
# if the hadron is to be taken in bar, then its name will    be    changed
# B is removed  when  taking  the  bar of a hadron which is already in bar
# or  B is   added    in  when     the    hadron    is    not    in    bar
def barOH(hdrn_state):

    ff = hdrn_state.gff()
    mntm = hdrn_state.gmntm()
    qrks = hdrn_state.gqrks()

    if hdrn_state.ghdrn_t()[-1] == "B":
        warnings.warn(
            "You are taking the bar of a hadron already in bar! Notice that quark positions in a "
            "bar-bar hadron follow the order of the flavor structure in the bar hadron.",
            stacklevel=3,
        )
        hdrn_t = hdrn_state.ghdrn_t()[:-1]
    else:
        hdrn_t = hdrn_state.ghdrn_t() + "B"
    nwqrks = []
    for i in qrks:
        if i[-1] == "B":
            nwqrks.append(i[0])
        else:
            nwqrks.append(i + "B")
    nwqrks.reverse()
    return hdrn(ff, hdrn_t, mntm, *nwqrks, barness=True)


# this is the main function that is going to be used to generate  the  bar
# for arbitrary state of hadrons, i.e.  single  hadron,  multihadrons  and
# also                                                      superpositions
# generate the bar      version         for         a        single-hadron
# generate the bar      version     for  a superposition of single-hadrons
# generate the bar      version for  a    h2-type operator (rank-2 tensor)
# generate   the     bar     version for    a      multi-h2-hadron   state
# generate the bar      version for  a    h3-type operator (rank-3 tensor)
# generate   the     bar     version for    a      multi-h3-hadron   state
def bar(hdrn_state):
    if isinstance(hdrn_state, hdrn):
        return barOH(hdrn_state)
    elif isinstance(hdrn_state, mhdrn):
        nwhdrns = []
        for hadron in hdrn_state.gAhdrn():
            nwhdrns.append(barOH(hadron))
        return mhdrn(hdrn_state.glngt(), *nwhdrns)
    elif isinstance(hdrn_state, h2):
        hdrn1 = barOH(hdrn_state.ghdrn1())
        hdrn2 = barOH(hdrn_state.ghdrn2())
        return h2(hdrn2, hdrn1)
    elif isinstance(hdrn_state, mh2):
        nwh2 = []
        for tnsr in hdrn_state.gAhdrn():
            hdrn1 = barOH(tnsr.ghdrn1())
            hdrn2 = barOH(tnsr.ghdrn2())
            nwh2.append(h2(hdrn2, hdrn1))
        return mh2(hdrn_state.glngt(), *nwh2)
    elif isinstance(hdrn_state, h3):
        hdrn1 = barOH(hdrn_state.ghdrn1())
        hdrn2 = barOH(hdrn_state.ghdrn2())
        hdrn3 = barOH(hdrn_state.ghdrn3())
        nhdrnpair = hdrn3 * hdrn2
        return h3(nhdrnpair, hdrn1)
    elif isinstance(hdrn_state, mh3):
        nwh3 = []
        for tnsr in hdrn_state.gAhdrn():
            hdrn1 = barOH(tnsr.ghdrn1())
            hdrn2 = barOH(tnsr.ghdrn2())
            hdrn3 = barOH(tnsr.ghdrn3())
            nhdrnpair = hdrn3 * hdrn2
            nwh3.append(h3(nhdrnpair, hdrn1))
        return mh3(hdrn_state.glngt(), *nwh3)
    elif isinstance(hdrn_state, h4):
        hdrn1 = barOH(hdrn_state.ghdrn1())
        hdrn2 = barOH(hdrn_state.ghdrn2())
        hdrn3 = barOH(hdrn_state.ghdrn3())
        hdrn4 = barOH(hdrn_state.ghdrn4())
        nhdrntrip = hdrn4 * hdrn3 * hdrn2
        return h4(nhdrntrip, hdrn1)
    elif isinstance(hdrn_state, mh4):
        nwh4 = []
        for tnsr in hdrn_state.gAhdrn():
            hdrn1 = barOH(tnsr.ghdrn1())
            hdrn2 = barOH(tnsr.ghdrn2())
            hdrn3 = barOH(tnsr.ghdrn3())
            hdrn4 = barOH(tnsr.ghdrn4())
            nhdrntrip = hdrn4 * hdrn3 * hdrn2
            nwh4.append(h4(nhdrntrip, hdrn1))
        return mh4(hdrn_state.glngt(), *nwh4)


# this  calss  is  a  superposition     of     single-hadron     operators
# sts_n = number of states. It tells how many hadorns are in superposition
# hdrns              are                    hdrn-type              objects
# get-functions to extract all   relevant     infromations  from the mhdrn
# function      to      get      the    length    of   the   superposition
# function         to           pick       up        hadron number "nhdrn"
# function         to           give    all   hadrons in the superposition
# add        two       mhdrn       states       to       each       others
# add  one   single   hadron   to  a   superposition   of  single  hadrons
# see if  the self can be added to one of the hadrons of the superposition
# if self was not already added, then add it    to     the   superposition
# if self is already added,  then just   return  the  total  superposition
# multiply   an   mhdrn-object       state       with       a       number
# multiply one single hadron with a superposition of     single    hadrons
# divide    an    mhdrn-object       state       with       a       number
class mhdrn:
    def __init__(self, sts_n, *hdrns):
        self.sts_n = sts_n
        self.hdrns = hdrns

    def glngt(self):
        return self.sts_n

    def gOhdrn(self, nhdrn):
        return self.hdrns[nhdrn]

    def gAhdrn(self):
        return list(self.hdrns)

    def __add__(self, other):
        if isinstance(other, mhdrn):
            added_sts_n = other.glngt() + self.glngt()
            added_hdrns = other.gAhdrn() + self.gAhdrn()
            return mhdrn(added_sts_n, *added_hdrns)
        elif isinstance(other, hdrn):
            nwmhdrn = []
            appearence = 0
            for i, hadron in enumerate(self.gAhdrn()):
                if (hadron == other) and (appearence == 0):
                    nhdrn = hadron + other
                    nwmhdrn.append(nhdrn)
                    appearence += 1
                else:
                    nwmhdrn.append(hadron)
            if appearence == 0:

                nwlngt = self.glngt() + 1
                nwmhdrn.append(other)
                return mhdrn(nwlngt, *nwmhdrn)
            else:

                nwlngt = self.glngt()
                return mhdrn(nwlngt, *nwmhdrn)

    def __radd__(self, other):
        if isinstance(other, hdrn):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, mhdrn):
            return self + (-1 * other)
        elif isinstance(other, hdrn):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, mhdrn):
            return other + (-1 * self)
        elif isinstance(other, hdrn):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nwhdrns = []
            for hadron in self.gAhdrn():
                nwhdrns.append(other * hadron)
            return mhdrn(self.sts_n, *nwhdrns)
        elif isinstance(other, hdrn):
            nh2 = []
            for hadron in self.gAhdrn():
                nh2.append(hadron * other)
            return mh2(self.glngt(), *nh2)
        elif isinstance(other, mh2):
            h3container = []
            totalngth = self.glngt() * other.glngt()
            for hadron in self.gAhdrn():
                for tnsr in other.gAhdrn():
                    h3container.append(hadron * tnsr)
            return mh3(totalngth, *h3container)
        elif isinstance(other, h2):
            h3container = []
            for hadron in self.gAhdrn():
                h3container.append(hadron * other)
            return mh3(totalngth, *h3container)
        elif isinstance(other, mhdrn):
            h2container = []
            totalngth = self.glngt() * other.glngt()
            for hadron1 in self.gAhdrn():
                for hadron2 in other.gAhdrn():
                    h2container.append(hadron1 * hadron2)
            return mh2(totalngth, *h2container)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, hdrn):
            nh2 = []
            for hadron in self.gAhdrn():
                nh2.append(other * hadron)
            return mh2(self.glngt(), *nh2)
        elif isinstance(other, mh2):
            h3container = []
            totalngth = self.glngt() * other.glngt()
            for hadron in self.gAhdrn():
                for tnsr in other.gAhdrn():
                    h3container.append(tnsr * hadron)
            return mh3(totalngth, *h3container)
        elif isinstance(other, h2):
            h3container = []
            for hadron in self.gAhdrn():
                h3container.append(other * hadron)
            return mh3(totalngth, *h3container)
        elif isinstance(other, mhdrn):
            h2container = []
            totalngth = self.glngt() * other.glngt()
            for hadron1 in self.gAhdrn():
                for hadron2 in other.gAhdrn():
                    h2container.append(hadron2 * hadron1)
            return mh2(totalngth, *h2container)
        else:
            raise TypeError(f"wrong multiplication with multihadron state")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nwhdrns = []
            for hadron in self.gAhdrn():
                nwhdrns.append(hadron / other)
            return mhdrn(self.sts_n, *nwhdrns)

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            nwhdrns = []
            for hadron in self.gAhdrn():
                nwhdrns.append(hadron / other)
            return mhdrn(self.sts_n, *nwhdrns)
        else:
            raise TypeError(f"wrong division with multihadron state")


# a class  to  generate     a     two-hadron     state     (rank-2 tensor)
# hdrn1 is the first  hadron  while      hdrn2 is the      second      one
# ff1  and   ff2   are   the   numerical   factors  inside hdrn1 and hdrn2
# functions to  get the   individual   hadrons   of   the   tensor product
# add one zwhdrn-type object to a  superposition  of  zwhdrn-type  objects
# multiply     a       single       h2-type      with        a      number
# multiply one single hadron with  rank-2    tensor (i.e.m a h2-object) to
# build  a     rank-3     tensor    i.e.,    a   three-hadron state object
# of                 the                    type                        h3
# Divide       a          single       h2-type       with      a    number
class h2:
    def __init__(self, hdrn1, hdrn2):
        self.hdrn1 = hdrn1
        self.hdrn2 = hdrn2
        self.ff1 = (self.hdrn1).gff()
        self.ff2 = (self.hdrn2).gff()

    def gsprnf(self):
        return self.ff1 * self.ff2

    def ghdrn1(self):
        return hdrn(
            self.ff1 * self.ff2,
            (self.hdrn1).ghdrn_t(),
            (self.hdrn1).gmntm(),
            *(self.hdrn1).gqrks(),
            barness=(self.hdrn1).gbarness(),
        )

    def ghdrn2(self):
        return hdrn(
            1,
            (self.hdrn2).ghdrn_t(),
            (self.hdrn2).gmntm(),
            *(self.hdrn2).gqrks(),
            barness=(self.hdrn2).gbarness(),
        )

    def gAhdrn(self):
        return [self.ghdrn1(), self.ghdrn2()]

    def __eq__(self, other):
        return (
            isinstance(other, h2)
            and (self.ghdrn1() == other.ghdrn1())
            and (self.ghdrn2() == other.ghdrn2())
        )

    def __add__(self, other):
        if isinstance(other, h2):
            if self == other:
                nhdrn1 = self.ghdrn1() + other.ghdrn1()
                return h2(nhdrn1, self.ghdrn2())
            else:
                return mh2(2, self, other)
        elif isinstance(other, mh2):
            nwh2 = []
            appearence = 0
            for i, towhadrons in enumerate(other.gAhdrn()):

                if (towhadrons == self) and (appearence == 0):
                    nthdrns = towhadrons + self
                    nwh2.append(nthdrns)
                    appearence += 1
                else:
                    nwh2.append(towhadrons)
            if appearence == 0:
                nwlngt = other.glngt() + 1
                nwh2.append(self)
                return mh2(nwlngt, *nwh2)
            else:
                nwlngt = other.glngt()
                return mh2(nwlngt, *nwh2)

    def __radd__(self, other):
        if isinstance(other, mh2):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, h2):
            return self + (-1 * other)
        elif isinstance(other, mh2):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, h2):
            return other + (-1 * self)
        elif isinstance(other, mh2):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = other * self.ghdrn1()
            return h2(nhdrn1, self.ghdrn2())
        elif isinstance(other, hdrn):
            return h3(self, other)
        elif isinstance(other, mhdrn):
            h3container = []
            totalngth = other.glngt()
            for hadron in other.gAhdrn():
                h3container.append(self * hadron)
            return mh3(totalngth, *h3container)
        elif isinstance(other, h2):
            hdrn_trip = self.ghdrn1() * self.ghdrn2() * other.ghdrn1()
            return h4(hdrn_trip, other.ghdrn2())
        elif isinstance(other, mh2):
            h4container = []
            totalngth = other.glngt()
            for two_hadron in other.gAhdrn():
                h4container.append(self * two_hadron)
            return mh4(totalngth, *h4container)
        elif isinstance(other, mhdrn):
            h4container = []
            totalngth = self.glngt() * other.glngt()
            for tnsr1 in self.gAhdrn():
                for tnsr2 in other.gAhdrn():
                    h4container.append(tnsr1 * tnsr2)
            return mh4(totalngth, *h4container)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, hdrn):
            hdrnpair = h2(other, self.ghdrn1())
            return h3(hdrnpair, self.ghdrn2())
        elif isinstance(other, mhdrn):
            h3container = []
            totalngth = other.glngt()
            for hadron in other.gAhdrn():
                h3container.append(hadron * self)
            return mh3(totalngth, *h3container)
        elif isinstance(other, h2):
            hdrn_trip = other.ghdrn1() * other.ghdrn2() * self.ghdrn1()
            return h4(hdrn_trip, self.ghdrn2())
        elif isinstance(other, mh2):
            h4container = []
            totalngth = other.glngt()
            for two_hadron in other.gAhdrn():
                h4container.append(two_hadron * self)
            return mh4(totalngth, *h4container)
        elif isinstance(other, mhdrn):
            h4container = []
            totalngth = self.glngt() * other.glngt()
            for tnsr1 in self.gAhdrn():
                for tnsr2 in other.gAhdrn():
                    h4container.append(tnsr2 * tnsr1)
            return mh4(totalngth, *h4container)
        raise TypeError(f"Unsupported operand type(s) for *")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = self.ghdrn1() / other
            return h2(nhdrn1, self.ghdrn2())

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"Unsupported operand type(s) for /")


# this  class  is  a  superposition      of      two-hadrons     operators
# it is built similar to    class of superposition of single hadrons mhdrn
class mh2:
    def __init__(self, sts_n, *h2s):
        self.sts_n = sts_n
        self.h2s = h2s

    def glngt(self):
        return self.sts_n

    def gOhdrn(self, nhdrn):
        return self.h2s[nhdrn]

    def gAhdrn(self):
        return list(self.h2s)

    def __add__(self, other):
        if isinstance(other, mh2):
            added_sts_n = other.glngt() + self.glngt()
            added_hdrns = other.gAhdrn() + self.gAhdrn()
            return mh2(added_sts_n, *added_hdrns)
        elif isinstance(other, h2):
            nwh2 = []
            appearence = 0
            for i, tnsor in enumerate(self.gAhdrn()):
                if (tnsor == other) and (appearence == 0):
                    nhdrn = tnsor + other
                    nwh2.append(nhdrn)
                    appearence += 1
                else:
                    nwh2.append(tnsor)
            if appearence == 0:
                nwlngt = self.glngt() + 1
                nwh2.append(other)
                return mh2(nwlngt, *nwh2)
            else:
                nwlngt = self.glngt()
                return mh2(nwlngt, *nwh2)

    def __radd__(self, other):
        if isinstance(other, h2):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, mh2):
            return self + (-1 * other)
        elif isinstance(other, h2):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, mh2):
            return other + (-1 * self)
        elif isinstance(other, h2):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nwh2s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = tnsor.ghdrn1() * other
                nwh2s.append(h2(nhdrn1, tnsor.ghdrn2()))
            return mh2(self.sts_n, *nwh2s)
        elif isinstance(other, hdrn):
            nh3 = []
            for two_hadrons in self.gAhdrn():
                nh3.append(two_hadrons * other)
            return mh3(self.glngt(), *nh3)
        elif isinstance(other, mh1):
            h3container = []
            totalngth = self.glngt() * other.glngt()
            for hadron in other.gAhdrn():
                for tnsr in self.gAhdrn():
                    h3container.append(tnsr * hadron)
            return mh3(totalngth, *h3container)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, hdrn):
            nh3 = []
            for two_hadrons in self.gAhdrn():
                nh3.append(other * two_hadrons)
            return mh3(self.glngt(), *nh3)
        elif isinstance(other, mh1):
            h3container = []
            totalngth = self.glngt() * other.glngt()
            for hadron in other.gAhdrn():
                for tnsr in self.gAhdrn():
                    h3container.append(hadron * tnsr)
            return mh3(totalngth, *h3container)
        else:
            raise TypeError(f"wrong multiplication with multihadron state")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nwh2s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = tnsor.ghdrn1() / other
                nwh2s.append(h2(nhdrn1, tnsor.ghdrn2()))
            return mh2(self.sts_n, *nwh2s)

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"wrong division with multihadron state")


# a class  to  generate     a    three-hadron     state     (rank-3 tensor)
# built similar     to     a        two-hadron       single      state   h2
class h3:
    def __init__(self, hdrn_pair, hdrn3):
        self.hdrn_pair = hdrn_pair
        self.hdrn1 = (self.hdrn_pair).ghdrn1()
        self.hdrn2 = (self.hdrn_pair).ghdrn2()
        self.hdrn3 = hdrn3
        self.ff1 = (self.hdrn1).gff()
        self.ff2 = (self.hdrn2).gff()
        self.ff3 = (self.hdrn3).gff()
        self.totalff = self.ff1 * self.ff2 * self.ff3

    def gsprnf(self):
        return self.totalff

    def ghdrn1(self):
        return hdrn(
            self.totalff,
            (self.hdrn1).ghdrn_t(),
            (self.hdrn1).gmntm(),
            *(self.hdrn1).gqrks(),
            barness=(self.hdrn1).gbarness(),
        )

    def ghdrn2(self):
        return hdrn(
            1,
            (self.hdrn2).ghdrn_t(),
            (self.hdrn2).gmntm(),
            *(self.hdrn2).gqrks(),
            barness=(self.hdrn2).gbarness(),
        )

    def ghdrn3(self):
        return hdrn(
            1,
            (self.hdrn3).ghdrn_t(),
            (self.hdrn3).gmntm(),
            *(self.hdrn3).gqrks(),
            barness=(self.hdrn3).gbarness(),
        )

    def gAhdrn(self):
        return [self.ghdrn1(), self.ghdrn2(), self.ghdrn3()]

    def __eq__(self, other):
        return (
            isinstance(other, h3)
            and self.ghdrn1() == other.ghdrn1()
            and self.ghdrn2() == other.ghdrn2()
            and self.ghdrn3() == other.ghdrn3()
        )

    def __add__(self, other):
        if isinstance(other, h3):
            if self == other:
                nhdrn1 = self.ghdrn1() + other.ghdrn1()
                nhdrn_pair = nhdrn1 * self.ghdrn2()
                return h3(nhdrn_pair, self.ghdrn3())
            else:
                return mh3(2, self, other)
        elif isinstance(other, mh3):
            nwh3 = []
            appearence = 0
            for i, thrhadrons in enumerate(other.gAhdrn()):
                if (thrhadrons == self) and (appearence == 0):
                    nthdrns = thrhadrons + self
                    nwh3.append(nthdrns)
                    appearence += 1
                else:
                    nwh3.append(thrhadrons)
            if appearence == 0:
                nwlngt = other.glngt() + 1
                nwh3.append(self)
                return mh3(nwlngt, *nwh3)
            else:
                nwlngt = other.glngt()
                return mh3(nwlngt, *nwh3)

    def __radd__(self, other):
        if isinstance(other, mh3):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, h3):
            return self + (-1 * other)
        elif isinstance(other, mh3):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, h3):
            return other + (-1 * self)
        elif isinstance(other, mh3):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = other * self.ghdrn1()
            nhdrn_pair = nhdrn1 * self.ghdrn2()
            return h3(nhdrn_pair, self.ghdrn3())
        elif isinstance(other, hdrn):
            return h4(self, other)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, hdrn):
            return h4(other * self.ghdrn1() * self.ghdrn2(), self.ghdrn3())
        else:
            raise TypeError(f"Unsupported operand type(s) for *")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = self.ghdrn1() / other
            nhdrn_pair = nhdrn1 * self.ghdrn2()
            return h3(nhdrn_pair, self.ghdrn3())

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"Unsupported operand type(s) for /")


# this  class  is  a  superposition      of    three-hadrons     operators
# it is built similar to    class of superposition of single hadrons mhdrn
class mh3:
    def __init__(self, sts_n, *h3s):
        self.sts_n = sts_n
        self.h3s = h3s

    def glngt(self):
        return self.sts_n

    def gOhdrn(self, nhdrn):
        return self.h3s[nhdrn]

    def gAhdrn(self):
        return list(self.h3s)

    def __add__(self, other):
        if isinstance(other, mh3):
            added_sts_n = other.glngt() + self.glngt()
            added_hdrns = other.gAhdrn() + self.gAhdrn()
            return mh3(added_sts_n, *added_hdrns)
        elif isinstance(other, h3):
            nwh3 = []
            appearence = 0
            for i, thrhadrons in enumerate(self.gAhdrn()):
                if (thrhadrons == other) and (appearence == 0):
                    nthdrns = thrhadrons + other
                    nwh3.append(nthdrns)
                    appearence += 1
                else:
                    nwh3.append(thrhadrons)
            if appearence == 0:
                nwlngt = self.glngt() + 1
                nwh3.append(other)
                return mh3(nwlngt, *nwh3)
            else:
                nwlngt = self.glngt()
                return mh3(nwlngt, *nwh3)

    def __radd__(self, other):
        if isinstance(other, h3):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, mh3):
            return self + (-1 * other)
        elif isinstance(other, h3):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, mh3):
            return other + (-1 * self)
        elif isinstance(other, h3):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nwh3s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = other * tnsor.ghdrn1()
                nhdrn_pair = nhdrn1 * tnsor.ghdrn2()
                nwh3s.append(h3(nhdrn_pair, tnsor.ghdrn3()))
            return mh3(self.sts_n, *nwh3s)
        elif isinstance(other, hdrn):
            nh4 = []
            for triplet_hadrons in self.gAhdrn():
                nh4.append(triplet_hadrons * other)
            return mh4(self.glngt(), *nh4)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        elif isinstance(other, hdrn):
            nh4 = []
            for triplet_hadrons in self.gAhdrn():
                nh4.append(other * triplet_hadrons)
            return mh4(self.glngt(), *nh4)
        else:
            raise TypeError(f"wrong multiplication with multihadron state")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nwh3s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = tnsor.ghdrn1() / other
                nhdrn_pair = nhdrn1 * tnsor.ghdrn2()
                nwh3s.append(h3(nhdrn_pair, tnsor.ghdrn3()))
            return mh3(self.sts_n, *nwh3s)

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"wrong division with multihadron state")


class h4:
    def __init__(self, hdrn_trip, hdrn4):
        self.hdrn_trip = hdrn_trip
        self.hdrn1 = (self.hdrn_trip).ghdrn1()
        self.hdrn2 = (self.hdrn_trip).ghdrn2()
        self.hdrn3 = (self.hdrn_trip).ghdrn3()
        self.hdrn4 = hdrn4
        self.ff1 = (self.hdrn1).gff()
        self.ff2 = (self.hdrn2).gff()
        self.ff3 = (self.hdrn3).gff()
        self.ff4 = (self.hdrn4).gff()
        self.totalff = self.ff1 * self.ff2 * self.ff3 * self.ff4

    def gsprnf(self):
        return self.totalff

    def ghdrn1(self):
        return hdrn(
            self.totalff,
            (self.hdrn1).ghdrn_t(),
            (self.hdrn1).gmntm(),
            *(self.hdrn1).gqrks(),
            barness=(self.hdrn1).gbarness(),
        )

    def ghdrn2(self):
        return hdrn(
            1,
            (self.hdrn2).ghdrn_t(),
            (self.hdrn2).gmntm(),
            *(self.hdrn2).gqrks(),
            barness=(self.hdrn2).gbarness(),
        )

    def ghdrn3(self):
        return hdrn(
            1,
            (self.hdrn3).ghdrn_t(),
            (self.hdrn3).gmntm(),
            *(self.hdrn3).gqrks(),
            barness=(self.hdrn3).gbarness(),
        )

    def ghdrn4(self):
        return hdrn(
            1,
            (self.hdrn4).ghdrn_t(),
            (self.hdrn4).gmntm(),
            *(self.hdrn4).gqrks(),
            barness=(self.hdrn4).gbarness(),
        )

    def gAhdrn(self):
        return [self.ghdrn1(), self.ghdrn2(), self.ghdrn3(), self.ghdrn4()]

    def __eq__(self, other):
        return (
            isinstance(other, h3)
            and self.ghdrn1() == other.ghdrn1()
            and self.ghdrn2() == other.ghdrn2()
            and self.ghdrn3() == other.ghdrn3()
            and self.ghdrn4() == other.ghdrn4()
        )

    def __add__(self, other):
        if isinstance(other, h4):
            if self == other:
                nhdrn1 = self.ghdrn1() + other.ghdrn1()
                nhdrn_trip = nhdrn1 * self.ghdrn2() * self.ghdrn3()
                return h3(nhdrn_trip, self.ghdrn4())
            else:
                return mh4(2, self, other)
        elif isinstance(other, mh4):
            nwh4 = []
            appearence = 0
            for i, thrhadrons in enumerate(other.gAhdrn()):
                if (thrhadrons == self) and (appearence == 0):
                    nthdrns = thrhadrons + self
                    nwh4.append(nthdrns)
                    appearence += 1
                else:
                    nwh4.append(thrhadrons)
            if appearence == 0:
                nwlngt = other.glngt() + 1
                nwh4.append(self)
                return mh4(nwlngt, *nwh4)
            else:
                nwlngt = other.glngt()
                return mh4(nwlngt, *nwh4)

    def __radd__(self, other):
        if isinstance(other, mh4):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, h4):
            return self + (-1 * other)
        elif isinstance(other, mh4):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, h4):
            return other + (-1 * self)
        elif isinstance(other, mh4):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = other * self.ghdrn1()
            nhdrn_trip = nhdrn1 * self.ghdrn2() * self.ghdrn3()
            return h4(nhdrn_trip, self.ghdrn4())

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        else:
            raise TypeError(f"Unsupported operand type(s) for *")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nhdrn1 = self.ghdrn1() / other
            nhdrn_trip = nhdrn1 * self.ghdrn2() * self.ghdrn3()
            return h4(nhdrn_trip, self.ghdrn4())

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"Unsupported operand type(s) for /")


class mh4:
    def __init__(self, sts_n, *h4s):
        self.sts_n = sts_n
        self.h4s = h4s

    def glngt(self):
        return self.sts_n

    def gOhdrn(self, nhdrn):
        return self.h4s[nhdrn]

    def gAhdrn(self):
        return list(self.h4s)

    def __add__(self, other):
        if isinstance(other, mh4):
            added_sts_n = other.glngt() + self.glngt()
            added_hdrns = other.gAhdrn() + self.gAhdrn()
            return mh4(added_sts_n, *added_hdrns)
        elif isinstance(other, h4):
            nwh4 = []
            appearence = 0
            for i, thrhadrons in enumerate(self.gAhdrn()):
                if (thrhadrons == other) and (appearence == 0):
                    nthdrns = thrhadrons + other
                    nwh4.append(nthdrns)
                    appearence += 1
                else:
                    nwh4.append(thrhadrons)
            if appearence == 0:
                nwlngt = self.glngt() + 1
                nwh4.append(other)
                return mh4(nwlngt, *nwh4)
            else:
                nwlngt = self.glngt()
                return mh4(nwlngt, *nwh4)

    def __radd__(self, other):
        if isinstance(other, h4):
            return self + other
        else:
            raise TypeError(f"Unsupported operand type(s) for +")

    def __sub__(self, other):
        if isinstance(other, mh4):
            return self + (-1 * other)
        elif isinstance(other, h4):
            return self + (-1 * other)

    def __rsub__(self, other):
        if isinstance(other, mh4):
            return other + (-1 * self)
        elif isinstance(other, h4):
            return other + (-1 * self)
        else:
            raise TypeError(f"Unsupported operand type(s) for -")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            nwh4s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = other * tnsor.ghdrn1()
                nhdrn_trip = nhdrn1 * tnsor.ghdrn2() * tnsor.ghdrn3()
                nwh4s.append(h4(nhdrn_trip, tnsor.ghdrn4()))
            return mh4(self.sts_n, *nwh4s)

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        else:
            raise TypeError(f"wrong multiplication with multihadron state")

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            nwh4s = []
            for tnsor in self.gAhdrn():
                nhdrn1 = tnsor.ghdrn1() / other
                nhdrn_trip = nhdrn1 * tnsor.ghdrn2() * tnsor.ghdrn3()
                nwh4s.append(h4(nhdrn_trip, tnsor.ghdrn4()))
            return mh4(self.sts_n, *nwh4s)

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return self / other
        else:
            raise TypeError(f"wrong division with multihadron state")
