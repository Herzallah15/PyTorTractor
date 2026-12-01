"""Example batch job: the correlation matrix of five operators on a range of configurations.

Usage (on a cluster)::

    python CT.py <cnf>

evaluates the matrix for the configurations ``cnfigs[cnf: cnf + 5]``, all source times and
all sink times, and writes it to ``Results/{cnf}_{cnf+5}_2P_2P.hdf5`` with one dataset per
matrix element and source time (``{config}/srcTime{t0}/{sink operator}_{source operator}``,
one value per sink time).

For every configuration and source time the perambulators and mode doublets of a block of
``sink_block`` sink times are read once, and every matrix element is evaluated for the
whole block in one call (``PyCorrTorch(SinkTime=[...])``).  The operators are built once;
the mode doublets that are read are exactly those the operators need.

The K Kbar operator (``O4``) has strange-quark lines: set ``strange_perambulator_path``.
"""

import os

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import sys  # noqa: E402
import time  # noqa: E402

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pytortractor import (  # noqa: E402
    Hadron,
    PyCorrTorch,
    PyTor_MDoublet,
    PyTor_Perambulator,
    TwoHadron,
    get_best_device,
)

'''
Run to obtain the correlation matrix for the following set:
## $rho$ frame $P = [0, 0, 0]$ $T_{1u,1}^+$

- {rho P=[0, 0, 0] T1up_1 SS_0} = O1_1
- {rho P=[0, 0, 0] T1up_1 SS_1} = O1_2
- {isotriplet_pion_pion T1up_1 P=[0, 0, 0] S=0_+00_A2m_-00_A2m_0 A2m SS_1 A2m SS_1} = O2_1
- {isotriplet_pion_pion T1up_1 P=[0, 0, 0] S=0_+0+_A2m_-0-_A2m_0 A2m SS_0 A2m SS_0} = O2_2
- {isotriplet_kaon_kaonC T1up_1 P=[0, 0, 0] S=0_+00_A2_-00_A2_0 A2 SS_1 A2 SS_1} = O3

This results in:


{O1_1} {O1_1}
{O1_1} {O1_1}
{O1_1} {O2_1}
{O1_1} {O2_2}
{O1_1} {O3}

###

{O1_1} {O1_1}
{O1_1} {O1_1}
{O1_1} {O2_1}
{O1_1} {O2_2}
{O1_1} {O3}


###

{O2_1} {O1_1}
{O2_1} {O1_1}
{O2_1} {O2_1}
{O2_1} {O2_2}
{O2_1} {O3}


###

{O2_2} {O1_1}
{O2_2} {O1_1}
{O2_2} {O2_1}
{O2_2} {O2_2}
{O2_2} {O3}



###

{O3} {O1_1}
{O3} {O1_1}
{O3} {O2_1}
{O3} {O2_2}
{O3} {O3}


# Generating all Wick's Diagrams:
Cor_List = [Pion(1), twoHO(rep=(1,1), I=1, I3=1, A=Pion, B=Pion), twoHO(rep=(1/2,1/2), I=1, I3=1, A=Kaon, B=KaonC)]
for i, sink_op in enumerate(Cor_List):
    for j, source_op in enumerate(Cor_List):
        O1_ontime = OpTimeSlice(1, sink_op)
        O2_ontime = OpTimeSlice(0, bar(source_op))
        Correlator = O1_ontime * O2_ontime
        Result = Correlator.Laudtracto()
        wick_path = f'HerzDiagrams/{i}_{j}.hdf5'
        writeresults(Result, O1_ontime, O2_ontime, path = wick_path)

'''

complex128 = True
device = get_best_device(use_gpu=True, cplx128=complex128, verbose=True)

cnfigs = list(range(4, 185, 10))
source_times = range(127)
sink_times = list(range(127))
# sink times whose perambulators and modes are read and contracted together; the memory
# needed grows linearly with it (three perambulators and the sink modes per sink time)
sink_block = 32

triplets_path = lambda config: f'../from_elysium/mode_triplets_{config}.hdf5'
doublet_path = lambda config: f'/capstor/scratch/cscs/msalg/converted_doublets/X252/mode_doublets_{config}.hdf5'
perambulator_path = lambda config: f'/capstor/scratch/cscs/msalg/converted_perambs/X252/light_quark_perambulator_quda_{config}.hdf5'
# strange-quark perambulators, needed by the K Kbar operator; set this before running, e.g.
# strange_perambulator_path = lambda config: f'.../strange_quark_perambulator_quda_{config}.hdf5'
strange_perambulator_path = None
b_path = 'Hadron_Info/baryon_operators.h5'
m_path = 'Hadron_Info/meson_operators.h5'
bOp = 'baryon_operators'
mOp = 'meson_operators'
twomOp = 'Hadron_Info/meson_meson_operators.h5'








pIon = lambda position, momentum, group, dis: Hadron(File_Info_Path = m_path, Hadron_Type = mOp, Hadron_Position = position, Flavor = 'isovector_du',
                                                     Momentum = momentum, LGIrrep = group, Displacement = dis)

kAon = lambda position, momentum, group, dis: Hadron(File_Info_Path = m_path, Hadron_Type = mOp, Hadron_Position = position, Flavor = 'kaon_su',
                                                     Momentum = momentum, LGIrrep = group, Displacement = dis)

kAonC = lambda position, momentum, group, dis: Hadron(File_Info_Path = m_path, Hadron_Type = mOp, Hadron_Position = position, Flavor = 'antikaon_ds',
                                                     Momentum = momentum, LGIrrep = group, Displacement = dis)


#{rho P=[0, 0, 0] T1up_1 SS_0} = O1_1
O1_1 = lambda position: pIon(position, (0,0,0), 'T1up_1', 'SS_0')

#{rho P=[0, 0, 0] T1up_1 SS_1} = O1_1
O1_2 = lambda position: pIon(position, (0,0,0), 'T1up_1', 'SS_1')


#{isotriplet_pion_pion T1up_1 P=[0, 0, 0] S=0_+00_A2m_ -00_A2m_0 A2m SS_1 A2m SS_1} = O2_1
O2_1 = lambda position1, position2: TwoHadron(File_Info_Path = twomOp, Total_Momentum = (0,0,0), LGIrrep = 'T1up_1',
               Hadron1 = pIon(position1, (1, 0, 0), 'A2m', 'SS_1'),
               Hadron2 = pIon(position2, (-1, 0, 0), 'A2m', 'SS_1'), OpNum = 0, strangeness = 0)

#{isotriplet_pion_pion T1up_1 P=[0, 0, 0] S=0_+0+_A2m_-0-_A2m_0 A2m SS_0 A2m SS_0} = O2_2
O2_2 = lambda position1, position2: TwoHadron(File_Info_Path = twomOp, Total_Momentum = (0,0,0), LGIrrep = 'T1up_1',
               Hadron1 = pIon(position1, (1, 0, 1), 'A2m', 'SS_0'),
               Hadron2 = pIon(position2, (-1, 0, -1), 'A2m', 'SS_0'), OpNum = 0, strangeness = 0)
#{isotriplet_kaon_kaonC T1up_1 P=[0, 0, 0] S=0_+00_A2_-00_A2_0 A2 SS_1 A2 SS_1}
O4 = lambda position1, position2: TwoHadron(File_Info_Path = twomOp, Total_Momentum = (0,0,0), LGIrrep = 'T1up_1',
               Hadron1 = kAon(position1, (1, 0, 0), 'A2', 'SS_1'),
               Hadron2 = kAonC(position2, (-1, 0, 0), 'A2', 'SS_1'), OpNum = 0, strangeness = 0, isospin = 1)

all_in_one = [O1_1, O1_2, O2_1, O2_2, O4]

way = {0: 'rho_SS_0',
      1: 'rho_SS_1',
      2: 'isotriplet_pion_pion_T1up_1_SS=0_+00_A2m_-00_A2m_0_A2m SS_1 A2m SS_1',
      3: 'isotriplet_pion_pion_T1up_1_S=0_+0+_A2m_-0-_A2m_0_A2m_SS_0_A2m_SS_0',
      4: 'isotriplet_kaon_kaonC_T1up_1_S=0_+00_A2_-00_A2_0_A2_SS_1_A2_SS_1'}
wickM = {0: 0, 1: 0,
         2: 1, 3:1,
         4: 2}
def mode_doublet_names(operators):
    """Names ``px.._py.._pz.._ddir..`` (without the time slice) of all mode doublets that the
    operators need: those of every elemental term of every single-hadron operator."""
    names = set()
    for operator in operators:
        if isinstance(operator, Hadron):
            hadrons = [operator]
        else:
            hadrons = [hadron for term in operator.getallCombi().values() for hadron in term["Hadrons"]]
        for hadron in hadrons:
            position = hadron.getHadron_Position()
            for term in hadron.getInfo():
                names.add(term[position]["MomDis"]["MD"])
    return names


def has_strange_quarks(wick_path):
    """Whether the Wick diagrams of a file contain strange-quark lines (flavour code 8)."""
    with h5py.File(wick_path, "r") as f:
        results = f["Results"]
        return any((results[f"Diagram_{i}"]["Topology"][:, 2] == 8).any()
                   for i in range(results.attrs["number_of_diagrams"]))


def perambulator_groups(srctime, block):
    """Perambulators between the source time and the sink times of ``block`` (both
    directions) and on each of these time slices."""
    groups = {f'srcTime{srctime}_snkTime{srctime}'}
    for snktime in block:
        groups |= {f'srcTime{snktime}_snkTime{srctime}', f'srcTime{srctime}_snkTime{snktime}',
                   f'srcTime{snktime}_snkTime{snktime}'}
    return sorted(groups)


def mode_groups(srctime, block, sink_names, source_names):
    """Mode doublets of the source operators on the source time and of the sink operators on
    the sink times of ``block``."""
    groups = {f'{name}_t{srctime}' for name in source_names}
    for snktime in block:
        groups |= {f'{name}_t{snktime}' for name in sink_names}
    return sorted(groups)


def load_perambulators(path, config, srctime, block):
    return PyTor_Perambulator(Path_Perambulator=path(config), Device=device,
                              Selected_Groups=perambulator_groups(srctime, block),
                              Double_Reading=False, cplx128=complex128)


def build_operators():
    """The operators of the matrix on the sink and on the source."""
    sinks = [op((1, 0)) if i <= 1 else op((1, 0), (1, 1)) for i, op in enumerate(all_in_one)]
    sources = [op((0, 0)) if i <= 1 else op((0, 0), (0, 1)) for i, op in enumerate(all_in_one)]
    return sinks, sources


def correlation_matrix(config, srctime, sinks, sources, sink_names, source_names):
    """``{(i_sink, i_source): values for all sink_times}`` for one configuration and source time."""
    res = {(i, j): [] for i in range(len(sinks)) for j in range(len(sources))}
    for start in range(0, len(sink_times), sink_block):
        block = sink_times[start: start + sink_block]
        perambulator = {'Light': load_perambulators(perambulator_path, config, srctime, block),
                        'Strange': (None if strange_perambulator_path is None else
                                    load_perambulators(strange_perambulator_path, config, srctime, block)),
                        'Charm': None}
        modeDoublet = PyTor_MDoublet(Path_ModeDoublet=doublet_path(config), Device=device,
                                     Selected_Groups=mode_groups(srctime, block, sink_names, source_names),
                                     cplx128=complex128)
        for (i_sink, i_source) in res:
            wick_path = f'HerzDiagrams/{wickM[i_sink]}_{wickM[i_source]}.hdf5'
            correlator = PyCorrTorch(SinkTime=block, SourceTime=srctime, Hadrons=[sinks[i_sink], sources[i_source]],
                                     Path_Wicktract=wick_path)
            res[(i_sink, i_source)].append(correlator.TorchTractor(All_Perambulators=perambulator,
                                                                   ModeDoublets=modeDoublet))
        del perambulator, modeDoublet
    return {key: np.concatenate(values) for key, values in res.items()}


def main(cnf):
    start = time.time()
    sinks, sources = build_operators()
    wick_files = sorted({f'HerzDiagrams/{wickM[i]}_{wickM[j]}.hdf5' for i in way for j in way})
    if strange_perambulator_path is None and any(has_strange_quarks(path) for path in wick_files):
        raise ValueError('Some Wick diagrams (K Kbar operator) contain strange-quark lines: '
                         'set strange_perambulator_path at the top of CT.py')
    sink_names, source_names = mode_doublet_names(sinks), mode_doublet_names(sources)
    saving_path = f'{cnf}_{cnf+5}_2P_2P'
    with h5py.File(f'Results/{saving_path}.hdf5', 'w') as f:
        for config in cnfigs[cnf: cnf + 5]:
            for srctime in source_times:
                matrix = correlation_matrix(config, srctime, sinks, sources, sink_names, source_names)
                grp = f.create_group(f'{config}/srcTime{srctime}')
                for (i, j), data in matrix.items():
                    grp.create_dataset(f'{way[i]}_{way[j]}', data=data)
    print('Task Done')
    print('___________________')
    print('It took ', time.time() - start, 'seconds')


if __name__ == "__main__":
    print('Torch installed:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    print('GPU count:', torch.cuda.device_count())
    # Get config from command line argument
    if len(sys.argv) > 1:
        main(int(sys.argv[1]))
    else:
        raise ValueError('You need to provide the configuer number')
