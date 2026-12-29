"""Import reference data from LAMMPS in real units."""

from numbers import Integral

import numpy as np
import pandas as pd

from openabc.lib import _kcal_to_kj


def _atom_index(atom_ids):
    index = {}
    for i, tag in enumerate(atom_ids):
        if isinstance(tag, bool) or not isinstance(tag, Integral) or tag <= 0 or tag in index:
            raise ValueError('Expected unique positive integer LAMMPS atom IDs in OpenMM order')
        index[tag] = i
    if not index:
        raise ValueError('Empty atom ID mapping')
    return index


def _bond_graph(n_atoms, bonds):
    graph = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        if i == j or any(isinstance(k, bool) or not isinstance(k, Integral)
                         or not 0 <= k < n_atoms for k in (i, j)):
            raise ValueError('Bonds must join distinct zero-based OpenMM particle indices')
        graph[i].append(j)
        graph[j].append(i)
    return graph


def _make_whole(xyz, lengths, graph):
    # Each connected component retains the image of its first particle.
    seen = set()
    for root, neighbors in enumerate(graph):
        if not neighbors or root in seen:
            continue
        stack = [root]
        seen.add(root)
        while stack:
            i = stack.pop()
            for j in graph[i]:
                delta = xyz[j] - xyz[i]
                shift = np.rint(delta / lengths)
                if np.any(np.abs(delta - shift * lengths) >= lengths / 2):
                    raise ValueError('Ambiguous bond spanning half a box')
                if j in seen:
                    if np.any(shift):
                        raise ValueError('Inconsistent periodic images around a bond cycle')
                    continue
                xyz[j] -= shift * lengths
                seen.add(j)
                stack.append(j)


def read_lammps_dump(path, atom_ids, bonds=()):
    """Yield (step, positions_nm, box_vectors_nm) for orthogonal periodic text dumps.

    atom_ids lists LAMMPS IDs in OpenMM particle order. Read unscaled x/y/z
    or xu/yu/zu in Angstrom without rounding or shifting the box origin.
    Optional bonds are zero-based OpenMM index pairs for making solutes
    whole. Each bond must span less than half the box along each axis.
    """
    index = _atom_index(atom_ids)
    graph = _bond_graph(len(index), bonds)
    with open(path) as stream:
        for line in stream:
            if line.strip() != 'ITEM: TIMESTEP':
                raise ValueError('Expected ITEM: TIMESTEP')
            step = int(stream.readline())
            if stream.readline().strip() != 'ITEM: NUMBER OF ATOMS' or int(stream.readline()) != len(index):
                raise ValueError(f'Atom count mismatch at step {step}')
            if stream.readline().split() != 'ITEM: BOX BOUNDS pp pp pp'.split():
                raise ValueError('Expected an orthogonal, fully periodic box')
            bounds = np.array([stream.readline().split() for _ in range(3)], dtype=np.float64)
            if bounds.shape != (3, 2):
                raise ValueError('Expected three pairs of box bounds')
            lengths = (bounds[:, 1] - bounds[:, 0]) / 10
            if not np.all(np.isfinite(lengths) & (lengths > 0)):
                raise ValueError('Invalid box lengths')
            header = stream.readline().split()
            columns = header[2:]
            if (header[:2] != ['ITEM:', 'ATOMS'] or 'id' not in columns
                    or len(set(columns)) != len(columns)):
                raise ValueError('Expected unique atom columns including id')
            names = ('x', 'y', 'z') if 'x' in columns else ('xu', 'yu', 'zu')
            axes = [columns.index(name) for name in names]
            tag_column = columns.index('id')
            xyz = np.empty((len(index), 3), dtype=np.float64)
            remaining = index.copy()
            for _ in index:
                fields = stream.readline().split()
                if len(fields) != len(columns):
                    raise ValueError(f'Incomplete atom record at step {step}')
                tag = int(fields[tag_column])
                if tag not in remaining:
                    raise ValueError(f'Unexpected or repeated atom ID {tag} at step {step}')
                xyz[remaining.pop(tag)] = [fields[k] for k in axes]
            if not np.isfinite(xyz).all():
                raise ValueError(f'Nonfinite position at step {step}')
            xyz /= 10
            _make_whole(xyz, lengths, graph)
            yield step, xyz, np.diag(lengths)


def read_lammps_native_pairs(path, atom_ids):
    """Read shifted USER-SMOG 'ca' contacts for native_pair_gaussian_term.

    Rows contain id1 id2 ca epsilon mu sigma a cutoff in LAMMPS real units.
    atom_ids gives the LAMMPS IDs in local CA order. Return zero-based pairs
    in file order with parameters in kJ/mol, nm and kJ/mol nm^12.
    """
    index = _atom_index(atom_ids)
    contacts = []
    seen = set()
    with open(path) as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.partition('#')[0].split()
            if not fields:
                continue
            where = f'{path}:{line_number}'
            if len(fields) != 8 or fields[2] != 'ca':
                raise ValueError(f'{where} expected id1 id2 ca epsilon mu sigma a cutoff')
            try:
                pair = tuple(sorted(index[int(tag)] for tag in fields[:2]))
                epsilon, mu, sigma, a, cutoff = map(float, fields[3:])
            except (KeyError, ValueError) as exc:
                raise ValueError(f'{where} unknown CA ID or malformed parameter') from exc
            if pair[0] == pair[1] or pair in seen:
                raise ValueError(f'{where} self-pair or duplicate contact')
            seen.add(pair)
            if (not np.isfinite([epsilon, mu, sigma, a, cutoff]).all()
                    or min(epsilon, mu, sigma) <= 0 or a < 0):
                raise ValueError(f'{where} invalid native pair parameters')
            if not np.isclose(cutoff, mu + 6 * sigma, rtol=1e-10, atol=1e-10):
                raise ValueError(f'{where} shifted cutoff must equal mu + 6*sigma')
            # USER-SMOG multiplies BOTH attraction and repulsion by epsilon.
            energy = epsilon * _kcal_to_kj
            alpha = energy * a / 1e12
            if not np.isfinite(alpha):
                raise ValueError(f'{where} native pair coefficient overflow')
            contacts.append((*pair, energy, mu / 10, sigma / 10, alpha))
    if not contacts:
        raise ValueError(f'{path} contains no ca contacts')
    return pd.DataFrame(contacts, columns=['a1', 'a2', 'epsilon_G', 'mu', 'sigma_G', 'alpha_G'])
