"""Shared graph construction for pretrained RitS fine-tuning and inference."""
import torch
from rdkit import Chem
from torch_geometric.data import Data
from megalodon.data.stereo import add_stereo_bonds


def endpoint(smiles, encoding='legacy_compatible'):
    params=Chem.SmilesParserParams();params.removeHs=False
    mol=Chem.MolFromSmiles(smiles,params)
    if mol is None:raise ValueError('Invalid endpoint SMILES')
    maps=[a.GetAtomMapNum() for a in mol.GetAtoms()]
    if len(set(maps))!=len(maps) or min(maps,default=0)<=0:
        raise ValueError('Every explicit atom must have a unique positive map number')
    mol=Chem.RenumberAtoms(mol,sorted(range(len(maps)),key=maps.__getitem__))
    Chem.Kekulize(mol,clearAromaticFlags=True)
    n=mol.GetNumAtoms();matrix=torch.zeros((n,n),dtype=torch.uint8)
    types={Chem.BondType.SINGLE:1,Chem.BondType.DOUBLE:2,Chem.BondType.TRIPLE:3}
    for bond in mol.GetBonds():
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        matrix[i,j]=matrix[j,i]=types[bond.GetBondType()]
    edges,attrs=add_stereo_bonds(mol,(7,8),{Chem.BondStereo.STEREOE:5,Chem.BondStereo.STEREOZ:6},
        from_3D=False,encoding=encoding)
    if edges is not None:
        for (i,j),value in zip(edges.T.tolist(),attrs.tolist()):
            if matrix[i,j]==0:matrix[i,j]=value
    return mol,matrix


def reaction_graph(reaction_smiles, charge=None, encoding='legacy_compatible'):
    """Encode explicit-H mapped reaction input; coordinates start at zero.

    Supply total molecular charge when the source charge is authoritative.
    Otherwise both parsed endpoints must agree on charge.
    """
    r,p=reaction_smiles.split('>>');rm,rb=endpoint(r,encoding);pm,pb=endpoint(p,encoding)
    identity=lambda m:[(a.GetAtomMapNum(),a.GetAtomicNum()) for a in m.GetAtoms()]
    if identity(rm)!=identity(pm):raise ValueError('Endpoint mapped atoms differ')
    if charge is None:
        charge=Chem.GetFormalCharge(rm)
        if charge!=Chem.GetFormalCharge(pm):raise ValueError('Endpoint charges differ; provide source total charge')
    if not -4<=charge<=4:raise ValueError('Pretrained charge classes require -4 through +4')
    n=rm.GetNumAtoms();ei=(rb+pb).nonzero().T.contiguous()
    return Data(numbers=torch.tensor([a.GetAtomicNum() for a in rm.GetAtoms()],dtype=torch.uint8),
        charges=torch.full((n,),charge,dtype=torch.int8),edge_index=ei,
        edge_attr=torch.stack([rb,pb],dim=-1)[ei[0],ei[1]],
        ts_coord=torch.zeros(n,3),r_coord=torch.zeros(n,3),p_coord=torch.zeros(n,3),
        id=reaction_smiles,num_nodes=n)
