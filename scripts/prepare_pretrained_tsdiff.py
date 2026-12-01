"""Rebuild the existing TSDiff splits with pretrained RitS graph conventions."""
import json
from pathlib import Path
import torch
from rdkit import Chem
from torch_geometric.data import InMemoryDataset
from torch_geometric.data.separate import separate
from megalodon.data.ts_stereo_graph import endpoint


def main():
    out=Path('data/tsdiff_pretrained_stereo/processed');out.mkdir(parents=True,exist_ok=True)
    reports={};seen=set()
    for split in ['train','val','test']:
        data,slices=torch.load(f'data/ts1x/processed/{split}_h.pt',weights_only=False)
        graphs=[];ids=[];stereo_count=0;changed=0;charge_mismatches=[]
        for idx,reverse in enumerate(data.augmented):
            if reverse:continue
            g=separate(data.__class__,data,idx,slices,decrement=False)
            rid=int(g.rxn_index);assert rid not in seen;seen.add(rid);ids.append(rid)
            r,rb=endpoint(g.id.split('>>')[0]);p,pb=endpoint(g.id.split('>>')[1])
            numbers=torch.tensor([a.GetAtomicNum() for a in r.GetAtoms()],dtype=torch.uint8)
            assert torch.equal(numbers,g.numbers)
            assert [a.GetAtomicNum() for a in p.GetAtoms()]==numbers.tolist()
            # Preserve the source benchmark's molecular charge, as in main RitS.
            assert g.charges.unique().numel()==1
            charge=int(g.charges[0])
            endpoint_charges=[Chem.GetFormalCharge(r),Chem.GetFormalCharge(p)]
            if endpoint_charges != [charge,charge]:
                charge_mismatches.append({'reaction_id':rid,'smiles_charges':endpoint_charges,'dataset_charge':charge})
            assert -4<=charge<=4
            ei=(rb+pb).nonzero().T.contiguous();ea=torch.stack([rb,pb],dim=-1)[ei[0],ei[1]]
            changed+=int(not(torch.equal(ei,g.edge_index) and torch.equal(ea,g.edge_attr)))
            stereo_count+=int((ea>=5).any())
            g.edge_index=ei;g.edge_attr=ea
            g.charges=torch.full_like(numbers,charge,dtype=torch.int8)
            # Endpoints are unavailable in this corpus; do not pass TS copies as endpoints.
            g.r_coord=torch.zeros_like(g.ts_coord);g.p_coord=torch.zeros_like(g.ts_coord)
            graphs.append(g)
        torch.save(InMemoryDataset.collate(graphs),out/f'{split}_h.pt')
        reports[split]={'reactions':len(graphs),'reaction_ids':ids,'with_stereo_edges':stereo_count,'changed_graphs':changed,'source_charge_disagreements':charge_mismatches}
        print(split,len(graphs),'stereo',stereo_count,'changed',changed,flush=True)
    (out/'preprocessing.json').write_text(json.dumps({'encoding':'legacy_compatible','source':'mapped reaction SMILES; no target coordinates used for edges','charge':'total molecular charge repeated per atom, matching main RitS','splits':reports},indent=2)+'\n')

if __name__=='__main__':main()
