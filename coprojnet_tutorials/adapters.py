"""Exact frozen experiment adapters, extracted without project-path imports.
Provenance: Results 3.2 E01/experiment.py, E03/query_models.py;
Results 3.4 E02/e02_training.py. Core mathematics remains in src.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from src.model import CoProjNet,GeneValueTokenizer,TargetGeneAttention,build_coprojnet
from src.losses import CoProjNetLoss
ARMS=("Gene-only","Spatial-only")
class SingleModality(nn.Module):
    def __init__(self, full, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"未知消融 {arm}")
        self.arm = arm
        self.input_dim = full.input_dim if arm == "Gene-only" else 0
        self.coordinate_dim = full.coordinate_dim if arm == "Spatial-only" else 0
        self.target_encoder = full.target_encoder
        self.cross_attention = full.cross_attention
        self.readout = full.readout
        self.target_bias = full.target_bias
        self.register_buffer("adjacency", full.adjacency)
        self.register_buffer("target_features", full.target_features)
        if arm == "Gene-only":
            self.gene_encoder = full.gene_encoder
        else:
            self.coordinate_encoder = full.coordinate_encoder
            self.query_conditioner = full.query_conditioner
            self.target_projection = full.target_projection
            self.spatial_projection = full.spatial_projection
            self.interaction_output = full.interaction_output
            old_input, activation, output = full.gate_network
            # 去掉表达列，保留 Full 原始坐标列的初始参数。
            with torch.random.fork_rng(devices=[]):
                coord_input = nn.Linear(full.coordinate_dim, old_input.out_features)
            with torch.no_grad():
                coord_input.weight.copy_(old_input.weight[:, -full.coordinate_dim:])
                coord_input.bias.copy_(old_input.bias)
            self.gate_network = nn.Sequential(coord_input, activation, output)

    def forward(self, expression, coordinates):
        if (expression.ndim != 2 or coordinates.ndim != 2
                or expression.shape != (len(coordinates), self.input_dim)
                or coordinates.shape[1] != self.coordinate_dim):
            raise ValueError("输入不符合该消融的维度，禁用模态必须为零列")
        targets = self.target_encoder(self.target_features, self.adjacency)
        if self.arm == "Gene-only":
            tokens = self.gene_encoder(expression)
            query = targets[None].expand(len(expression), -1, -1)
        else:
            tokens = self.coordinate_encoder(coordinates)
            hidden = self.query_conditioner[1](self.query_conditioner[0](coordinates))
            shared = self.query_conditioner[2](hidden)
            interaction = self.target_projection(targets)[None] * self.spatial_projection(hidden)[:, None]
            shift = self.interaction_output(interaction)
            gate = 2 * torch.sigmoid(self.gate_network(coordinates[:, None]))
            query = targets[None] + shared[:, None] + gate * shift
        return self.readout(self.cross_attention(query, tokens, tokens)).squeeze(-1) + self.target_bias

class StaticQueryCoProjNet(nn.Module):
    def __init__(self, adjacency, **config):
        super().__init__()
        full = CoProjNet(adjacency, **config)
        self.input_dim, self.coordinate_dim = full.input_dim, full.coordinate_dim
        self.gene_encoder = full.gene_encoder
        self.coordinate_encoder = full.coordinate_encoder
        self.target_encoder = full.target_encoder
        self.cross_attention = full.cross_attention
        self.readout = full.readout
        self.target_bias = full.target_bias
        self.register_buffer("adjacency", full.adjacency)
        self.register_buffer("target_features", full.target_features)
        self._model_configuration = {**full.get_config(), "model_class": "query_models.StaticQueryCoProjNet",
                                     "query_mode": "static"}

    def get_config(self):
        return deepcopy(self._model_configuration)

    def _attention_inputs(self, expression, coordinates):
        CoProjNet._check_inputs(self, expression, coordinates)
        targets = self.target_encoder(self.target_features, self.adjacency)
        query = targets[None].expand(len(expression), -1, -1)
        tokens = torch.cat((self.gene_encoder(expression), self.coordinate_encoder(coordinates)), dim=1)
        return query, tokens, tokens

    forward = CoProjNet.forward

class RNAPath(nn.Module):
    """Explicit RNA-only path built from existing CoProjNet components."""
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.gene_encoder=GeneValueTokenizer(32,64)
            self.attention=TargetGeneAttention(64,2,128,.4)
            self.query=nn.Parameter(torch.empty(1,64));nn.init.normal_(self.query,std=.02)
            self.readout=nn.Linear(64,1,bias=False)
            self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,expression):
        tokens=self.gene_encoder(expression)
        q=self.query[None].expand(len(expression),-1,-1)
        representation=self.attention(q,tokens,tokens)
        return self.readout(representation).squeeze(-1)+self.bias

class JointPath(nn.Module):
    def __init__(self,seed,adjacency):
        super().__init__()
        self.rna=RNAPath(seed)
        self.aux=build_coprojnet(adjacency,seed=seed+9000,input_dim=32,coordinate_dim=3,num_targets=len(adjacency),
            hidden_dim=64,num_heads=2,ffn_dim=128,dropout=.4,query_hidden_dim=32,interaction_rank=8,gate_hidden_dim=16,
            spatial_wavelength=4.,spatial_hidden_dim=41,spatial_dropout=.4)
        self.aux.gene_encoder=self.rna.gene_encoder
        self.aux.cross_attention=self.rna.attention
    def target_logits(self,expression):return self.rna(expression)
    def auxiliary_logits(self,expression,coordinates):return self.aux(expression,coordinates)

def masked_auxiliary_loss(logits,labels,mask):
    if bool(mask.all()):return CoProjNetLoss(gamma_neg=2.,ranking_weight=.05)(logits,labels)
    mask=mask.bool();safe=torch.where(mask,labels,torch.zeros_like(labels))
    if not bool(mask.any()):return logits.sum()*0
    term=safe*F.softplus(-logits)+(1-safe)*torch.sigmoid(logits).pow(2.)*F.softplus(logits)
    asl=term.masked_select(mask).mean()
    positives=mask&safe.bool();negatives=mask&~safe.bool()
    pairs=positives[:,:,None]&negatives[:,None,:]
    ranking=F.softplus(logits[:,None,:]-logits[:,:,None]).masked_fill(~pairs,0.).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
    return asl+.05*ranking.mean()