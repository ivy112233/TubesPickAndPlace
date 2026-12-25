"""ACT at z=0 with the same 2-D coordinate projection at two alternative sites."""
import torch
from torch import nn


class GoalAttentionACT(nn.Module):
    def __init__(self, act, site):
        super().__init__()
        if site not in ("control", "encoder", "query"):
            raise ValueError("Unknown goal injection site")
        self.model = act.model
        self.site = site
        if not self.model.transformer.decoder.return_intermediate:
            raise ValueError("Expected the original ACT first-layer readout")
        dim = self.model.query_embed.embedding_dim
        self.goal = nn.Linear(2, dim) if site != "control" else None
        if self.goal is not None:
            nn.init.normal_(self.goal.weight, std=.02)
            nn.init.zeros_(self.goal.bias)

    def images_to_maps(self, images):
        x = images
        mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
        std = x.new_tensor([.229,.224,.225])[None,:,None,None]
        # Preserve the original per-camera batch shape and convolution rounding.
        return torch.stack([self.model.backbones[0](view)[0][0]
                            for view in ((x-mean)/std).unbind(1)],dim=1)

    def forward(self, state, images):
        return self.decode(state,self.images_to_maps(images))

    def decode(self, state, maps):
        if state.shape != (len(maps),7 if self.goal is None else 9):
            raise ValueError("Expected qpos with normalized goal UV for goal-conditioned ACT")
        if maps.shape[1:] != (2,512,4,5):
            raise ValueError("Expected both ACT backbone grids")
        m = self.model
        n = len(state)
        features = maps.float()
        pos = m.backbones[0][1](features[:,0])
        pos = torch.cat((pos,pos),-1).flatten(2).permute(2,0,1).expand(-1,n,-1)
        src = torch.cat([m.input_proj(grid) for grid in features.unbind(1)],-1)
        z = m.latent_out_proj(state.new_zeros(n,m.latent_dim))
        q = m.input_proj_robot_state(state[:,:7])
        src = torch.cat((torch.stack((z,q)),src.flatten(2).permute(2,0,1)))
        pos = torch.cat((m.additional_pos_embed.weight[:,None].expand(-1,n,-1),pos))
        queries = m.query_embed.weight[:,None].expand(-1,n,-1)
        if self.goal is not None:
            embedding = self.goal(state[:,7:])[None]
            if self.site == "encoder":
                src = torch.cat((src,embedding))
                pos = torch.cat((pos,torch.zeros_like(embedding)))
            else:
                queries = queries+embedding
        memory = m.transformer.encoder(src,pos=pos)
        decoder = m.transformer.decoder
        # The original policy reads hs[0]. Later decoder layers do not feed this output.
        first = decoder.layers[0](torch.zeros_like(queries),memory,pos=pos,query_pos=queries)
        return m.action_head(decoder.norm(first).transpose(0,1))
