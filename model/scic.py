import torch
import torch.nn as nn
import torch.nn.functional as F
from .clip import clip

def weights_init_kaiming(m):
    if m.__class__.__name__.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif m.__class__.__name__.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

class ConsistentMemory(nn.Module):
    def __init__(self, num_classes, feat_dim=512, momentum=0.99):
        super().__init__()
        self.momentum = momentum
        self.register_buffer('memory', torch.empty(num_classes, feat_dim))

    def forward(self, labels):
        return self.memory[labels]

    def set_momentum(self, m):
        self.momentum = m

    @torch.no_grad()
    def initialise(self, anchor):
        if anchor.dim() == 1:
            anchor = anchor.unsqueeze(0).expand(self.memory.shape[0], -1)
        self.memory.copy_(F.normalize(anchor, dim=-1))

    @torch.no_grad()
    def update(self, z, labels):
        for c in labels.unique():
            mask = (labels == c)
            z_c = F.normalize(z[mask].mean(dim=0), dim=0)
            if torch.all(self.memory[c] == 0):
                self.memory[c] = z_c
            else:
                self.memory[c] = F.normalize(
                    self.momentum * self.memory[c] + (1.0 - self.momentum) * z_c,
                    dim=0)

# ---------------------------------------------------------------------------
#  Cross-View Consistent Predictor (CCP)
# ---------------------------------------------------------------------------

class ConsistentPredictor(nn.Module):
    def __init__(self, feat_dim=512):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return x + self.mlp(self.norm(x))

# ---------------------------------------------------------------------------
#  Identity Rectifier (IR)
# ---------------------------------------------------------------------------

class IdentityRectifier(nn.Module):
    def __init__(self, feat_dim=512):
        super().__init__()
        r = 2  # number of basis matrices
        self.align_mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4), nn.ReLU(),
            nn.Linear(feat_dim // 4, r),
        )
        basis_init = torch.zeros(r, feat_dim, feat_dim)
        for k in range(r):
            nn.init.orthogonal_(basis_init[k])
        self.basis = nn.Parameter(basis_init)

        self.refine = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4), nn.ReLU(),
            nn.Linear(feat_dim // 4, feat_dim // 4), nn.ReLU(),
            nn.Linear(feat_dim // 4, feat_dim),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('alpha', torch.tensor(0.5))

    def forward(self, v, z):
        v = F.normalize(v, dim=-1)

        # --- Alignment Module ---
        coeffs = torch.tanh(self.align_mlp(z))
        v_align = torch.einsum('br,rxy,by->bx', coeffs, self.basis, v)

        # --- Refinement Module ---
        e = z - v_align
        delta = self.refine(e)

        v_cal = self.alpha * (v_align + delta) + (1.0 - self.alpha) * v
        return v_cal, {
            'align_norm': coeffs.norm(dim=-1).mean(),
            'delta_norm': delta.norm(dim=-1).mean(),
        }

# ---------------------------------------------------------------------------
#  Text encoder — used once for Consistent Memory initialisation
# ---------------------------------------------------------------------------

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, token_emb, tokenized):
        x = token_emb + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized.argmax(dim=-1)] @ self.text_projection
        return x

# ---------------------------------------------------------------------------
#  SCIC — full model
# ---------------------------------------------------------------------------

class SCIC(nn.Module):
    def __init__(self, num_classes, cfg):
        super().__init__()
        self.num_classes = num_classes
        self.neck_feat = cfg.TEST.NECK_FEAT

        # ---- CLIP ViT-B/16 backbone ----
        h = int((cfg.INPUT.SIZE_TRAIN[0] - 16) // cfg.MODEL.STRIDE_SIZE[0] + 1)
        w = int((cfg.INPUT.SIZE_TRAIN[1] - 16) // cfg.MODEL.STRIDE_SIZE[1] + 1)
        clip_model = load_clip_to_cpu('ViT-B-16', h, w, cfg.MODEL.STRIDE_SIZE[0])
        clip_model.to("cuda")
        self.backbone = clip_model.visual
        self.token_embedding = clip_model.token_embedding
        self._text_encoder = TextEncoder(clip_model)

        # ---- SCIC modules ----
        self.consistent_memory = ConsistentMemory(num_classes, feat_dim=512,
                                                  momentum=0.99)
        self.consistent_predictor = ConsistentPredictor(feat_dim=512)
        self.rectifier = IdentityRectifier(feat_dim=512)
        self.bottleneck = nn.BatchNorm1d(512)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

    @torch.no_grad()
    def initialise_anchors(self):
        tokenized = clip.tokenize(["a photo of a person"]).cuda()
        tok = self.token_embedding(tokenized).type(self._text_encoder.dtype)
        anchor = self._text_encoder(tok, tokenized)
        self.consistent_memory.initialise(anchor.squeeze(0))

    def forward(self, x):
        """Return the CLS token from the CLIP visual backbone (feature v)."""
        tokens = self.backbone.forward_tokens(x)
        return (self.backbone.ln_post(tokens) @ self.backbone.proj)[:, 0]

    def inference(self, x):
        """Full SCIC inference: v → z = CCP(v) → v' = Rectifier(v, z)."""
        v = self.forward(x)
        z = F.normalize(self.consistent_predictor(
            F.normalize(v, dim=-1)), dim=1)
        v_cal, _ = self.rectifier(v, z)
        return self.bottleneck(v_cal) if self.neck_feat == 'after' else v_cal

    def free_text_encoder(self):
        del self._text_encoder
        del self.token_embedding
        torch.cuda.empty_cache()
        self._text_encoder = None
        self.token_embedding = None

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        new_state = {}
        for k, v in param_dict.items():
            k_clean = k.replace('module.', '')
            if k_clean not in self.state_dict():
                raise KeyError(
                    f'Unexpected key "{k}" not in model state_dict.')
            new_state[k_clean] = v
        self.load_state_dict(new_state, strict=True)
        print(f'Loaded pretrained model from {trained_path}')

def make_model(cfg, num_class):
    return SCIC(num_class, cfg)

def load_clip_to_cpu(backbone_name, h, w, stride):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    return clip.build_model(state_dict or model.state_dict(), h, w, stride)
