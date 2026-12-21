"""Model registry: get_model(name, opts_string) -> nn.Module returning dict(out, deep, [edge, gate, branch, feat])."""
from .baselines import FPNBranch, PolypPVTType, PraNetType, SMPModel
from .common import frozen_prefixes
from .proposed import FBD, UGF

MODELS = {
    'unet_r34': lambda o: SMPModel('unet', 'resnet34'),
    'unetpp_r34': lambda o: SMPModel('unetpp', 'resnet34'),
    'dlv3p_r50': lambda o: SMPModel('dlv3p', 'tu-resnet50'),
    'segformer_b2': lambda o: SMPModel('segformer', 'mit_b2'),
    'pranet_r2n': lambda o: PraNetType(),
    'polyppvt_b2': lambda o: PolypPVTType(),
    'pvt_fpn': lambda o: FPNBranch('pvt'),
    'r2n_fpn': lambda o: FPNBranch('r2n'),
    'fbd': lambda o: FBD(backbone=o.get('backbone', 'dinov3_sp'), stem=o.get('stem', 1),
                         boundary=o.get('boundary', 1), tune=o.get('tune', 0)),
    'ugf': lambda o: UGF(local=o.get('local', 'pvt'), backbone=o.get('backbone', 'dinov3_sp'), stem=o.get('stem', 1),
                         boundary=o.get('boundary', 1), tune=o.get('tune', 0), gate=o.get('gate', 'unc')),
}
ALLOWED_OPTS = {'fbd': {'backbone', 'stem', 'boundary', 'tune'},
                'ugf': {'local', 'backbone', 'stem', 'boundary', 'tune', 'gate'}}


def parse_opts(s):
    out = {}
    for kv in filter(None, (s or '').split(',')):
        k, v = kv.split('=')
        out[k.strip()] = int(v) if v.strip().lstrip('-').isdigit() else v.strip()
    return out


def get_model(name, opts=''):
    if name not in MODELS:
        raise ValueError(f'unknown model {name}; choose from {sorted(MODELS)}')
    o = parse_opts(opts)
    bad = set(o) - ALLOWED_OPTS.get(name, set())
    if bad:
        raise ValueError(f'model {name} does not take options {sorted(bad)}')
    return MODELS[name](o)
