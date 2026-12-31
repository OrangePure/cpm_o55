from pathlib import Path
import yaml
import torch
from sglang_omni.models.minicpm_o.components.token2wav.conformer import UpsampleConformerEncoderV2
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import CausalConditionalCFM, CausalMaskedDiffWithXvec
from sglang_omni.models.minicpm_o.components.token2wav.hift import HiFTGenerator

FLOW_TYPES = {
    "!new:cosyvoice2.flow.flow.CausalMaskedDiffWithXvec": CausalMaskedDiffWithXvec,
    "!new:cosyvoice2.transformer.upsample_encoder_v2.UpsampleConformerEncoderV2": UpsampleConformerEncoderV2,
    "!new:cosyvoice2.flow.flow_matching.CausalConditionalCFM": CausalConditionalCFM,
    "!new:cosyvoice2.flow.decoder_dit.DiT": DiT,
}

def load_flow_model(vocoder_dir: Path, device, dtype=torch.float32) -> CausalMaskedDiffWithXvec:
    class FlowLoader(yaml.SafeLoader):
        pass
    def construct_component(loader, node):
        return FLOW_TYPES[node.tag](**loader.construct_mapping(node, deep=True))
    for tag in FLOW_TYPES:
        FlowLoader.add_constructor(tag, construct_component)
    with (vocoder_dir / "flow.yaml").open() as f:
        cfg = yaml.load(f, Loader=FlowLoader)
    flow = cfg["flow"]
    if dtype != torch.float32:
        flow.to(dtype)
    sd = torch.load(vocoder_dir / "flow.pt", map_location="cpu", weights_only=True)
    sd = {
        (k.replace("spk_embed_affine_layer.", "speaker_embedding_projection.", 1) if k.startswith("spk_embed_affine_layer.") else k): v
        for k, v in sd.items()
    }
    flow.load_state_dict(sd, strict=True)
    return flow.to(device).eval()

def load_hift_model(vocoder_dir: Path, device) -> HiFTGenerator:
    hift = HiFTGenerator()
    sd = torch.load(vocoder_dir / "hift_original.pt", map_location="cpu", weights_only=True)
    sd = {k.removeprefix("generator."): v for k, v in sd.items()}
    hift.load_state_dict(sd, strict=True)
    return hift.to(device).eval()
