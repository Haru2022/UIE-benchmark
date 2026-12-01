# Third-party components

This release retains only source files needed by the selected runtime adapters. Upstream README and available license files are kept beside the corresponding code. Trained weights, snapshots and datasets are distributed separately and remain subject to their original terms.

| Component | Source location | Local licensing material |
|---|---|---|
| SDAR-Net | `uies_eval/methods/SDAR-Net` | Upstream MIT LICENSE retained |
| CCL-Net | `uies_eval/methods/CCL-Net` | Upstream Apache 2.0 LICENSE retained |
| MMLE | `uies_eval/methods/MMLE_code` | Upstream MIT LICENSE/README retained; the adapter imports existing outputs only |
| UnderwaterRanker | `uies_eval/metrics/UnderwaterRanker` | Upstream CC BY-NC 4.0 LICENSE retained |
| HCLR, PUGAN, Semi-UIR, P2-UIE, RQUL, SS-UIE, FiveAPlus | Respective directories under `uies_eval/methods` | Upstream README retained; no separate license was present in these source checkouts |
| Twice-Mixing, EDANet | Respective directories under `uies_eval/metrics` | Upstream README retained; no separate license was present in these source checkouts |
| Stable-Diffusion/CLIP/VAE snapshot and PyIQA/TorchVision backbones | Separate resource ZIP, not GitHub | Original pretrained-model terms apply; do not assume the surrounding application license grants rights to these assets |

The absence of a license file is not a declaration that an upstream component is public domain or unrestricted. Check the original authors' terms before redistribution or commercial use. Python package dependencies have their own licenses. UIEB and the supplied annotation/image resources likewise retain their original rights; hosting a deployment bundle does not grant a new universal dataset license.
