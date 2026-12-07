# SPDX-License-Identifier: MIT
import sys
from pathlib import Path


def patch_backbone() -> None:
    from ppocr.modeling.backbones.rec_lcnetv4 import PPLCNetV4

    forward = PPLCNetV4.forward

    def full_width_forward(self, x):
        if self.det or not self.training:
            return forward(self, x)
        self.training = False
        try:
            return forward(self, x)
        finally:
            self.training = True

    PPLCNetV4.forward = full_width_forward


def freeze_batch_norm() -> None:
    from paddle import nn
    from paddle.nn.layer.norm import _BatchNormBase
    from ppocr.modeling import architectures

    build_model = architectures.build_model

    def build_frozen_model(config):
        model = build_model(config)
        for layer in model.sublayers():
            if isinstance(layer, _BatchNormBase | nn.BatchNorm):
                layer._use_global_stats = True
        return model

    architectures.build_model = build_frozen_model


def use_available_device(argv: list[str]) -> list[str]:
    import paddle

    return [*argv, '-o', f'Global.use_gpu={paddle.device.is_compiled_with_cuda()}']


def main() -> None:
    source = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(source))
    sys.argv = use_available_device(sys.argv)
    patch_backbone()
    freeze_batch_norm()

    import tools.program as program
    from ppocr.utils.utility import set_seed
    from tools.train import main as train

    config, device, logger, vdl_writer = program.preprocess(is_train=True)
    set_seed(config['Global'].get('seed', 1024))
    train(config, device, logger, vdl_writer)


if __name__ == '__main__':
    main()
