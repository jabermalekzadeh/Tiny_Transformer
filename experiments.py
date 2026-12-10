"""Train or evaluate the representative causal language models on local text."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import (
    ComplMyMultiTransNew_24,
    DataToPairs,
    LoadText,
    MyMultiTrans,
    MyMultiTrans_22,
    MyMultiTrans_35,
    PairDataset,
)
from models.transformer_myAtten_27 import MyMultiTrans_27


MODEL_TYPES = {
    "attention": MyMultiTrans,
    "masked-linear": MyMultiTrans_22,
    "complex": ComplMyMultiTransNew_24,
    "fft1d": MyMultiTrans_27,
    "fft2d": MyMultiTrans_35,
}


def build_model(name, config):
    return MODEL_TYPES[name](
        n_vocb=config["vocab_size"],
        d_mdl=config["d_mdl"],
        n_Tok=config["block_size"],
        ffn_size=config["ffn_size"],
        n_heads=config["num_heads"],
        n_layer=config["n_layer"],
        dropout=config["dropout"],
    )


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    loss_sum = 0.0
    tokens = top1 = top5 = 0
    for inputs, targets in loader:
        logits = model(inputs).flatten(0, 1)
        targets = targets.flatten()
        predictions = logits.topk(5, dim=-1).indices
        loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        tokens += targets.numel()
        top1 += (predictions[:, 0] == targets).sum().item()
        top5 += (predictions == targets[:, None]).any(dim=-1).sum().item()

    loss = loss_sum / tokens
    return {
        "tokens": tokens,
        "loss": loss,
        "perplexity": math.exp(loss),
        "top1_accuracy": top1 / tokens,
        "top5_accuracy": top5 / tokens,
    }


def make_loader(data, split, block_size, batch_size, *, shuffle=False):
    pairs = data.pairs_for_split(split)
    if not pairs:
        raise ValueError(f"{split} split needs at least {block_size + 1} tokens after preprocessing")
    return DataLoader(PairDataset(pairs), batch_size=batch_size, shuffle=shuffle)


def train(args, config, model, data, validation_loader):
    train_loader = make_loader(data, "train", config["block_size"], args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(0.03 * total_steps)

    def learning_rate_scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs).flatten(0, 1)
            loss = F.cross_entropy(logits, targets.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 6.0)
            optimizer.step()
            scheduler.step()
        print(json.dumps({"epoch": epoch, **evaluate(model, validation_loader)}), flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            torch.save({
                "model": args.model,
                "config": config,
                "model_state_dict": model.state_dict(),
            }, file)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train a new model from scratch")
    evaluation = commands.add_parser("evaluate", help="score a saved checkpoint")
    for command in (training, evaluation):
        command.add_argument("--model", choices=MODEL_TYPES, required=True)
        command.add_argument("--text", type=Path, required=True, help="local UTF-8 corpus")
        command.add_argument("--validation-lines", type=positive_int, default=10_000)
        command.add_argument("--batch-size", type=positive_int, default=32)
        command.add_argument("--threads", type=positive_int, default=4, help="CPU worker threads")

    training.add_argument("--epochs", type=positive_int, default=1)
    training.add_argument("--context", type=positive_int, default=32)
    training.add_argument("--width", type=positive_int, default=192)
    training.add_argument("--layers", type=positive_int, default=1)
    training.add_argument("--seed", type=int, default=39)
    training.add_argument("--output", type=Path, help="write the final weights to a new checkpoint")
    evaluation.add_argument("--checkpoint", type=Path, required=True)

    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    try:
        if args.command == "train":
            torch.manual_seed(args.seed)
            if args.output and args.output.exists():
                parser.error(f"output already exists: {args.output}")
            config = {
                "block_size": args.context,
                "d_mdl": args.width,
                "ffn_size": 4 * args.width,
                "num_heads": 1,
                "n_layer": args.layers,
                "dropout": 0.1,
            }
        else:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if checkpoint.get("model", args.model) != args.model:
                parser.error(f"checkpoint uses {checkpoint['model']}, received {args.model}")
            config = checkpoint["config"]

        raw_data = LoadText(args.text.resolve(), args.validation_lines).load_data()
        if not raw_data["train"]:
            parser.error("--validation-lines must be smaller than the number of nonempty text lines")
        data = DataToPairs(raw_data, max_lines=None, block_size=config["block_size"])
        if config.setdefault("vocab_size", data.vocab_size) != data.vocab_size:
            parser.error("checkpoint vocabulary size differs from the GPT-2 tokenizer vocabulary")
        validation_loader = make_loader(data, "test", config["block_size"], args.batch_size)
        model = build_model(args.model, config)

        if args.command == "train":
            train(args, config, model, data, validation_loader)
        else:
            model.load_state_dict(checkpoint["model_state_dict"])
            print(json.dumps(evaluate(model, validation_loader), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
