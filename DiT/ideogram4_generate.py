"""Command-line entry point. Run this file to generate an image."""
import argparse
import socket
import torch

from pipeline import generate_image
from benchmark import smoke_test

DEFAULT_PROMPT = "An adorable panda is sitting on the beach, enjoying the sunshine."

def main():
    parser = argparse.ArgumentParser(description="Ideogram 4 Instant with custom DiT")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--sdpa", action="store_true", help="Use PyTorch SDPA instead of explicit Softmax")
    parser.add_argument("--smoke-test", action="store_true", help="CPU-only test; no weights downloaded")
    args = parser.parse_args()
    print(f"Host: {socket.gethostname()} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    if args.smoke_test:
        smoke_test()
    else:
        generate_image(args.prompt, args.height, args.width, args.seed,
                       args.output, args.sdpa, args.steps)


if __name__ == "__main__":
    main()
