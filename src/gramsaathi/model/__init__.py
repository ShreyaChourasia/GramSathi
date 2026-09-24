"""Encoder, heads and training. Everything that loads or fetches a model.

Kept out of `gramsaathi.core` because `from_pretrained` reaches the network on a
cache miss, and a screening decision must never do that. The core talks to this
package only through the `Predictor` protocol in `core/screen.py`.
"""
